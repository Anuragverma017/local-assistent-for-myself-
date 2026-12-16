"""Main real-time offline multilingual voice assistant (Hindi, English, Hinglish).

Pipeline:
  1. Listen hands-free via Silero VAD (CPU, 0 GB VRAM)
  2. Transcribe with faster-whisper `small` int8_float16 (GPU, ~0.7 GB VRAM)
  3. Stream response tokens from Ollama `qwen3:4b` (GPU, ~2.8 GB VRAM)
  4. Split output sentence-by-sentence on `।`, `.`, `?`, `!`
  5. Synthesize and play sentences immediately via Piper CPU TTS (0 GB VRAM)
"""

from __future__ import annotations

import re
import signal
import sys
import threading
import time
from collections import deque
from typing import Iterator

import numpy as np
import ollama

import config
from audio_io import AudioDeviceError, AudioInputListener, AudioPlaybackQueue

# Sentence boundary regex: split on । . ? ! when followed by whitespace or end
# (naturally avoids splitting decimals like 3.5 while still splitting "I am 25. Next")
_SENTENCE_END_RE = re.compile(r"([।.?!]+)(?=\s|$)")
# Remove markdown artifacts and emojis before sending text to TTS
_MARKDOWN_RE = re.compile(r"[*_`~#>]+|\[([^\]]+)\]\([^)]+\)")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+", flags=re.MULTILINE)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "]+",
    flags=re.UNICODE,
)


def set_status(label: str) -> None:
    """Print a clean, single-line terminal status indicator."""
    print(f"\n[{label}]", flush=True)


def clean_for_tts(text: str) -> str:
    """Strip markdown symbols, bullets, and emojis so Piper speaks cleanly."""
    cleaned = _MARKDOWN_RE.sub(lambda m: m.group(1) if m.group(1) else "", text)
    cleaned = _BULLET_PREFIX_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def is_exit_command(transcript: str) -> bool:
    """Return True if the user spoke one of the configured exit commands."""
    # Exclude Devanagari danda (U+0964 ।) and double danda (U+0965 ॥) so they are stripped
    normalized = re.sub(r"[^\w\s\u0900-\u0963\u0966-\u097F]", " ", transcript.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return False

    if normalized in config.EXIT_COMMANDS:
        return True

    words = normalized.split()
    if len(words) <= 4:
        for cmd in config.EXIT_COMMANDS:
            if normalized == cmd or normalized.endswith(f" {cmd}") or normalized.startswith(f"{cmd} "):
                return True
    return False


class ThinkTagFilter:
    """Stateful streaming filter that drops `<think>...</think>` reasoning blocks."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""

    def feed(self, chunk: str) -> str:
        self._pending += chunk
        output: list[str] = []

        while self._pending:
            if self._in_think:
                end_idx = self._pending.find("</think>")
                if end_idx == -1:
                    # Keep tail in case `</think>` spans chunk boundary
                    if len(self._pending) > 8:
                        self._pending = self._pending[-8:]
                    break
                self._pending = self._pending[end_idx + len("</think>") :]
                self._in_think = False
            else:
                start_idx = self._pending.find("<think>")
                if start_idx == -1:
                    # Hold back up to 6 chars if a partial `<think>` tag might be starting
                    safe_len = max(0, len(self._pending) - 6)
                    if "<" in self._pending[safe_len:]:
                        lt_idx = self._pending.rfind("<")
                        output.append(self._pending[:lt_idx])
                        self._pending = self._pending[lt_idx:]
                    else:
                        output.append(self._pending)
                        self._pending = ""
                    break

                if start_idx > 0:
                    output.append(self._pending[:start_idx])
                self._pending = self._pending[start_idx + len("<think>") :]
                self._in_think = True

        return "".join(output)

    def flush(self) -> str:
        if self._in_think:
            self._pending = ""
            return ""
        rest = self._pending
        self._pending = ""
        return rest


class SentenceStreamSplitter:
    """Incrementally split streamed LLM tokens into speakable sentences."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, token_text: str) -> list[str]:
        self._buffer += token_text
        sentences: list[str] = []

        while True:
            match = _SENTENCE_END_RE.search(self._buffer)
            if match:
                end_pos = match.end()
                raw_sentence = self._buffer[:end_pos].strip()
                self._buffer = self._buffer[end_pos:].lstrip()
                cleaned = clean_for_tts(raw_sentence)
                if cleaned:
                    sentences.append(cleaned)
                continue

            # Also break on newlines if the buffered line is already a substantial phrase
            nl_idx = self._buffer.find("\n")
            if nl_idx != -1:
                candidate = self._buffer[:nl_idx].strip()
                self._buffer = self._buffer[nl_idx + 1 :].lstrip()
                cleaned = clean_for_tts(candidate)
                if cleaned:
                    sentences.append(cleaned)
                continue

            break

        return sentences

    def flush(self) -> str | None:
        cleaned = clean_for_tts(self._buffer)
        self._buffer = ""
        return cleaned or None


class SpeechTranscriber:
    """faster-whisper GPU transcriber configured for sub-second multilingual STT."""

    def __init__(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            # Prefer cached local model first so startup takes ~1s even offline
            try:
                self.model = WhisperModel(
                    config.WHISPER_MODEL_SIZE,
                    device=config.WHISPER_DEVICE,
                    compute_type=config.WHISPER_COMPUTE_TYPE,
                    cpu_threads=config.WHISPER_CPU_THREADS,
                    local_files_only=True,
                )
            except Exception:
                self.model = WhisperModel(
                    config.WHISPER_MODEL_SIZE,
                    device=config.WHISPER_DEVICE,
                    compute_type=config.WHISPER_COMPUTE_TYPE,
                    cpu_threads=config.WHISPER_CPU_THREADS,
                    local_files_only=False,
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load faster-whisper '{config.WHISPER_MODEL_SIZE}' on "
                f"'{config.WHISPER_DEVICE}' ({config.WHISPER_COMPUTE_TYPE}): {exc}\n"
                "Verify NVIDIA drivers, CUDA PyTorch, and cuDNN libraries (see README.md)."
            ) from exc

    def transcribe(self, audio_f32: np.ndarray) -> tuple[str, str]:
        """Transcribe 16 kHz float32 audio and return (text, detected_language)."""
        # Gently boost quiet laptop-mic recordings while leaving pure silence untouched
        peak = float(np.max(np.abs(audio_f32))) if audio_f32.size else 0.0
        if 0.008 <= peak < 0.5:
            audio_f32 = (audio_f32 * (0.55 / peak)).astype(np.float32, copy=False)

        segments, info = self.model.transcribe(
            audio_f32,
            language=None,  # Auto-detect Hindi, English, and Hinglish
            task="transcribe",
            beam_size=config.WHISPER_BEAM_SIZE,
            vad_filter=False,  # Audio is already segmented by Silero VAD
            condition_on_previous_text=False,
            initial_prompt=config.WHISPER_INITIAL_PROMPT,
        )

        text_parts: list[str] = []
        for seg in segments:
            # Skip near-silent segments that Whisper occasionally hallucinates on noise
            if getattr(seg, "no_speech_prob", 0.0) > 0.78:
                continue
            part = seg.text.strip()
            if part:
                text_parts.append(part)

        transcript = " ".join(text_parts).strip()
        lang = getattr(info, "language", "unknown") or "unknown"
        return transcript, lang


class OllamaBrain:
    """Streaming local Ollama client with rolling 6-turn memory."""

    def __init__(self) -> None:
        self.client = ollama.Client(host=config.OLLAMA_HOST, timeout=30.0)
        self.model_name = self._resolve_model()
        self.history: deque[dict[str, str]] = deque(maxlen=config.MAX_HISTORY_TURNS * 2)

    def list_models(self) -> list[str]:
        """Return all installed model names from the local Ollama server."""
        listing = self.client.list()
        installed: list[str] = []
        models_obj = getattr(listing, "models", None)
        if models_obj is None and isinstance(listing, dict):
            models_obj = listing.get("models", [])
        for entry in models_obj or []:
            name = getattr(entry, "model", None) or getattr(entry, "name", None)
            if name is None and isinstance(entry, dict):
                name = entry.get("model") or entry.get("name")
            if name:
                installed.append(str(name))
        return installed

    def set_model(self, model_name: str) -> None:
        """Switch the active Ollama model at runtime."""
        self.model_name = model_name.strip()

    def clear_history(self) -> None:
        """Clear the rolling conversation memory."""
        self.history.clear()

    def _resolve_model(self) -> str:
        try:
            installed = self.list_models()
        except Exception as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at {config.OLLAMA_HOST}: {exc}\n"
                "Start Ollama first, then re-run assistant.py."
            ) from exc

        def _matches(target: str) -> str | None:
            for item in installed:
                if item == target or item.startswith(f"{target}:"):
                    return item
            return None

        primary = _matches(config.OLLAMA_MODEL)
        if primary:
            return primary

        fallback = _matches(config.OLLAMA_FALLBACK_MODEL)
        if fallback:
            print(
                f"[Notice] '{config.OLLAMA_MODEL}' not found; using fallback '{fallback}'."
            )
            return fallback

        raise RuntimeError(
            f"Neither '{config.OLLAMA_MODEL}' nor '{config.OLLAMA_FALLBACK_MODEL}' is pulled in Ollama.\n"
            f"Run: ollama pull {config.OLLAMA_MODEL}"
        )

    def stream_reply(
        self,
        user_text: str,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Yield response text chunks from Ollama while updating rolling memory."""
        messages: list[dict[str, str]] = [{"role": "system", "content": config.SYSTEM_PROMPT}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_text})

        options = {
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_predict": config.OLLAMA_NUM_PREDICT,
            "temperature": config.OLLAMA_TEMPERATURE,
        }

        try:
            stream = self.client.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
                think=False,
                keep_alive=config.OLLAMA_KEEP_ALIVE,
                options=options,
            )
        except TypeError:
            # Older ollama-python clients do not accept `think=` directly
            stream = self.client.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
                keep_alive=config.OLLAMA_KEEP_ALIVE,
                options=options,
            )

        think_filter = ThinkTagFilter()
        full_reply_parts: list[str] = []

        cancelled = False
        try:
            for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                msg = getattr(chunk, "message", None)
                if msg is None and isinstance(chunk, dict):
                    msg = chunk.get("message", {})
                token = getattr(msg, "content", None)
                if token is None and isinstance(msg, dict):
                    token = msg.get("content", "")
                if not token:
                    continue

                visible = think_filter.feed(token)
                if visible:
                    full_reply_parts.append(visible)
                    yield visible
        finally:
            if cancelled and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:
                    pass

        if not cancelled:
            tail = think_filter.flush()
            if tail:
                full_reply_parts.append(tail)
                yield tail

        assistant_reply = clean_for_tts("".join(full_reply_parts))
        if assistant_reply:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": assistant_reply})


class VoiceAssistant:
    """Coordinates hands-free STT, streaming LLM, and CPU Piper TTS."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.listener: AudioInputListener | None = None
        self.playback: AudioPlaybackQueue | None = None
        self.transcriber: SpeechTranscriber | None = None
        self.brain: OllamaBrain | None = None

    def initialize(self) -> None:
        """Load models and open audio devices with clear startup diagnostics."""
        print("=" * 60)
        print("  Offline Multilingual Voice Assistant (HI / EN / Hinglish)")
        print("=" * 60)

        print("Loading Speech-to-Text (faster-whisper small on CUDA)...")
        self.transcriber = SpeechTranscriber()
        print("[OK] STT ready (~0.7 GB VRAM)")

        print(f"Connecting to Ollama ({config.OLLAMA_HOST})...")
        self.brain = OllamaBrain()
        print(f"[OK] LLM ready: {self.brain.model_name} (num_ctx={config.OLLAMA_NUM_CTX})")

        print(f"Loading TTS on CPU ({config.TTS_VOICE_NAME})...")
        self.listener = AudioInputListener()
        self.playback = AudioPlaybackQueue(
            on_speaking_start=self.listener.pause,
        )
        print(f"[OK] TTS ready on CPU (0 GB VRAM, {self.playback.sample_rate} Hz)")

        print(f"Starting microphone listener ({self.listener.vad.backend_name})...")
        self.listener.start()
        print("[OK] Microphone active. Say 'exit', 'stop', 'band karo', or 'ruk jao' to quit.")

    def _speak_and_wait(self, text: str) -> None:
        """Pause mic, speak a short message synchronously, and resume."""
        if self.playback is None or self.listener is None:
            return
        self.listener.pause()
        self.playback.enqueue(text)
        self.playback.wait_until_done(timeout=15.0)

    def run(self) -> None:
        """Run the main real-time voice conversation loop."""
        assert self.listener and self.playback and self.transcriber and self.brain

        while not self.stop_event.is_set():
            set_status("Listening...")
            audio = self.listener.listen_utterance(self.stop_event)
            if audio is None or self.stop_event.is_set():
                break

            turn_start = time.perf_counter()
            set_status("Thinking...")

            try:
                transcript, lang = self.transcriber.transcribe(audio)
            except Exception as exc:
                print(f"[STT Error] {exc}")
                continue

            if not transcript:
                continue

            print(f"You ({lang}): {transcript}", flush=True)

            if is_exit_command(transcript):
                set_status("Speaking...")
                bye_text = "ठीक है, मैं बंद कर रहा हूँ। अलविदा!"
                print(f"Assistant: {bye_text}", flush=True)
                self._speak_and_wait(bye_text)
                break

            splitter = SentenceStreamSplitter()
            first_audio_pushed = False

            def _emit_sentence(sentence: str) -> None:
                nonlocal first_audio_pushed
                if not first_audio_pushed:
                    self.listener.pause()
                    set_status("Speaking...")
                    ttfa = time.perf_counter() - turn_start
                    print(f"Assistant ({ttfa:.2f}s TTFA): ", end="", flush=True)
                    first_audio_pushed = True
                else:
                    print(" ", end="", flush=True)

                print(sentence, end="", flush=True)
                self.playback.enqueue(sentence)

            # Pause mic before pushing first TTS sentence to prevent any echo capture
            try:
                for token_chunk in self.brain.stream_reply(transcript):
                    if self.stop_event.is_set():
                        break

                    for sentence in splitter.feed(token_chunk):
                        _emit_sentence(sentence)

                remainder = splitter.flush()
                if remainder and not self.stop_event.is_set():
                    _emit_sentence(remainder)

                if first_audio_pushed:
                    print(flush=True)
                    self.playback.wait_until_done()
                    if not self.stop_event.is_set():
                        time.sleep(config.POST_TTS_MIC_GUARD_SEC)
                        self.listener.resume()

            except Exception as exc:
                print(f"\n[LLM Error] Failed while querying Ollama: {exc}")
                if self.listener is not None:
                    self.listener.resume()

    def shutdown(self) -> None:
        """Gracefully stop threads and close audio streams."""
        self.stop_event.set()
        if self.listener is not None:
            self.listener.close()
        if self.playback is not None:
            self.playback.close()


def main() -> int:
    assistant = VoiceAssistant()

    def _handle_sigint(signum, frame):  # noqa: ARG001
        print("\n[Shutting down...]", flush=True)
        assistant.stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        assistant.initialize()
        assistant.run()
        return 0
    except FileNotFoundError as exc:
        print(f"\n[Setup Required] {exc}")
        return 1
    except AudioDeviceError as exc:
        print(f"\n[Audio Device Error] {exc}")
        return 1
    except RuntimeError as exc:
        print(f"\n[Startup Error] {exc}")
        return 1
    except KeyboardInterrupt:
        print("\n[Interrupted by user]")
        return 0
    finally:
        assistant.shutdown()
        print("[Stopped cleanly]")


if __name__ == "__main__":
    sys.exit(main())
