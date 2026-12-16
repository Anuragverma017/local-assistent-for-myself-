"""Audio capture, Voice Activity Detection (VAD), and CPU Piper TTS playback.

Designed for hands-free, echo-free, low-latency operation:
- Microphone stream uses Silero VAD on CPU (0 GB VRAM) with RMS energy fallback.
- Playback uses a persistent sounddevice OutputStream fed by a background worker
  queue so consecutive sentences play back-to-back with zero clipping or overlap.
- Microphone capture pauses automatically while TTS is speaking to prevent
  speaker-to-mic echo loops.
"""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd

import config


class AudioDeviceError(RuntimeError):
    """Raised when no usable microphone or speaker device is available."""


def _list_devices_for_kind(kind: str) -> list[tuple[int | None, str]]:
    """Return clean `(device_index, label)` choices for `'input'` or `'output'`."""
    choices: list[tuple[int | None, str]] = [(None, "System Default")]
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return choices

    skip_names = {
        "microsoft sound mapper - input",
        "microsoft sound mapper - output",
        "primary sound capture driver",
        "primary sound driver",
    }

    # Output: WASAPI gives full names + lowest-latency non-stalling callbacks on Windows.
    # Input: DirectSound gives full names + clean 16kHz OS resampling; WASAPI works via auto-resampling.
    api_priority = (
        ("Windows WASAPI", "MME", "Windows DirectSound")
        if kind == "output"
        else ("Windows DirectSound", "Windows WASAPI", "MME")
    )
    seen_names: set[str] = set()

    for preferred_api in api_priority:
        for idx, dev in enumerate(devices):
            api_name = hostapis[dev["hostapi"]]["name"]
            if api_name != preferred_api:
                continue
            channels = dev["max_input_channels"] if kind == "input" else dev["max_output_channels"]
            if channels < 1:
                continue
            raw_name = str(dev["name"]).strip()
            norm = raw_name.lower()
            # Skip system wrappers and 31-char MME-truncated duplicates of DirectSound names
            if norm in skip_names or any(
                norm == s or (len(norm) >= 25 and s.startswith(norm)) or (len(s) >= 25 and norm.startswith(s))
                for s in seen_names
            ):
                continue

            seen_names.add(norm)
            choices.append((idx, raw_name))

    return choices


def refresh_audio_backend() -> None:
    """Re-initialize PortAudio so newly plugged USB/Bluetooth mics appear."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def list_input_devices() -> list[tuple[int | None, str]]:
    """Return selectable microphone devices `(index, display_name)`."""
    return _list_devices_for_kind("input")


def list_output_devices() -> list[tuple[int | None, str]]:
    """Return selectable speaker/headphone devices `(index, display_name)`."""
    return _list_devices_for_kind("output")


class VoiceActivityDetector:
    """Speech detector using Silero VAD (CPU) with automatic RMS fallback."""

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        threshold: float = config.VAD_THRESHOLD,
        rms_threshold: float = config.RMS_ENERGY_THRESHOLD,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.rms_threshold = rms_threshold
        self._torch = None
        self._model = None
        self.backend_name = "rms-energy"

        self._load_silero()

    def _load_silero(self) -> None:
        try:
            import torch
            from silero_vad import load_silero_vad

            torch.set_num_threads(1)
            self._torch = torch
            self._model = load_silero_vad()
            self._model.eval()
            self.backend_name = "silero-vad (CPU)"
        except Exception as exc:
            self._model = None
            self._torch = None
            self.backend_name = f"rms-energy fallback ({exc})"

    def reset(self) -> None:
        """Reset recurrent VAD hidden state between utterances."""
        if self._model is not None and hasattr(self._model, "reset_states"):
            try:
                self._model.reset_states()
            except Exception:
                pass

    def is_speech(self, frame: np.ndarray) -> bool:
        """Return True if the 1D float32 audio frame contains speech."""
        if self._model is not None and self._torch is not None:
            try:
                tensor = self._torch.from_numpy(frame).float()
                with self._torch.no_grad():
                    prob = float(self._model(tensor, self.sample_rate).item())
                return prob >= self.threshold
            except Exception:
                # Fall back to RMS energy if a frame causes a runtime issue
                pass

        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float32)))
        return rms >= self.rms_threshold


class AudioInputListener:
    """Non-blocking microphone listener with Silero VAD utterance segmentation."""

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        chunk_samples: int = config.VAD_CHUNK_SAMPLES,
        device_index: int | None = config.INPUT_DEVICE_INDEX,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.device_index = device_index

        self.vad = VoiceActivityDetector(sample_rate=sample_rate)
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=300)
        self._paused = threading.Event()
        self._stream: sd.InputStream | None = None
        self._stream_sr: int = sample_rate
        self._resample_buf = np.empty(0, dtype=np.float32)
        self.gain: float = 1.0
        self._wave_lock = threading.Lock()
        self._latest_wave = np.zeros(64, dtype=np.float32)
        self._latest_rms: float = 0.0

    def set_gain(self, gain: float) -> None:
        """Adjust software mic amplification (1.0x to 8.0x) for quiet internal mics."""
        self.gain = max(0.5, min(8.0, float(gain)))

    def set_vad_threshold(self, threshold: float) -> None:
        """Adjust VAD sensitivity threshold (lower = more sensitive to soft speech)."""
        self.vad.threshold = max(0.15, min(0.85, float(threshold)))

    def start(self) -> None:
        """Open and start the non-blocking microphone input stream."""
        dev_info = self._verify_input_device()
        native_sr = int(dev_info.get("default_samplerate", 0) or 0)
        candidate_rates = [self.sample_rate]
        if native_sr > 0 and native_sr not in candidate_rates:
            candidate_rates.append(native_sr)

        self._resample_buf = np.empty(0, dtype=np.float32)
        last_exc: Exception | None = None
        for sr in candidate_rates:
            block = (
                self.chunk_samples
                if sr == self.sample_rate
                else max(256, int(round(self.chunk_samples * (sr / self.sample_rate))))
            )
            try:
                self._stream = sd.InputStream(
                    samplerate=sr,
                    blocksize=block,
                    channels=config.CHANNELS,
                    dtype="float32",
                    device=self.device_index,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self._stream_sr = sr
                return
            except sd.PortAudioError as exc:
                last_exc = exc

        raise AudioDeviceError(
            f"Failed to open microphone input stream: {last_exc}. "
            "Check Windows microphone privacy permissions or pick another Mic."
        ) from last_exc

    def _verify_input_device(self) -> dict:
        try:
            if self.device_index is not None:
                info = sd.query_devices(self.device_index, kind="input")
            else:
                info = sd.query_devices(kind="input")
            if not info or info.get("max_input_channels", 0) < 1:
                raise AudioDeviceError("No active input channels found on microphone.")
            return dict(info)
        except Exception as exc:
            raise AudioDeviceError(
                f"No working microphone detected ({exc}). "
                "Connect a microphone or enable microphone access in Windows Settings."
            ) from exc

    def _push_16k_chunk(self, chunk: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float32)))
        step = max(1, len(chunk) // 64)
        sampled = chunk[::step][:64]
        with self._wave_lock:
            self._latest_rms = rms
            if len(sampled) == 64:
                self._latest_wave[:] = sampled
            else:
                self._latest_wave[: len(sampled)] = sampled
                self._latest_wave[len(sampled) :] = 0.0
        try:
            self._frame_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                self._frame_queue.put_nowait(chunk)
            except queue.Empty:
                pass

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,  # noqa: ARG002
        time_info: object,  # noqa: ARG002
        status: sd.CallbackFlags,  # noqa: ARG002
    ) -> None:
        if self._paused.is_set():
            with self._wave_lock:
                self._latest_rms = 0.0
                self._latest_wave.fill(0.0)
            return

        # Copy mono channel immediately and apply optional mic gain
        raw = np.array(indata[:, 0], dtype=np.float32, copy=True)
        if self.gain != 1.0:
            raw = np.clip(raw * self.gain, -1.0, 1.0)

        if self._stream_sr == self.sample_rate:
            self._push_16k_chunk(raw)
            return

        from scipy.signal import resample_poly

        gcd = math.gcd(self.sample_rate, self._stream_sr)
        up = self.sample_rate // gcd
        down = self._stream_sr // gcd
        resampled = resample_poly(raw, up, down).astype(np.float32, copy=False)
        buf = np.concatenate((self._resample_buf, resampled)) if self._resample_buf.size else resampled
        pos = 0
        while pos + self.chunk_samples <= len(buf):
            self._push_16k_chunk(buf[pos : pos + self.chunk_samples])
            pos += self.chunk_samples
        self._resample_buf = buf[pos:].copy() if pos < len(buf) else np.empty(0, dtype=np.float32)

    def pause(self) -> None:
        """Mute incoming microphone frames (used while TTS is speaking)."""
        self._paused.set()
        with self._wave_lock:
            self._latest_rms = 0.0
            self._latest_wave.fill(0.0)
        self.clear_buffer()

    def get_waveform_snapshot(self) -> tuple[np.ndarray, float]:
        """Return a copy of the latest 64-sample mic waveform and RMS level."""
        with self._wave_lock:
            return self._latest_wave.copy(), self._latest_rms

    def resume(self) -> None:
        """Clear residual audio, reset VAD state, and resume listening."""
        self.clear_buffer()
        self.vad.reset()
        self._paused.clear()

    def clear_buffer(self) -> None:
        """Discard any queued audio frames."""
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def listen_utterance(self, stop_event: threading.Event) -> np.ndarray | None:
        """Block until a full spoken utterance is captured, or return None on stop."""
        chunk_ms = (self.chunk_samples / self.sample_rate) * 1000.0
        pre_roll_chunks = max(1, math.ceil(config.VAD_SPEECH_PAD_MS / chunk_ms))
        silence_chunks_limit = max(1, math.ceil(config.VAD_SILENCE_MS / chunk_ms))
        min_speech_chunks = max(1, math.ceil(config.MIN_SPEECH_MS / chunk_ms))
        max_chunks = max(1, int((config.MAX_UTTERANCE_SEC * 1000.0) / chunk_ms))

        pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_chunks)
        speech_frames: list[np.ndarray] = []
        in_speech = False
        speech_chunk_count = 0
        silence_chunk_count = 0

        self.vad.reset()

        while not stop_event.is_set():
            if self._paused.is_set():
                time.sleep(0.02)
                continue

            try:
                frame = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if len(frame) != self.chunk_samples:
                continue

            speech_detected = self.vad.is_speech(frame)

            if not in_speech:
                pre_roll.append(frame)
                if speech_detected:
                    in_speech = True
                    speech_frames = list(pre_roll)
                    speech_chunk_count = 1
                    silence_chunk_count = 0
            else:
                speech_frames.append(frame)
                if speech_detected:
                    speech_chunk_count += 1
                    silence_chunk_count = 0
                else:
                    silence_chunk_count += 1

                if silence_chunk_count >= silence_chunks_limit or len(speech_frames) >= max_chunks:
                    if speech_chunk_count >= min_speech_chunks:
                        return np.concatenate(speech_frames).astype(np.float32, copy=False)

                    # Too brief (likely a desk tap or mic click) -> discard and reset
                    in_speech = False
                    speech_frames.clear()
                    pre_roll.clear()
                    speech_chunk_count = 0
                    silence_chunk_count = 0
                    self.vad.reset()

        return None

    def close(self) -> None:
        """Stop and close the microphone stream cleanly."""
        self._paused.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def set_device(self, device_index: int | None) -> None:
        """Hot-swap the active microphone input device safely."""
        was_paused = self._paused.is_set()
        self.close()
        self.device_index = device_index
        self.clear_buffer()
        self.vad.reset()
        self.start()
        if not was_paused:
            self._paused.clear()


def _load_piper_voice(model_path: Path, config_path: Path):
    """Load PiperVoice strictly on CPU across both piper-tts 1.2.x and 1.3.x APIs."""
    PiperVoice = None
    SynthesisConfig = None

    try:
        from piper import PiperVoice as _PV

        PiperVoice = _PV
        try:
            from piper import SynthesisConfig as _SC

            SynthesisConfig = _SC
        except ImportError:
            SynthesisConfig = None
    except ImportError:
        from piper_tts import PiperVoice as _PV

        PiperVoice = _PV
        try:
            from piper_tts import SynthesisConfig as _SC

            SynthesisConfig = _SC
        except ImportError:
            SynthesisConfig = None

    try:
        voice = PiperVoice.load(str(model_path), config_path=str(config_path), use_cuda=False)
    except TypeError:
        voice = PiperVoice.load(str(model_path), config_path=str(config_path))
    return voice, SynthesisConfig


_ESPEAK_LANG_TAG_RE = re.compile(r"\([a-z]{2,3}\)")
_DEVANAGARI_RUN_RE = re.compile(r"([\u0900-\u097F]+)")


class _KokoroEngine:
    """CPU-only Kokoro-82M ONNX engine with clean Devanagari + English phonemization."""

    def __init__(
        self,
        model_path: Path = config.KOKORO_MODEL_PATH,
        voices_path: Path = config.KOKORO_VOICES_PATH,
        voice_name: str = "hf_alpha",
        speed: float = config.KOKORO_SPEED,
    ) -> None:
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro model files not found in {model_path.parent}. "
                "Run 'python setup_models.py' first."
            )

        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        from kokoro_onnx.config import SAMPLE_RATE as KOKORO_SR

        sess_opts = ort.SessionOptions()
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.kokoro = Kokoro.from_session(sess, str(voices_path))
        self.sample_rate: int = int(KOKORO_SR)
        self.voice_name = voice_name
        self.speed = speed

    def set_voice(self, voice_name: str) -> None:
        if voice_name not in self.kokoro.voices:
            raise ValueError(f"Unknown Kokoro voice '{voice_name}'.")
        self.voice_name = voice_name

    def _phonemize_mixed(self, text: str) -> str:
        """Phonemize Devanagari Hindi with `hi` and English words with `en-gb`, stripping `(xx)` tags."""
        tokenizer = self.kokoro.tokenizer
        parts = _DEVANAGARI_RUN_RE.split(text)
        phoneme_parts: list[str] = []

        # Group contiguous Devanagari/punctuation vs Latin/English word segments
        buf = ""
        buf_is_hi: bool | None = None

        def _flush(segment: str, is_hi: bool) -> None:
            seg = segment.strip()
            if not seg:
                return
            lang = "hi" if is_hi else "en-gb"
            ph = tokenizer.phonemize(seg, lang=lang)
            ph = _ESPEAK_LANG_TAG_RE.sub("", ph).strip()
            if ph:
                phoneme_parts.append(ph)

        for part in parts:
            if not part:
                continue
            has_hi = bool(_DEVANAGARI_RUN_RE.search(part))
            has_latin = bool(re.search(r"[A-Za-z]", part))

            if has_hi:
                if buf_is_hi is False:
                    _flush(buf, False)
                    buf = ""
                buf += part
                buf_is_hi = True
            elif has_latin:
                if buf_is_hi is True:
                    _flush(buf, True)
                    buf = ""
                buf += part
                buf_is_hi = False
            else:
                # Punctuation / whitespace attaches to current run (or Hindi by default)
                if buf_is_hi is None:
                    buf_is_hi = True
                buf += part

        if buf and buf_is_hi is not None:
            _flush(buf, buf_is_hi)

        combined = " ".join(phoneme_parts).strip()
        # Filter strictly to Kokoro vocab after stripping espeak language markers
        return "".join(ch for ch in combined if ch in tokenizer.vocab).strip()

    def synthesize_chunks(self, text: str):
        """Yield 1D int16 PCM numpy arrays for the given sentence."""
        phonemes = self._phonemize_mixed(text)
        if not phonemes:
            return

        # Keep well under Kokoro's 510 phoneme token limit
        max_len = 420
        chunks = (
            [phonemes[i : i + max_len] for i in range(0, len(phonemes), max_len)]
            if len(phonemes) > max_len
            else [phonemes]
        )

        for ph_chunk in chunks:
            ph_chunk = ph_chunk.strip()
            if not ph_chunk:
                continue
            samples, _ = self.kokoro.create(
                ph_chunk,
                voice=self.voice_name,
                speed=self.speed,
                is_phonemes=True,
                trim=True,
            )
            if samples is not None and len(samples) > 0:
                pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
                yield pcm


def _parse_voice_spec(voice_spec: str) -> tuple[str, str]:
    """Parse `'kokoro:hf_alpha'` or `'piper:hi_IN-rohan-medium'` into `(engine, name)`."""
    if ":" in voice_spec:
        eng, name = voice_spec.split(":", 1)
        return eng.strip().lower(), name.strip()
    if voice_spec in config.KOKORO_VOICES:
        return "kokoro", voice_spec
    return "piper", voice_spec


class AudioPlaybackQueue:
    """Thread-safe CPU TTS queue (Kokoro-ONNX or Piper) with non-blocking callback output."""

    def __init__(
        self,
        voice_spec: str = config.TTS_VOICE_NAME,
        model_path: Path | None = None,
        config_path: Path | None = None,
        device_index: int | None = config.OUTPUT_DEVICE_INDEX,
        on_speaking_start: Callable[[], None] | None = None,
        on_speaking_end: Callable[[], None] | None = None,
        on_stall_warning: Callable[[str], None] | None = None,
    ) -> None:
        self._engine_kind = "kokoro"
        self._kokoro: _KokoroEngine | None = None
        self.voice = None
        self._syn_config_cls = None
        self.sample_rate: int = 24000

        if model_path is not None and config_path is not None:
            self._init_piper(model_path, config_path)
        else:
            self._init_from_spec(voice_spec)

        self.device_index = device_index
        self._stream_sr: int = self.sample_rate
        self.on_speaking_start = on_speaking_start
        self.on_speaking_end = on_speaking_end
        self.on_stall_warning = on_stall_warning

        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._speaking_lock = threading.Lock()
        self._is_speaking = False
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._voice_lock = threading.Lock()
        self._wave_lock = threading.Lock()
        self._latest_wave = np.zeros(64, dtype=np.float32)
        self._latest_rms: float = 0.0

        # Non-blocking callback PCM ring buffer (prevents PortAudio write deadlocks)
        self._pcm_lock = threading.Lock()
        self._pcm_chunks: deque[np.ndarray] = deque()
        self._current_chunk: np.ndarray | None = None
        self._current_pos: int = 0
        self._samples_consumed: int = 0

        self._stream = self._open_output_stream()
        self._worker = threading.Thread(target=self._worker_loop, name="PiperTTSWorker", daemon=True)
        self._worker.start()

    def _open_output_stream(self) -> sd.OutputStream:
        """Open callback OutputStream at voice sample rate or device default rate."""
        candidate_rates = [self.sample_rate]
        try:
            dev_info = (
                sd.query_devices(self.device_index, kind="output")
                if self.device_index is not None
                else sd.query_devices(kind="output")
            )
            native_sr = int(dev_info.get("default_samplerate", 0) or 0)
            if native_sr > 0 and native_sr not in candidate_rates:
                candidate_rates.append(native_sr)
        except Exception:
            pass

        last_exc: Exception | None = None
        for sr in candidate_rates:
            try:
                stream = sd.OutputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="int16",
                    device=self.device_index,
                    callback=self._audio_out_callback,
                )
                stream.start()
                self._stream_sr = sr
                return stream
            except sd.PortAudioError as exc:
                last_exc = exc

        raise AudioDeviceError(
            f"Failed to open speaker output stream: {last_exc}. "
            "Check your Windows default playback device."
        ) from last_exc

    def _audio_out_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info: object,  # noqa: ARG002
        status: sd.CallbackFlags,  # noqa: ARG002
    ) -> None:
        out_col = outdata[:, 0]
        written = 0

        with self._pcm_lock:
            if self._interrupt_event.is_set() or self._stop_event.is_set():
                self._pcm_chunks.clear()
                self._current_chunk = None
                self._current_pos = 0
                out_col.fill(0)
                return

            while written < frames:
                if self._current_chunk is None or self._current_pos >= len(self._current_chunk):
                    if not self._pcm_chunks:
                        break
                    self._current_chunk = self._pcm_chunks.popleft()
                    self._current_pos = 0

                avail = len(self._current_chunk) - self._current_pos
                take = min(frames - written, avail)
                out_col[written : written + take] = self._current_chunk[
                    self._current_pos : self._current_pos + take
                ]
                self._current_pos += take
                written += take
                self._samples_consumed += take

        if written < frames:
            out_col[written:] = 0

        if written > 0:
            self._update_output_wave(out_col[:written])
        else:
            with self._wave_lock:
                self._latest_rms = 0.0
                self._latest_wave.fill(0.0)

    def _clear_pcm_buffer(self) -> None:
        with self._pcm_lock:
            self._pcm_chunks.clear()
            self._current_chunk = None
            self._current_pos = 0

    def _has_pending_pcm(self) -> bool:
        with self._pcm_lock:
            if self._current_chunk is not None and self._current_pos < len(self._current_chunk):
                return True
            return bool(self._pcm_chunks)

    @property
    def is_speaking(self) -> bool:
        with self._speaking_lock:
            return self._is_speaking

    def pending_count(self) -> int:
        """Return number of queued or currently speaking TTS sentences."""
        q_size = self._queue.qsize()
        return q_size + (1 if self.is_speaking else 0)

    def enqueue(self, sentence: str) -> None:
        """Queue a cleaned sentence for immediate sequential TTS playback."""
        text = sentence.strip()
        if not text or self._stop_event.is_set():
            return

        self._interrupt_event.clear()
        with self._speaking_lock:
            self._idle_event.clear()
        self._queue.put(text)

    def interrupt(self) -> None:
        """Immediately halt current speech playback and clear queued sentences."""
        self._interrupt_event.set()
        self.clear()
        self._clear_pcm_buffer()
        with self._wave_lock:
            self._latest_rms = 0.0
            self._latest_wave.fill(0.0)

    def get_waveform_snapshot(self) -> tuple[np.ndarray, float]:
        """Return a copy of the latest 64-sample speaker waveform and RMS level."""
        with self._wave_lock:
            return self._latest_wave.copy(), self._latest_rms

    def _init_from_spec(self, voice_spec: str) -> None:
        engine, name = _parse_voice_spec(voice_spec)
        if engine == "kokoro":
            self._init_kokoro(name)
        else:
            onnx_path = config.PIPER_MODELS_DIR / f"{name}.onnx"
            json_path = config.PIPER_MODELS_DIR / f"{name}.onnx.json"
            self._init_piper(onnx_path, json_path)

    def _init_kokoro(self, voice_name: str) -> None:
        self._engine_kind = "kokoro"
        if self._kokoro is None:
            self._kokoro = _KokoroEngine(voice_name=voice_name)
        else:
            self._kokoro.set_voice(voice_name)
        self.voice = None
        self._syn_config_cls = None
        self.sample_rate = self._kokoro.sample_rate

    def _init_piper(self, model_path: Path, config_path: Path) -> None:
        if not model_path.exists() or not config_path.exists():
            raise FileNotFoundError(
                f"Piper voice files not found at {model_path}. Run 'python setup_models.py' first."
            )
        self._engine_kind = "piper"
        self.voice, self._syn_config_cls = _load_piper_voice(model_path, config_path)
        self.sample_rate = int(self.voice.config.sample_rate)

    def set_device(self, device_index: int | None) -> None:
        """Hot-swap the speaker output device safely between utterances."""
        self.interrupt()
        self.wait_until_done(timeout=2.0)
        with self._voice_lock:
            self.device_index = device_index
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = self._open_output_stream()

    def reload_voice(self, voice_spec_or_path: str | Path, config_path: Path | None = None) -> None:
        """Hot-swap between Kokoro and Piper CPU voices safely between utterances."""
        self.interrupt()
        self.wait_until_done(timeout=2.0)

        old_sr = self._stream_sr
        with self._voice_lock:
            if isinstance(voice_spec_or_path, Path) or config_path is not None:
                m_path = Path(voice_spec_or_path)
                c_path = config_path or Path(f"{m_path}.json")
                self._init_piper(m_path, c_path)
            else:
                self._init_from_spec(str(voice_spec_or_path))

            if self.sample_rate != old_sr:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = self._open_output_stream()

    def wait_until_done(self, timeout: float | None = None) -> bool:
        """Block until every queued sentence has finished playing."""
        return self._idle_event.wait(timeout=timeout)

    def clear(self) -> None:
        """Drop any pending unplayed sentences."""
        while True:
            try:
                item = self._queue.get_nowait()
                if item is None:
                    self._queue.put(None)
                    break
                self._queue.task_done()
            except queue.Empty:
                break

    def _synthesize_chunks(self, text: str):
        """Yield 1D int16 numpy arrays from active CPU TTS engine (Kokoro or Piper)."""
        with self._voice_lock:
            engine_kind = self._engine_kind
            kokoro = self._kokoro
            voice = self.voice
            syn_config_cls = self._syn_config_cls

        if engine_kind == "kokoro" and kokoro is not None:
            yield from kokoro.synthesize_chunks(text)
            return

        if hasattr(voice, "synthesize_stream_raw"):
            raw_iter = voice.synthesize_stream_raw(
                text,
                length_scale=config.TTS_LENGTH_SCALE,
                noise_scale=config.TTS_NOISE_SCALE,
                noise_w=config.TTS_NOISE_W,
                sentence_silence=0.0,
            )
            for raw_bytes in raw_iter:
                if raw_bytes:
                    yield np.frombuffer(raw_bytes, dtype=np.int16)
            return

        if syn_config_cls is not None:
            syn_cfg = syn_config_cls(
                length_scale=config.TTS_LENGTH_SCALE,
                noise_scale=config.TTS_NOISE_SCALE,
                noise_w_scale=config.TTS_NOISE_W,
            )
            chunk_iter = voice.synthesize(text, syn_config=syn_cfg)
        else:
            chunk_iter = voice.synthesize(text)

        for chunk in chunk_iter:
            if hasattr(chunk, "audio_int16_array") and chunk.audio_int16_array is not None:
                yield np.asarray(chunk.audio_int16_array, dtype=np.int16)
            elif hasattr(chunk, "audio_int16_bytes") and chunk.audio_int16_bytes:
                yield np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)

    def _set_speaking(self, active: bool) -> None:
        fire_start = False
        fire_end = False
        with self._speaking_lock:
            if active and not self._is_speaking:
                self._is_speaking = True
                fire_start = True
            elif not active and self._is_speaking:
                self._is_speaking = False
                fire_end = True

        if fire_start and self.on_speaking_start is not None:
            self.on_speaking_start()
        elif fire_end and self.on_speaking_end is not None:
            self.on_speaking_end()

    def _update_output_wave(self, pcm_slice: np.ndarray) -> None:
        if pcm_slice.size == 0:
            return
        f32 = pcm_slice.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(f32), dtype=np.float32)))
        step = max(1, len(f32) // 64)
        sampled = f32[::step][:64]
        with self._wave_lock:
            self._latest_rms = rms
            if len(sampled) == 64:
                self._latest_wave[:] = sampled
            else:
                self._latest_wave[: len(sampled)] = sampled
                self._latest_wave[len(sampled) :] = 0.0

    def _resample_if_needed(self, pcm: np.ndarray) -> np.ndarray:
        if self._stream_sr == self.sample_rate or pcm.size == 0:
            return pcm
        from scipy.signal import resample_poly

        gcd = math.gcd(self._stream_sr, self.sample_rate)
        up = self._stream_sr // gcd
        down = self.sample_rate // gcd
        resampled = resample_poly(pcm.astype(np.float32), up, down)
        return np.clip(resampled, -32768.0, 32767.0).astype(np.int16)

    def _wait_pcm_drain_with_watchdog(self) -> None:
        """Wait until callback plays buffered PCM, aborting cleanly if device stalls."""
        last_consumed = self._samples_consumed
        last_progress_ts = time.perf_counter()

        while self._has_pending_pcm():
            if self._stop_event.is_set() or self._interrupt_event.is_set():
                self._clear_pcm_buffer()
                break

            now = time.perf_counter()
            cur_consumed = self._samples_consumed
            if cur_consumed != last_consumed:
                last_consumed = cur_consumed
                last_progress_ts = now
            elif (now - last_progress_ts) >= 1.8:
                # Output device (e.g. disconnected Bluetooth headset) stopped pulling frames
                self._clear_pcm_buffer()
                if self.on_stall_warning is not None:
                    self.on_stall_warning(
                        "Speaker device stalled (check Bluetooth/Speaker selection); continuing without audio."
                    )
                break

            time.sleep(0.03)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._queue.empty() and not self._has_pending_pcm():
                    self._set_speaking(False)
                    with self._wave_lock:
                        self._latest_rms = 0.0
                        self._latest_wave.fill(0.0)
                    self._idle_event.set()
                continue

            if text is None:
                self._queue.task_done()
                break

            if self._interrupt_event.is_set():
                self._queue.task_done()
                if self._queue.empty():
                    self._set_speaking(False)
                    self._idle_event.set()
                continue

            self._set_speaking(True)
            try:
                for pcm_chunk in self._synthesize_chunks(text):
                    if self._stop_event.is_set() or self._interrupt_event.is_set():
                        break
                    out_pcm = self._resample_if_needed(pcm_chunk)
                    if out_pcm.size > 0:
                        with self._pcm_lock:
                            self._pcm_chunks.append(out_pcm)

                silence_samples = int(self._stream_sr * config.TTS_SENTENCE_SILENCE)
                if (
                    silence_samples > 0
                    and not self._stop_event.is_set()
                    and not self._interrupt_event.is_set()
                ):
                    with self._pcm_lock:
                        self._pcm_chunks.append(np.zeros(silence_samples, dtype=np.int16))
            except Exception as exc:
                print(f"\n[TTS Error] Failed to synthesize/play sentence: {exc}")
            finally:
                self._queue.task_done()

            # If this was the last queued sentence, wait for speaker playback (with stall protection)
            if self._queue.empty():
                self._wait_pcm_drain_with_watchdog()
                if self._queue.empty():
                    self._set_speaking(False)
                    with self._wave_lock:
                        self._latest_rms = 0.0
                        self._latest_wave.fill(0.0)
                    self._idle_event.set()

        self._clear_pcm_buffer()
        self._set_speaking(False)
        with self._wave_lock:
            self._latest_rms = 0.0
            self._latest_wave.fill(0.0)
        self._idle_event.set()

    def close(self) -> None:
        """Stop worker thread and close speaker stream cleanly."""
        self.interrupt()
        self._stop_event.set()
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
