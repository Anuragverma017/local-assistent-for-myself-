"""Desktop GUI for the Offline Multilingual Voice Assistant (HI / EN / Hinglish).

Features:
- Live conversation transcript showing user speech/text and streaming assistant replies.
- Play / Stop buttons with instant TTS interruption and hands-free mic pause/resume.
- Live Ollama LLM model selector (with refresh) and CPU Piper TTS voice selector.
- Real-time reactive audio waveform visualizer for Listening, Thinking, and Speaking states.
- Optional text input bar so you can either speak or type.
"""

from __future__ import annotations

import math
import queue
import threading
import time
import tkinter as tk
from tkinter import scrolledtext, ttk

import numpy as np

import config
from assistant import (
    OllamaBrain,
    SentenceStreamSplitter,
    SpeechTranscriber,
    is_exit_command,
)
from audio_io import (
    AudioDeviceError,
    AudioInputListener,
    AudioPlaybackQueue,
    list_input_devices,
    list_output_devices,
)
# updated file is this 
# ---------------------------------------------------------------------------
# Dark Theme Palette
# ---------------------------------------------------------------------------
BG_ROOT = "#0B1120"
BG_PANEL = "#111827"
BG_CARD = "#1E293B"
BG_INPUT = "#0F172A"
BORDER = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_GREEN = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_VIOLET = "#A855F7"
ACCENT_RED = "#EF4444"

STATE_COLORS: dict[str, str] = {
    "Loading...": ACCENT_BLUE,
    "Listening...": ACCENT_GREEN,
    "Thinking...": ACCENT_AMBER,
    "Speaking...": ACCENT_VIOLET,
    "Stopped": TEXT_MUTED,
    "Error": ACCENT_RED,
}


class VoiceAssistantGUI:
    """Tkinter desktop interface wrapping the offline STT -> LLM -> TTS pipeline."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Offline Multilingual Voice Assistant (HI / EN / Hinglish)")
        self.root.geometry("920x700")
        self.root.minsize(760, 560)
        self.root.configure(bg=BG_ROOT)

        # Core engine components (loaded asynchronously in background)
        self.transcriber: SpeechTranscriber | None = None
        self.brain: OllamaBrain | None = None
        self.listener: AudioInputListener | None = None
        self.playback: AudioPlaybackQueue | None = None

        # Thread synchronization
        self._app_closing = threading.Event()
        self._backend_ready = threading.Event()
        self._running_event = threading.Event()   # Set when Play is active
        self._listen_stop_event = threading.Event()
        self._active_turn_cancel = threading.Event()
        self._cancel_lock = threading.Lock()
        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()

        # Turn queue for sequential voice + typed chat processing (with queue visibility)
        self._turn_queue: queue.Queue[dict[str, object] | None] = queue.Queue()
        self._queue_lock = threading.Lock()
        self._active_stage: str = ""
        self._queued_labels: list[str] = []
        self._mic_devices: list[tuple[int | None, str]] = [(None, "System Default")]
        self._speaker_devices: list[tuple[int | None, str]] = [(None, "System Default")]

        # UI state
        self._state = "Loading..."
        self._phase = 0.0
        self._smoothed_bars = np.zeros(44, dtype=np.float32)
        self._assistant_line_open = False

        self._setup_ttk_styles()
        self._build_ui()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(33, self._ui_tick)

        threading.Thread(target=self._initialize_backend, name="InitBackend", daemon=True).start()

    def _setup_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_CARD,
            background=BG_CARD,
            foreground=TEXT_PRIMARY,
            bordercolor=BORDER,
            arrowcolor=TEXT_PRIMARY,
            selectbackground=ACCENT_BLUE,
            selectforeground=BG_ROOT,
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_BLUE)
        self.root.option_add("*TCombobox*Listbox.selectForeground", BG_ROOT)

    def _build_ui(self) -> None:
        # 1. Header Bar
        header = tk.Frame(self.root, bg=BG_PANEL, padx=16, pady=12)
        header.pack(fill=tk.X)

        title_frame = tk.Frame(header, bg=BG_PANEL)
        title_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            title_frame,
            text="Local Voice Assistant",
            font=("Segoe UI", 15, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
        ).pack(anchor="w")

        tk.Label(
            title_frame,
            text="Hindi • English • Hinglish  |  RTX 2050 + CPU Kokoro/Piper TTS",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor="w")

        status_box = tk.Frame(header, bg=BG_CARD, padx=12, pady=6, highlightthickness=1, highlightbackground=BORDER)
        status_box.pack(side=tk.RIGHT)

        self._status_dot = tk.Canvas(status_box, width=12, height=12, bg=BG_CARD, highlightthickness=0)
        self._status_dot.pack(side=tk.LEFT, padx=(0, 8))
        self._status_dot_id = self._status_dot.create_oval(2, 2, 10, 10, fill=ACCENT_BLUE, outline="")

        self._status_label = tk.Label(
            status_box,
            text="Loading...",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        )
        self._status_label.pack(side=tk.LEFT)

        self._ttfa_label = tk.Label(
            status_box,
            text="",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        )
        self._ttfa_label.pack(side=tk.LEFT, padx=(8, 0))

        # 2. Controls & Model Selection Bar
        controls = tk.Frame(self.root, bg=BG_ROOT, padx=16, pady=10)
        controls.pack(fill=tk.X)

        # Left: Play / Stop / Clear buttons
        btn_frame = tk.Frame(controls, bg=BG_ROOT)
        btn_frame.pack(side=tk.LEFT)

        self._play_btn = tk.Button(
            btn_frame,
            text="▶  Play",
            command=self.on_play,
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT_GREEN,
            fg="#042F2E",
            activebackground="#34D399",
            activeforeground="#042F2E",
            relief=tk.FLAT,
            padx=16,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._play_btn.pack(side=tk.LEFT, padx=(0, 8))

        self._stop_btn = tk.Button(
            btn_frame,
            text="⏹  Stop",
            command=self.on_stop,
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT_RED,
            fg=TEXT_PRIMARY,
            activebackground="#F87171",
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=16,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._stop_btn.pack(side=tk.LEFT, padx=(0, 8))

        self._clear_btn = tk.Button(
            btn_frame,
            text="Clear Chat",
            command=self.on_clear_chat,
            font=("Segoe UI", 9),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self._clear_btn.pack(side=tk.LEFT)

        # Right: Model Selection Dropdowns
        model_frame = tk.Frame(controls, bg=BG_ROOT)
        model_frame.pack(side=tk.RIGHT)

        tk.Label(
            model_frame, text="LLM:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_ROOT
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._llm_var = tk.StringVar(value=config.OLLAMA_MODEL)
        self._llm_combo = ttk.Combobox(
            model_frame,
            textvariable=self._llm_var,
            values=[config.OLLAMA_MODEL],
            state="readonly",
            width=16,
            style="Dark.TCombobox",
        )
        self._llm_combo.pack(side=tk.LEFT, padx=(0, 4))
        self._llm_combo.bind("<<ComboboxSelected>>", self._on_llm_selected)

        self._refresh_models_btn = tk.Button(
            model_frame,
            text="↻",
            command=self._refresh_ollama_models_async,
            font=("Segoe UI", 10, "bold"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self._refresh_models_btn.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(
            model_frame, text="Voice:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_ROOT
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._voice_var = tk.StringVar(value=config.TTS_VOICE_NAME)
        self._voice_combo = ttk.Combobox(
            model_frame,
            textvariable=self._voice_var,
            values=list(config.AVAILABLE_VOICES),
            state="readonly",
            width=24,
            style="Dark.TCombobox",
        )
        self._voice_combo.pack(side=tk.LEFT)
        self._voice_combo.bind("<<ComboboxSelected>>", self._on_voice_selected)

        # 2b. Audio Device Selector & Live Process Queue Row
        dev_bar = tk.Frame(self.root, bg=BG_ROOT, padx=16, pady=2)
        dev_bar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            dev_bar, text="Mic:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_ROOT
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._mic_var = tk.StringVar(value="System Default")
        self._mic_combo = ttk.Combobox(
            dev_bar,
            textvariable=self._mic_var,
            values=["System Default"],
            state="readonly",
            width=26,
            style="Dark.TCombobox",
        )
        self._mic_combo.pack(side=tk.LEFT, padx=(0, 4))
        self._mic_combo.bind("<<ComboboxSelected>>", self._on_mic_selected)

        tk.Label(
            dev_bar, text="Speaker:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_ROOT
        ).pack(side=tk.LEFT, padx=(8, 4))

        self._speaker_var = tk.StringVar(value="System Default")
        self._speaker_combo = ttk.Combobox(
            dev_bar,
            textvariable=self._speaker_var,
            values=["System Default"],
            state="readonly",
            width=26,
            style="Dark.TCombobox",
        )
        self._speaker_combo.pack(side=tk.LEFT, padx=(0, 4))
        self._speaker_combo.bind("<<ComboboxSelected>>", self._on_speaker_selected)

        self._refresh_devs_btn = tk.Button(
            dev_bar,
            text="↻",
            command=self._refresh_audio_devices,
            font=("Segoe UI", 9, "bold"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=7,
            pady=1,
            cursor="hand2",
        )
        self._refresh_devs_btn.pack(side=tk.LEFT, padx=(2, 8))

        self._queue_label = tk.Label(
            dev_bar,
            text="Queue: Idle",
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            padx=10,
            pady=3,
        )
        self._queue_label.pack(side=tk.RIGHT)

        # 3. Real-Time Waveform Visualizer
        wave_card = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=12,
            pady=10,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        wave_card.pack(fill=tk.X, padx=16, pady=(0, 10))

        wave_header = tk.Frame(wave_card, bg=BG_PANEL)
        wave_header.pack(fill=tk.X, pady=(0, 6))

        self._wave_title = tk.Label(
            wave_header,
            text="REAL-TIME AUDIO WAVE",
            font=("Segoe UI", 8, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        )
        self._wave_title.pack(side=tk.LEFT)

        self._wave_activity = tk.Label(
            wave_header,
            text="Initializing engines...",
            font=("Segoe UI", 9),
            fg=ACCENT_BLUE,
            bg=BG_PANEL,
        )
        self._wave_activity.pack(side=tk.RIGHT)

        self._wave_canvas = tk.Canvas(
            wave_card,
            height=84,
            bg=BG_INPUT,
            highlightthickness=0,
        )
        self._wave_canvas.pack(fill=tk.X)

        # 4. Conversation Transcript Panel
        chat_frame = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=2,
            pady=2,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 10))

        self._chat = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=14,
            pady=12,
            state=tk.DISABLED,
        )
        self._chat.pack(fill=tk.BOTH, expand=True)

        self._chat.tag_configure("user_label", foreground=ACCENT_GREEN, font=("Segoe UI", 10, "bold"))
        self._chat.tag_configure("user_text", foreground=TEXT_PRIMARY, font=("Segoe UI", 10), lmargin1=10, lmargin2=10)
        self._chat.tag_configure("bot_label", foreground=ACCENT_BLUE, font=("Segoe UI", 10, "bold"))
        self._chat.tag_configure("bot_text", foreground="#E2E8F0", font=("Segoe UI", 10), lmargin1=10, lmargin2=10)
        self._chat.tag_configure("sys_note", foreground=TEXT_MUTED, font=("Segoe UI", 9, "italic"))
        self._chat.tag_configure("err_note", foreground=ACCENT_RED, font=("Segoe UI", 9, "bold"))

        # 5. Optional Text Prompt Bar
        input_bar = tk.Frame(self.root, bg=BG_ROOT, padx=16, pady=10)
        input_bar.pack(fill=tk.X)

        self._text_entry = tk.Entry(
            input_bar,
            font=("Segoe UI", 10),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT_BLUE,
        )
        self._text_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self._text_entry.bind("<Return>", self._on_send_text)

        self._send_btn = tk.Button(
            input_bar,
            text="Send",
            command=self._on_send_text,
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT_BLUE,
            fg=BG_ROOT,
            activebackground="#7DD3FC",
            activeforeground=BG_ROOT,
            relief=tk.FLAT,
            padx=18,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._send_btn.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Thread-Safe UI Queue & Event Handlers
    # ------------------------------------------------------------------
    def _post(self, event_type: str, payload: object = None) -> None:
        self._ui_queue.put((event_type, payload))

    def _append_chat(self, text: str, tag: str) -> None:
        self._chat.configure(state=tk.NORMAL)
        self._chat.insert(tk.END, text, tag)
        self._chat.see(tk.END)
        self._chat.configure(state=tk.DISABLED)

    def _set_ui_state(self, state: str, detail: str = "") -> None:
        self._state = state
        color = STATE_COLORS.get(state, TEXT_MUTED)
        self._status_label.configure(text=state, fg=color)
        self._status_dot.itemconfigure(self._status_dot_id, fill=color)
        if detail:
            self._wave_activity.configure(text=detail, fg=color)

        ready = self._backend_ready.is_set()
        if not ready:
            self._play_btn.configure(state=tk.DISABLED)
            self._stop_btn.configure(state=tk.DISABLED)
            self._send_btn.configure(state=tk.DISABLED)
        elif state in ("Stopped", "Error"):
            self._play_btn.configure(state=tk.NORMAL)
            self._stop_btn.configure(state=tk.DISABLED)
            self._send_btn.configure(state=tk.NORMAL)
        else:
            self._play_btn.configure(state=tk.DISABLED)
            self._stop_btn.configure(state=tk.NORMAL)
            self._send_btn.configure(state=tk.NORMAL)

    def _ui_tick(self) -> None:
        if self._app_closing.is_set():
            return

        # Drain queued UI events from worker threads
        while True:
            try:
                evt, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if evt == "state":
                state_name, detail = payload  # type: ignore[misc]
                self._set_ui_state(str(state_name), str(detail))
            elif evt == "ttfa":
                self._ttfa_label.configure(text=f"• {float(payload):.2f}s TTFA")
            elif evt == "sys":
                self._assistant_line_open = False
                self._append_chat(f"• {payload}\n", "sys_note")
            elif evt == "err":
                self._assistant_line_open = False
                self._append_chat(f"[Error] {payload}\n", "err_note")
            elif evt == "user_msg":
                lang, text = payload  # type: ignore[misc]
                self._assistant_line_open = False
                self._append_chat(f"\nYou ({lang}):\n", "user_label")
                self._append_chat(f"{text}\n", "user_text")
            elif evt == "bot_sentence":
                sentence = str(payload)
                if not self._assistant_line_open:
                    self._append_chat(f"\nAssistant ({self._llm_var.get()}):\n", "bot_label")
                    self._append_chat(sentence, "bot_text")
                    self._assistant_line_open = True
                else:
                    self._append_chat(f" {sentence}", "bot_text")
            elif evt == "bot_done":
                if self._assistant_line_open:
                    self._append_chat("\n", "bot_text")
                    self._assistant_line_open = False
            elif evt == "models":
                models = list(payload)  # type: ignore[arg-type]
                if models:
                    self._llm_combo.configure(values=models)
                    if self.brain and self.brain.model_name in models:
                        self._llm_var.set(self.brain.model_name)
                    elif self._llm_var.get() not in models:
                        self._llm_var.set(models[0])
            elif evt == "ready":
                self._set_ui_state("Listening...", "Microphone live — speak in Hindi, English, or Hinglish")

        self._draw_waveform()
        self._update_queue_badge()
        self.root.after(33, self._ui_tick)

    def _update_queue_badge(self) -> None:
        with self._queue_lock:
            stage = self._active_stage
            waiting = list(self._queued_labels)

        tts_pending = self.playback.pending_count() if self.playback is not None else 0
        parts: list[str] = []
        if stage:
            parts.append(stage)
        if tts_pending > 0:
            parts.append(f"TTS: {tts_pending} in queue")
        if waiting:
            preview = waiting[0][:24] + ("..." if len(waiting[0]) > 24 else "")
            parts.append(f"{len(waiting)} queued ({preview})")

        if not parts:
            self._queue_label.configure(text="Queue: Idle", fg=TEXT_MUTED)
        else:
            total = len(waiting) + (1 if stage else 0) + tts_pending
            self._queue_label.configure(
                text=f"Process in Queue ({total}): " + " • ".join(parts),
                fg=ACCENT_AMBER,
            )

    def _set_active_stage(self, stage: str) -> None:
        with self._queue_lock:
            self._active_stage = stage

    def _draw_waveform(self) -> None:
        canvas = self._wave_canvas
        w = max(200, canvas.winfo_width())
        h = max(40, canvas.winfo_height())
        mid_y = h / 2.0
        num_bars = len(self._smoothed_bars)
        self._phase += 0.22

        target = np.zeros(num_bars, dtype=np.float32)
        bar_color = STATE_COLORS.get(self._state, TEXT_MUTED)

        if self._state == "Listening..." and self.listener is not None:
            wave, rms = self.listener.get_waveform_snapshot()
            idx = np.linspace(0, len(wave) - 1, num_bars).astype(int)
            amps = np.abs(wave[idx])
            # Amplify typical mic speech levels cleanly while keeping subtle idle ripple
            boosted = np.clip(amps * 6.5, 0.0, 1.0)
            idle_pulse = 0.06 + 0.03 * np.sin(self._phase + np.linspace(0, 2.0 * math.pi, num_bars))
            target = np.maximum(boosted, idle_pulse if rms < 0.01 else boosted)
        elif self._state == "Speaking..." and self.playback is not None:
            wave, rms = self.playback.get_waveform_snapshot()
            idx = np.linspace(0, len(wave) - 1, num_bars).astype(int)
            amps = np.abs(wave[idx])
            boosted = np.clip(amps * 4.5, 0.0, 1.0)
            if rms > 0.002:
                target = np.maximum(boosted, 0.08)
            else:
                target.fill(0.05)
        elif self._state == "Thinking...":
            xs = np.linspace(0, 3.0 * math.pi, num_bars)
            target = 0.18 + 0.28 * (0.5 + 0.5 * np.sin(xs - self._phase * 1.6))
        elif self._state == "Loading...":
            xs = np.linspace(0, 2.0 * math.pi, num_bars)
            target = 0.12 + 0.14 * (0.5 + 0.5 * np.sin(xs + self._phase))
        else:
            target.fill(0.03)

        # Smooth attack / decay for fluid 30 FPS motion
        self._smoothed_bars = self._smoothed_bars * 0.55 + target * 0.45

        canvas.delete("all")
        canvas.create_line(0, mid_y, w, mid_y, fill="#1E293B", width=1)

        margin_x = 12.0
        usable_w = max(100.0, w - 2 * margin_x)
        slot_w = usable_w / num_bars
        bar_w = max(3.0, slot_w * 0.58)
        max_half_h = (h - 14.0) / 2.0

        for i, val in enumerate(self._smoothed_bars):
            cx = margin_x + (i + 0.5) * slot_w
            half_h = max(2.0, float(val) * max_half_h)
            canvas.create_rectangle(
                cx - bar_w / 2.0,
                mid_y - half_h,
                cx + bar_w / 2.0,
                mid_y + half_h,
                fill=bar_color,
                outline="",
            )

    # ------------------------------------------------------------------
    # Backend Initialization & Controls
    # ------------------------------------------------------------------
    def _initialize_backend(self) -> None:
        try:
            self._post("state", ("Loading...", "Loading faster-whisper 'small' on RTX 2050..."))
            self._post("sys", "Loading Speech-to-Text (faster-whisper small, CUDA int8_float16)...")
            self.transcriber = SpeechTranscriber()
            self._post("sys", "STT ready (~0.7 GB VRAM).")

            self._post("state", ("Loading...", f"Connecting to Ollama ({config.OLLAMA_HOST})..."))
            self.brain = OllamaBrain()
            models = self.brain.list_models()
            self._post("models", models)
            self._post("sys", f"LLM connected: {self.brain.model_name} (num_ctx={config.OLLAMA_NUM_CTX}).")

            self._post("state", ("Loading...", f"Loading TTS ({config.TTS_VOICE_NAME}) on CPU..."))
            self.listener = AudioInputListener()
            self.playback = AudioPlaybackQueue(
                on_speaking_start=self.listener.pause,
                on_stall_warning=lambda msg: self._post("err", msg),
            )
            self._post("sys", f"CPU TTS ready (0 GB VRAM, {self.playback.sample_rate} Hz).")

            self.listener.start()
            self._post("sys", f"Microphone active ({self.listener.vad.backend_name}). Ready!")

            self.root.after(0, self._refresh_audio_devices)
            self._backend_ready.set()
            self._running_event.set()
            self._post("ready", None)

            threading.Thread(target=self._turn_worker, name="TurnWorker", daemon=True).start()
            threading.Thread(target=self._voice_loop, name="VoiceLoop", daemon=True).start()

        except (FileNotFoundError, AudioDeviceError, RuntimeError) as exc:
            self._post("err", str(exc))
            self._post("state", ("Error", str(exc)))
        except Exception as exc:
            self._post("err", f"Unexpected startup error: {exc}")
            self._post("state", ("Error", str(exc)))

    def _new_turn_cancel_event(self) -> threading.Event:
        """Create a fresh per-turn cancellation event so Stop->Play never revives old turns."""
        with self._cancel_lock:
            self._active_turn_cancel.set()
            evt = threading.Event()
            self._active_turn_cancel = evt
            return evt

    def _cancel_active_turn(self) -> None:
        with self._cancel_lock:
            self._active_turn_cancel.set()

    def on_play(self) -> None:
        """Start or resume hands-free listening."""
        if self.listener is None or self.playback is None:
            return
        self._listen_stop_event.clear()
        self._running_event.set()
        self.listener.resume()
        self._post("state", ("Listening...", "Microphone live — speak in Hindi, English, or Hinglish"))

    def on_stop(self) -> None:
        """Immediately halt TTS speaking, cancel queued/active turns, and pause mic."""
        self._running_event.clear()
        self._cancel_active_turn()
        self._listen_stop_event.set()
        self._drain_turn_queue()
        self._set_active_stage("")
        if self.playback is not None:
            self.playback.interrupt()
        if self.listener is not None:
            self.listener.pause()
        self._post("bot_done", None)
        self._post("state", ("Stopped", "Stopped — press ▶ Play to resume listening"))

    def _drain_turn_queue(self) -> None:
        with self._queue_lock:
            self._queued_labels.clear()
        while True:
            try:
                item = self._turn_queue.get_nowait()
                if item is None:
                    self._turn_queue.put(None)
                    break
                self._turn_queue.task_done()
            except queue.Empty:
                break

    def _refresh_audio_devices(self) -> None:
        self._mic_devices = list_input_devices()
        mic_names = [name for _, name in self._mic_devices]
        self._mic_combo.configure(values=mic_names)
        if self._mic_var.get() not in mic_names and mic_names:
            self._mic_var.set(mic_names[0])

        self._speaker_devices = list_output_devices()
        spk_names = [name for _, name in self._speaker_devices]
        self._speaker_combo.configure(values=spk_names)
        if self._speaker_var.get() not in spk_names and spk_names:
            self._speaker_var.set(spk_names[0])

    def _on_mic_selected(self, _event: object = None) -> None:
        if self.listener is None:
            return
        chosen_name = self._mic_var.get()
        dev_idx = next((idx for idx, name in self._mic_devices if name == chosen_name), None)

        def _swap() -> None:
            try:
                assert self.listener is not None
                self.listener.set_device(dev_idx)
                self._post("sys", f"Switched microphone to '{chosen_name}'.")
            except Exception as exc:
                self._post("err", f"Failed to switch microphone: {exc}")

        threading.Thread(target=_swap, daemon=True).start()

    def _on_speaker_selected(self, _event: object = None) -> None:
        if self.playback is None:
            return
        chosen_name = self._speaker_var.get()
        dev_idx = next((idx for idx, name in self._speaker_devices if name == chosen_name), None)

        def _swap() -> None:
            try:
                assert self.playback is not None
                self.playback.set_device(dev_idx)
                self._post("sys", f"Switched speaker to '{chosen_name}'.")
            except Exception as exc:
                self._post("err", f"Failed to switch speaker: {exc}")

        threading.Thread(target=_swap, daemon=True).start()

    def on_clear_chat(self) -> None:
        """Clear displayed conversation and reset 6-turn rolling memory."""
        self._chat.configure(state=tk.NORMAL)
        self._chat.delete("1.0", tk.END)
        self._chat.configure(state=tk.DISABLED)
        self._assistant_line_open = False
        if self.brain is not None:
            self.brain.clear_history()
        self._append_chat("• Conversation cleared.\n", "sys_note")

    def _refresh_ollama_models_async(self) -> None:
        if self.brain is None:
            return

        def _worker() -> None:
            try:
                assert self.brain is not None
                models = self.brain.list_models()
                self._post("models", models)
                self._post("sys", f"Refreshed Ollama models ({len(models)} found).")
            except Exception as exc:
                self._post("err", f"Could not refresh Ollama models: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def _on_llm_selected(self, _event: object = None) -> None:
        if self.brain is None:
            return
        chosen = self._llm_var.get().strip()
        if chosen and chosen != self.brain.model_name:
            self.brain.set_model(chosen)
            self._post("sys", f"Switched LLM model to '{chosen}'.")

    def _on_voice_selected(self, _event: object = None) -> None:
        if self.playback is None:
            return
        voice_spec = self._voice_var.get().strip()
        if voice_spec.startswith("kokoro:"):
            if not config.KOKORO_MODEL_PATH.exists() or not config.KOKORO_VOICES_PATH.exists():
                self._post(
                    "err",
                    "Kokoro model files not downloaded yet. Run: python setup_models.py",
                )
                return
        else:
            piper_name = voice_spec.split(":", 1)[1] if ":" in voice_spec else voice_spec
            onnx_path = config.PIPER_MODELS_DIR / f"{piper_name}.onnx"
            json_path = config.PIPER_MODELS_DIR / f"{piper_name}.onnx.json"
            if not onnx_path.exists() or not json_path.exists():
                self._post(
                    "err",
                    f"Voice '{piper_name}' is not downloaded yet. Run: python setup_models.py --voice {piper_name}",
                )
                return

        def _swap() -> None:
            try:
                assert self.playback is not None
                self.playback.reload_voice(voice_spec)
                self._post("sys", f"Switched CPU TTS voice to '{voice_spec}'.")
            except Exception as exc:
                self._post("err", f"Failed to switch voice: {exc}")

        threading.Thread(target=_swap, daemon=True).start()

    def _on_send_text(self, _event: object = None) -> None:
        if not self._backend_ready.is_set() or self.brain is None or self.playback is None:
            return
        text = self._text_entry.get().strip()
        if not text:
            return
        self._text_entry.delete(0, tk.END)

        self._enqueue_turn(
            user_text=text,
            lang="typed",
            turn_start=time.perf_counter(),
            already_logged=False,
        )

    def _enqueue_turn(
        self,
        user_text: str,
        lang: str,
        turn_start: float,
        already_logged: bool = False,
    ) -> None:
        with self._queue_lock:
            self._queued_labels.append(user_text)
        self._turn_queue.put(
            {
                "text": user_text,
                "lang": lang,
                "turn_start": turn_start,
                "already_logged": already_logged,
            }
        )

    # ------------------------------------------------------------------
    # Real-Time Voice Loop & Sequential Turn Worker
    # ------------------------------------------------------------------
    def _turn_worker(self) -> None:
        while not self._app_closing.is_set():
            try:
                item = self._turn_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                self._turn_queue.task_done()
                break

            user_text = str(item["text"])
            lang = str(item["lang"])
            turn_start = float(item["turn_start"])
            already_logged = bool(item["already_logged"])

            with self._queue_lock:
                if self._queued_labels:
                    self._queued_labels.pop(0)

            cancel_evt = self._new_turn_cancel_event()
            try:
                self._handle_user_input(
                    user_text,
                    lang=lang,
                    cancel_event=cancel_evt,
                    turn_start=turn_start,
                    already_logged=already_logged,
                )
            finally:
                self._set_active_stage("")
                self._turn_queue.task_done()

    def _voice_loop(self) -> None:
        assert self.listener and self.transcriber and self.brain and self.playback

        while not self._app_closing.is_set():
            if not self._running_event.is_set():
                time.sleep(0.08)
                continue

            self._listen_stop_event.clear()
            self._post("state", ("Listening...", "Microphone live — speak in Hindi, English, or Hinglish"))
            audio = self.listener.listen_utterance(self._listen_stop_event)

            if self._app_closing.is_set():
                break
            if audio is None or not self._running_event.is_set():
                continue

            turn_start = time.perf_counter()
            self._set_active_stage("Transcribing speech")
            self._post("state", ("Thinking...", "Transcribing speech on RTX 2050..."))

            try:
                transcript, lang = self.transcriber.transcribe(audio)
            except Exception as exc:
                self._set_active_stage("")
                self._post("err", f"STT error: {exc}")
                continue

            if not transcript:
                self._set_active_stage("")
                self._post("state", ("Listening...", "Didn't catch speech clearly — listening again"))
                continue

            # Always display what the user spoke in the chat section immediately
            self._post("user_msg", (lang, transcript))

            if is_exit_command(transcript):
                self._set_active_stage("Speaking goodbye")
                self._post("state", ("Speaking...", "Speaking goodbye..."))
                bye = "ठीक है, मैं रुक रहा हूँ। जब ज़रूरत हो Play दबाइए!"
                self._post("bot_sentence", bye)
                self._post("bot_done", None)
                self.listener.pause()
                self.playback.enqueue(bye)
                self.playback.wait_until_done(timeout=10.0)
                self._set_active_stage("")
                self.on_stop()
                continue

            # Pause mic while this turn is processed so speaker echo isn't captured
            self.listener.pause()
            self._enqueue_turn(
                user_text=transcript,
                lang=lang,
                turn_start=turn_start,
                already_logged=True,
            )

    def _handle_user_input(
        self,
        user_text: str,
        lang: str,
        cancel_event: threading.Event,
        turn_start: float | None = None,
        already_logged: bool = False,
    ) -> None:
        assert self.brain and self.playback and self.listener

        if cancel_event.is_set() or self._app_closing.is_set():
            return

        start_ts = turn_start or time.perf_counter()
        if not already_logged:
            self._post("user_msg", (lang, user_text))

        self._set_active_stage("Generating reply")
        self._post("state", ("Thinking...", f"Generating reply with {self.brain.model_name}..."))

        splitter = SentenceStreamSplitter()
        first_audio_pushed = False

        def _emit_sentence(sentence: str) -> None:
            nonlocal first_audio_pushed
            if cancel_event.is_set():
                return
            if not first_audio_pushed:
                self.listener.pause()
                ttfa = time.perf_counter() - start_ts
                self._post("ttfa", ttfa)
                self._set_active_stage("Speaking")
                self._post("state", ("Speaking...", f"Speaking via {self._voice_var.get()} (CPU)"))
                first_audio_pushed = True
            self._post("bot_sentence", sentence)
            self.playback.enqueue(sentence)

        try:
            for token_chunk in self.brain.stream_reply(
                user_text, cancel_event=cancel_event
            ):
                if cancel_event.is_set() or self._app_closing.is_set():
                    break
                for sentence in splitter.feed(token_chunk):
                    _emit_sentence(sentence)

            if not cancel_event.is_set() and not self._app_closing.is_set():
                remainder = splitter.flush()
                if remainder:
                    _emit_sentence(remainder)

            self._post("bot_done", None)

            if first_audio_pushed:
                self.playback.wait_until_done()

            self._set_active_stage("")

            # Only resume mic if listening is active and no further turns are queued
            if (
                self._running_event.is_set()
                and self._turn_queue.empty()
                and not cancel_event.is_set()
                and not self._app_closing.is_set()
            ):
                time.sleep(config.POST_TTS_MIC_GUARD_SEC)
                self.listener.resume()
                self._post("state", ("Listening...", "Microphone live — speak in Hindi, English, or Hinglish"))
            elif not self._running_event.is_set():
                self._post("state", ("Stopped", "Stopped — press ▶ Play to resume listening"))

        except Exception as exc:
            self._set_active_stage("")
            self._post("bot_done", None)
            self._post("err", f"Ollama error: {exc}")
            if self._running_event.is_set():
                self.listener.resume()
                self._post("state", ("Listening...", "Microphone live"))
            else:
                self._post("state", ("Stopped", "Ready"))

    def _on_close(self) -> None:
        self._app_closing.set()
        self._running_event.clear()
        self._cancel_active_turn()
        self._listen_stop_event.set()
        self._drain_turn_queue()
        self._turn_queue.put(None)
        if self.listener is not None:
            self.listener.close()
        if self.playback is not None:
            self.playback.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    VoiceAssistantGUI(root)
    root.mainloop()
    # Cleanly exit without Windows CTranslate2 CUDA teardown hangs
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
