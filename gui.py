"""Desktop GUI for the Offline Multilingual Voice Assistant (HI / EN / Hinglish).

Features:
- Professional scrollable bubble-style conversation view (user & streaming assistant cards).
- Dedicated Microphone Selection & Audio Input section with Mic Boost, VAD Sensitivity,
  live Mic Signal meter, Refresh Mics (hot-plug USB/Bluetooth), and Speaker selector.
- Live Process Queue indicator showing active stage, TTS queue, and pending chat turns.
- Real-time reactive audio waveform visualizer + Play / Stop / Clear Chat controls.
- Optional text input bar so you can either speak or type seamlessly.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk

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
    refresh_audio_backend,
)

# ---------------------------------------------------------------------------
# Dark Theme Palette
# ---------------------------------------------------------------------------
BG_ROOT = "#090E1A"
BG_PANEL = "#111827"
BG_CARD = "#1E293B"
BG_INPUT = "#0F172A"
BG_USER_BUBBLE = "#0D3B36"
BORDER_USER_BUBBLE = "#10B981"
BG_BOT_BUBBLE = "#172033"
BORDER_BOT_BUBBLE = "#334155"
BORDER = "#2D3A4F"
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

GAIN_OPTIONS: dict[str, float] = {
    "1x (Normal)": 1.0,
    "2x (Boost)": 2.0,
    "4x (High Boost)": 4.0,
    "6x (Max Boost)": 6.0,
}

SENSITIVITY_OPTIONS: dict[str, float] = {
    "High (Soft Voice)": 0.30,
    "Normal (0.50)": 0.50,
    "Strict (Noisy Room)": 0.70,
}

INPUT_PLACEHOLDER = "Type a message in Hindi, English, or Hinglish... (Press Enter to send)"


class VoiceAssistantGUI:
    """Tkinter desktop interface wrapping the offline STT -> LLM -> TTS pipeline."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Offline Multilingual Voice Assistant (HI / EN / Hinglish)")
        self.root.geometry("1060x820")
        self.root.minsize(860, 640)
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

        # Sequential turn queue & live queue telemetry
        self._turn_queue: queue.Queue[dict[str, object] | None] = queue.Queue()
        self._queue_lock = threading.Lock()
        self._active_stage: str = ""
        self._queued_labels: list[str] = []
        self._mic_devices: list[tuple[int | None, str]] = [(None, "System Default")]
        self._speaker_devices: list[tuple[int | None, str]] = [(None, "System Default")]

        # UI state & streaming bubble handles
        self._state = "Loading..."
        self._phase = 0.0
        self._smoothed_bars = np.zeros(44, dtype=np.float32)
        self._silent_mic_ticks = 0
        self._bubble_labels: list[tuple[tk.Label, float]] = []
        self._active_bot_label: tk.Label | None = None
        self._active_bot_meta: tk.Label | None = None
        self._active_bot_text: str = ""
        self._placeholder_active = True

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
        style.configure(
            "Dark.Vertical.TScrollbar",
            background=BG_CARD,
            troughcolor=BG_PANEL,
            bordercolor=BG_PANEL,
            arrowcolor=TEXT_MUTED,
            darkcolor=BG_CARD,
            lightcolor=BG_CARD,
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_BLUE)
        self.root.option_add("*TCombobox*Listbox.selectForeground", BG_ROOT)

    def _build_ui(self) -> None:
        # 1. Compact Header Bar
        header = tk.Frame(self.root, bg=BG_PANEL, padx=16, pady=9)
        header.pack(fill=tk.X)

        title_frame = tk.Frame(header, bg=BG_PANEL)
        title_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            title_frame,
            text="Local Multilingual Voice Assistant",
            font=("Segoe UI", 14, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
        ).pack(anchor="w")

        tk.Label(
            title_frame,
            text="Hindi • English • Hinglish  |  RTX 2050 STT/LLM + CPU Kokoro/Piper TTS",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor="w")

        right_pills = tk.Frame(header, bg=BG_PANEL)
        right_pills.pack(side=tk.RIGHT)

        self._queue_label = tk.Label(
            right_pills,
            text="Queue: Idle",
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self._queue_label.pack(side=tk.LEFT, padx=(0, 8))

        status_box = tk.Frame(
            right_pills,
            bg=BG_CARD,
            padx=11,
            pady=4,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        status_box.pack(side=tk.LEFT)

        self._status_dot = tk.Canvas(status_box, width=11, height=11, bg=BG_CARD, highlightthickness=0)
        self._status_dot.pack(side=tk.LEFT, padx=(0, 7))
        self._status_dot_id = self._status_dot.create_oval(1, 1, 10, 10, fill=ACCENT_BLUE, outline="")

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
        self._ttfa_label.pack(side=tk.LEFT, padx=(6, 0))

        # 2. Playback Controls & AI Models Bar
        controls = tk.Frame(self.root, bg=BG_ROOT, padx=16, pady=6)
        controls.pack(fill=tk.X)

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
            padx=14,
            pady=5,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._play_btn.pack(side=tk.LEFT, padx=(0, 6))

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
            padx=14,
            pady=5,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._stop_btn.pack(side=tk.LEFT, padx=(0, 6))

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
            padx=11,
            pady=5,
            cursor="hand2",
        )
        self._clear_btn.pack(side=tk.LEFT)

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
            width=15,
            style="Dark.TCombobox",
        )
        self._llm_combo.pack(side=tk.LEFT, padx=(0, 4))
        self._llm_combo.bind("<<ComboboxSelected>>", self._on_llm_selected)

        self._refresh_models_btn = tk.Button(
            model_frame,
            text="↻",
            command=self._refresh_ollama_models_async,
            font=("Segoe UI", 9, "bold"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self._refresh_models_btn.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(
            model_frame, text="Voice:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_ROOT
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._voice_var = tk.StringVar(value=config.TTS_VOICE_NAME)
        self._voice_combo = ttk.Combobox(
            model_frame,
            textvariable=self._voice_var,
            values=list(config.AVAILABLE_VOICES),
            state="readonly",
            width=23,
            style="Dark.TCombobox",
        )
        self._voice_combo.pack(side=tk.LEFT)
        self._voice_combo.bind("<<ComboboxSelected>>", self._on_voice_selected)

        # 3. Dedicated Microphone Selection & Audio Setup Section
        mic_card = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        mic_card.pack(fill=tk.X, padx=16, pady=(0, 6))

        mic_top = tk.Frame(mic_card, bg=BG_PANEL)
        mic_top.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            mic_top,
            text="MICROPHONE SELECTION & AUDIO INPUT",
            font=("Segoe UI", 8, "bold"),
            fg=ACCENT_BLUE,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT)

        meter_box = tk.Frame(mic_top, bg=BG_PANEL)
        meter_box.pack(side=tk.RIGHT)

        self._mic_signal_lbl = tk.Label(
            meter_box,
            text="Mic Signal: Waiting...",
            font=("Segoe UI", 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        )
        self._mic_signal_lbl.pack(side=tk.LEFT, padx=(0, 8))

        self._mic_meter = tk.Canvas(
            meter_box,
            width=120,
            height=10,
            bg=BG_INPUT,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self._mic_meter.pack(side=tk.LEFT)
        self._mic_meter_fill = self._mic_meter.create_rectangle(0, 0, 0, 10, fill=ACCENT_GREEN, outline="")

        mic_row = tk.Frame(mic_card, bg=BG_PANEL)
        mic_row.pack(fill=tk.X)

        tk.Label(
            mic_row, text="Mic:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_PANEL
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._mic_var = tk.StringVar(value="System Default")
        self._mic_combo = ttk.Combobox(
            mic_row,
            textvariable=self._mic_var,
            values=["System Default"],
            state="readonly",
            width=28,
            style="Dark.TCombobox",
        )
        self._mic_combo.pack(side=tk.LEFT, padx=(0, 4))
        self._mic_combo.bind("<<ComboboxSelected>>", self._on_mic_selected)

        self._refresh_devs_btn = tk.Button(
            mic_row,
            text="↻ Refresh Mics",
            command=self._refresh_audio_devices_full,
            font=("Segoe UI", 9, "bold"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self._refresh_devs_btn.pack(side=tk.LEFT, padx=(2, 10))

        tk.Label(
            mic_row, text="Boost:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_PANEL
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._gain_var = tk.StringVar(value="2x (Boost)")
        self._gain_combo = ttk.Combobox(
            mic_row,
            textvariable=self._gain_var,
            values=list(GAIN_OPTIONS.keys()),
            state="readonly",
            width=14,
            style="Dark.TCombobox",
        )
        self._gain_combo.pack(side=tk.LEFT, padx=(0, 10))
        self._gain_combo.bind("<<ComboboxSelected>>", self._on_gain_selected)

        tk.Label(
            mic_row, text="Sensitivity:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_PANEL
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._sens_var = tk.StringVar(value="High (Soft Voice)")
        self._sens_combo = ttk.Combobox(
            mic_row,
            textvariable=self._sens_var,
            values=list(SENSITIVITY_OPTIONS.keys()),
            state="readonly",
            width=16,
            style="Dark.TCombobox",
        )
        self._sens_combo.pack(side=tk.LEFT, padx=(0, 10))
        self._sens_combo.bind("<<ComboboxSelected>>", self._on_sensitivity_selected)

        tk.Label(
            mic_row, text="Speaker:", font=("Segoe UI", 9, "bold"), fg=TEXT_MUTED, bg=BG_PANEL
        ).pack(side=tk.LEFT, padx=(0, 4))

        self._speaker_var = tk.StringVar(value="System Default")
        self._speaker_combo = ttk.Combobox(
            mic_row,
            textvariable=self._speaker_var,
            values=["System Default"],
            state="readonly",
            width=24,
            style="Dark.TCombobox",
        )
        self._speaker_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._speaker_combo.bind("<<ComboboxSelected>>", self._on_speaker_selected)

        # 4. Compact Real-Time Audio Waveform Strip
        wave_card = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=12,
            pady=6,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        wave_card.pack(fill=tk.X, padx=16, pady=(0, 6))

        wave_header = tk.Frame(wave_card, bg=BG_PANEL)
        wave_header.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            wave_header,
            text="AUDIO WAVEFORM",
            font=("Segoe UI", 8, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT)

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
            height=36,
            bg=BG_INPUT,
            highlightthickness=0,
        )
        self._wave_canvas.pack(fill=tk.X)

        # 5. Large Professional Scrollable Chat Section
        self._chat_container = tk.Frame(
            self.root,
            bg=BG_PANEL,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self._chat_container.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))

        chat_topbar = tk.Frame(self._chat_container, bg="#0F172A", padx=14, pady=6)
        chat_topbar.pack(fill=tk.X)

        tk.Label(
            chat_topbar,
            text="CONVERSATION",
            font=("Segoe UI", 9, "bold"),
            fg=TEXT_MUTED,
            bg="#0F172A",
        ).pack(side=tk.LEFT)

        tk.Label(
            chat_topbar,
            text="Speak into your selected Mic or type below • Scrollable history",
            font=("Segoe UI", 8),
            fg="#64748B",
            bg="#0F172A",
        ).pack(side=tk.RIGHT)

        chat_body = tk.Frame(self._chat_container, bg=BG_PANEL)
        chat_body.pack(fill=tk.BOTH, expand=True)

        self._chat_canvas = tk.Canvas(
            chat_body,
            bg=BG_PANEL,
            highlightthickness=0,
            bd=0,
        )
        self._chat_scrollbar = ttk.Scrollbar(
            chat_body,
            orient=tk.VERTICAL,
            command=self._chat_canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self._chat_canvas.configure(yscrollcommand=self._chat_scrollbar.set)

        self._chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._chat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._chat_inner = tk.Frame(self._chat_canvas, bg=BG_PANEL, padx=14, pady=10)
        self._chat_window_id = self._chat_canvas.create_window(
            (0, 0), window=self._chat_inner, anchor="nw"
        )

        self._chat_inner.bind("<Configure>", self._on_chat_inner_configure)
        self._chat_canvas.bind("<Configure>", self._on_chat_canvas_configure)
        self.root.bind_all("<MouseWheel>", self._on_global_mousewheel)

        # 6. Modern Chat Input Composer
        input_outer = tk.Frame(self.root, bg=BG_ROOT, padx=16, pady=8)
        input_outer.pack(fill=tk.X)

        input_box = tk.Frame(
            input_outer,
            bg=BG_CARD,
            padx=10,
            pady=4,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        input_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self._text_entry = tk.Entry(
            input_box,
            font=("Segoe UI", 10),
            bg=BG_CARD,
            fg=TEXT_MUTED,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
        )
        self._text_entry.pack(fill=tk.X, ipady=6)
        self._text_entry.insert(0, INPUT_PLACEHOLDER)
        self._text_entry.bind("<FocusIn>", self._on_entry_focus_in)
        self._text_entry.bind("<FocusOut>", self._on_entry_focus_out)
        self._text_entry.bind("<Return>", self._on_send_text)

        self._send_btn = tk.Button(
            input_outer,
            text="Send  ➤",
            command=self._on_send_text,
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT_BLUE,
            fg=BG_ROOT,
            activebackground="#7DD3FC",
            activeforeground=BG_ROOT,
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self._send_btn.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Scrollable Professional Chat Bubbles
    # ------------------------------------------------------------------
    def _on_chat_inner_configure(self, _event: object = None) -> None:
        self._chat_canvas.configure(scrollregion=self._chat_canvas.bbox("all"))

    def _on_chat_canvas_configure(self, event: tk.Event) -> None:
        canvas_w = max(320, int(event.width))
        self._chat_canvas.itemconfigure(self._chat_window_id, width=canvas_w)
        # Re-wrap existing bubbles proportionally on resize
        for lbl, ratio in self._bubble_labels:
            if lbl.winfo_exists():
                lbl.configure(wraplength=max(220, int(canvas_w * ratio)))

    def _on_global_mousewheel(self, event: tk.Event) -> None:
        # Scroll chat whenever mouse pointer is over the conversation area
        try:
            x_root = self.root.winfo_pointerx()
            y_root = self.root.winfo_pointery()
            cx = self._chat_canvas.winfo_rootx()
            cy = self._chat_canvas.winfo_rooty()
            cw = self._chat_canvas.winfo_width()
            ch = self._chat_canvas.winfo_height()
            if cx <= x_root <= cx + cw and cy <= y_root <= cy + ch:
                delta = int(-1 * (event.delta / 120)) if event.delta else 0
                if delta != 0:
                    self._chat_canvas.yview_scroll(delta * 3, "units")
        except Exception:
            pass

    def _scroll_chat_to_bottom(self) -> None:
        self._chat_canvas.update_idletasks()
        self._chat_canvas.configure(scrollregion=self._chat_canvas.bbox("all"))
        self._chat_canvas.yview_moveto(1.0)

    def _copy_to_clipboard(self, text: str) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except Exception:
            pass

    def _add_notice_pill(self, text: str, is_error: bool = False) -> None:
        row = tk.Frame(self._chat_inner, bg=BG_PANEL, pady=3)
        row.pack(fill=tk.X)

        bg = "#2A1215" if is_error else "#152033"
        border = ACCENT_RED if is_error else BORDER
        fg = "#FCA5A5" if is_error else TEXT_MUTED

        pill = tk.Label(
            row,
            text=text,
            font=("Segoe UI", 9, "bold" if is_error else "normal"),
            fg=fg,
            bg=bg,
            padx=12,
            pady=4,
            wraplength=max(280, int(self._chat_canvas.winfo_width() * 0.85)),
            highlightthickness=1,
            highlightbackground=border,
        )
        pill.pack(anchor="center")
        self._bubble_labels.append((pill, 0.85))
        self._scroll_chat_to_bottom()

    def _add_user_bubble(self, lang: str, text: str) -> None:
        self._active_bot_label = None
        self._active_bot_meta = None
        self._active_bot_text = ""

        row = tk.Frame(self._chat_inner, bg=BG_PANEL, pady=5)
        row.pack(fill=tk.X)

        bubble = tk.Frame(
            row,
            bg=BG_USER_BUBBLE,
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground=BORDER_USER_BUBBLE,
        )
        bubble.pack(side=tk.RIGHT, anchor="e", padx=(60, 0))

        hdr = tk.Frame(bubble, bg=BG_USER_BUBBLE)
        hdr.pack(fill=tk.X, pady=(0, 3))

        source_tag = "Typed" if lang == "typed" else f"Mic • {lang}"
        ts = datetime.now().strftime("%H:%M")
        tk.Label(
            hdr,
            text=f"You  •  {source_tag}  •  {ts}",
            font=("Segoe UI", 8, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_USER_BUBBLE,
        ).pack(side=tk.LEFT)

        tk.Button(
            hdr,
            text="Copy",
            command=lambda t=text: self._copy_to_clipboard(t),
            font=("Segoe UI", 8),
            fg=TEXT_MUTED,
            bg=BG_USER_BUBBLE,
            activebackground="#115E59",
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            padx=4,
        ).pack(side=tk.RIGHT, padx=(10, 0))

        wrap_w = max(240, int(max(400, self._chat_canvas.winfo_width()) * 0.68))
        body = tk.Label(
            bubble,
            text=text,
            font=("Segoe UI", 10),
            fg=TEXT_PRIMARY,
            bg=BG_USER_BUBBLE,
            justify=tk.LEFT,
            anchor="w",
            wraplength=wrap_w,
        )
        body.pack(anchor="w")
        self._bubble_labels.append((body, 0.68))
        self._scroll_chat_to_bottom()

    def _append_bot_sentence(self, sentence: str) -> None:
        if self._active_bot_label is None or not self._active_bot_label.winfo_exists():
            row = tk.Frame(self._chat_inner, bg=BG_PANEL, pady=5)
            row.pack(fill=tk.X)

            bubble = tk.Frame(
                row,
                bg=BG_BOT_BUBBLE,
                padx=12,
                pady=8,
                highlightthickness=1,
                highlightbackground=BORDER_BOT_BUBBLE,
            )
            bubble.pack(side=tk.LEFT, anchor="w", padx=(0, 60))

            hdr = tk.Frame(bubble, bg=BG_BOT_BUBBLE)
            hdr.pack(fill=tk.X, pady=(0, 3))

            ts = datetime.now().strftime("%H:%M")
            meta_lbl = tk.Label(
                hdr,
                text=f"Assistant  •  {self._llm_var.get()}  •  {ts}",
                font=("Segoe UI", 8, "bold"),
                fg=ACCENT_BLUE,
                bg=BG_BOT_BUBBLE,
            )
            meta_lbl.pack(side=tk.LEFT)

            wrap_w = max(260, int(max(400, self._chat_canvas.winfo_width()) * 0.72))
            body = tk.Label(
                bubble,
                text=sentence,
                font=("Segoe UI", 10),
                fg="#E2E8F0",
                bg=BG_BOT_BUBBLE,
                justify=tk.LEFT,
                anchor="w",
                wraplength=wrap_w,
            )
            body.pack(anchor="w")

            tk.Button(
                hdr,
                text="Copy",
                command=lambda b=body: self._copy_to_clipboard(b.cget("text")),
                font=("Segoe UI", 8),
                fg=TEXT_MUTED,
                bg=BG_BOT_BUBBLE,
                activebackground=BG_CARD,
                activeforeground=TEXT_PRIMARY,
                relief=tk.FLAT,
                bd=0,
                cursor="hand2",
                padx=4,
            ).pack(side=tk.RIGHT, padx=(10, 0))

            self._active_bot_label = body
            self._active_bot_meta = meta_lbl
            self._active_bot_text = sentence
            self._bubble_labels.append((body, 0.72))
        else:
            self._active_bot_text = f"{self._active_bot_text} {sentence}".strip()
            self._active_bot_label.configure(text=self._active_bot_text)

        self._scroll_chat_to_bottom()

    def _finish_bot_bubble(self) -> None:
        self._active_bot_label = None
        self._active_bot_meta = None
        self._active_bot_text = ""

    # ------------------------------------------------------------------
    # Placeholder & Entry Helpers
    # ------------------------------------------------------------------
    def _on_entry_focus_in(self, _event: object = None) -> None:
        if self._text_entry.get() == INPUT_PLACEHOLDER:
            self._text_entry.delete(0, tk.END)
            self._text_entry.configure(fg=TEXT_PRIMARY)
            self._placeholder_active = False

    def _on_entry_focus_out(self, _event: object = None) -> None:
        if not self._text_entry.get().strip():
            self._text_entry.delete(0, tk.END)
            self._text_entry.insert(0, INPUT_PLACEHOLDER)
            self._text_entry.configure(fg=TEXT_MUTED)
            self._placeholder_active = True

    def _get_entry_text(self) -> str:
        raw = self._text_entry.get().strip()
        if not raw or raw == INPUT_PLACEHOLDER:
            return ""
        return raw

    # ------------------------------------------------------------------
    # Thread-Safe UI Queue & Event Handlers
    # ------------------------------------------------------------------
    def _post(self, event_type: str, payload: object = None) -> None:
        self._ui_queue.put((event_type, payload))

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
                self._finish_bot_bubble()
                self._add_notice_pill(f"• {payload}", is_error=False)
            elif evt == "err":
                self._finish_bot_bubble()
                self._add_notice_pill(f"⚠ {payload}", is_error=True)
            elif evt == "user_msg":
                lang, text = payload  # type: ignore[misc]
                self._add_user_bubble(str(lang), str(text))
            elif evt == "bot_sentence":
                self._append_bot_sentence(str(payload))
            elif evt == "bot_done":
                self._finish_bot_bubble()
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
        self._update_mic_meter()
        self._update_queue_badge()
        self.root.after(33, self._ui_tick)

    def _update_mic_meter(self) -> None:
        if self.listener is None or self._state != "Listening...":
            self._mic_meter.coords(self._mic_meter_fill, 0, 0, 0, 10)
            if self._state == "Speaking...":
                self._mic_signal_lbl.configure(text="Mic Paused (Speaking)", fg=ACCENT_VIOLET)
            elif self._state == "Stopped":
                self._mic_signal_lbl.configure(text="Mic Stopped", fg=TEXT_MUTED)
            return

        _, rms = self.listener.get_waveform_snapshot()
        level = min(1.0, rms * 14.0)
        fill_w = int(120 * level)
        color = ACCENT_GREEN if level < 0.75 else ACCENT_AMBER
        self._mic_meter.coords(self._mic_meter_fill, 0, 0, fill_w, 10)
        self._mic_meter.itemconfigure(self._mic_meter_fill, fill=color)

        if rms < 0.00015:
            self._silent_mic_ticks += 1
            if self._silent_mic_ticks > 45:
                self._mic_signal_lbl.configure(
                    text="No signal (check mute / switch Mic)", fg=ACCENT_AMBER
                )
        else:
            self._silent_mic_ticks = 0
            self._mic_signal_lbl.configure(text="Mic Signal: Active", fg=ACCENT_GREEN)

    def _update_queue_badge(self) -> None:
        with self._queue_lock:
            stage = self._active_stage
            waiting = list(self._queued_labels)

        tts_pending = self.playback.pending_count() if self.playback is not None else 0
        parts: list[str] = []
        if stage:
            parts.append(stage)
        if tts_pending > 0:
            parts.append(f"TTS: {tts_pending}")
        if waiting:
            preview = waiting[0][:22] + ("..." if len(waiting[0]) > 22 else "")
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
        h = max(28, canvas.winfo_height())
        mid_y = h / 2.0
        num_bars = len(self._smoothed_bars)
        self._phase += 0.22

        target = np.zeros(num_bars, dtype=np.float32)
        bar_color = STATE_COLORS.get(self._state, TEXT_MUTED)

        if self._state == "Listening..." and self.listener is not None:
            wave, rms = self.listener.get_waveform_snapshot()
            idx = np.linspace(0, len(wave) - 1, num_bars).astype(int)
            amps = np.abs(wave[idx])
            boosted = np.clip(amps * 6.5, 0.0, 1.0)
            idle_pulse = 0.07 + 0.04 * np.sin(self._phase + np.linspace(0, 2.0 * math.pi, num_bars))
            target = np.maximum(boosted, idle_pulse if rms < 0.01 else boosted)
        elif self._state == "Speaking..." and self.playback is not None:
            wave, rms = self.playback.get_waveform_snapshot()
            idx = np.linspace(0, len(wave) - 1, num_bars).astype(int)
            amps = np.abs(wave[idx])
            boosted = np.clip(amps * 4.5, 0.0, 1.0)
            target = np.maximum(boosted, 0.08) if rms > 0.002 else np.full(num_bars, 0.05, dtype=np.float32)
        elif self._state == "Thinking...":
            xs = np.linspace(0, 3.0 * math.pi, num_bars)
            target = 0.22 + 0.35 * (0.5 + 0.5 * np.sin(xs - self._phase * 1.6))
        elif self._state == "Loading...":
            xs = np.linspace(0, 2.0 * math.pi, num_bars)
            target = 0.14 + 0.16 * (0.5 + 0.5 * np.sin(xs + self._phase))
        else:
            target.fill(0.04)

        self._smoothed_bars = self._smoothed_bars * 0.55 + target * 0.45

        canvas.delete("all")
        canvas.create_line(0, mid_y, w, mid_y, fill="#1E293B", width=1)

        margin_x = 10.0
        usable_w = max(100.0, w - 2 * margin_x)
        slot_w = usable_w / num_bars
        bar_w = max(3.0, slot_w * 0.58)
        max_half_h = (h - 8.0) / 2.0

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
            self.listener.set_gain(GAIN_OPTIONS.get(self._gain_var.get(), 2.0))
            self.listener.set_vad_threshold(SENSITIVITY_OPTIONS.get(self._sens_var.get(), 0.30))

            self.playback = AudioPlaybackQueue(
                on_speaking_start=self.listener.pause,
                on_stall_warning=lambda msg: self._post("err", msg),
            )
            self._post("sys", f"CPU TTS ready (0 GB VRAM, {self.playback.sample_rate} Hz).")

            self.listener.start()
            self._post(
                "sys",
                f"Microphone active ({self.listener.vad.backend_name}). Select your preferred Mic above or start speaking!",
            )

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

    def on_clear_chat(self) -> None:
        """Clear displayed conversation bubbles and reset 6-turn rolling memory."""
        for child in self._chat_inner.winfo_children():
            child.destroy()
        self._bubble_labels.clear()
        self._finish_bot_bubble()
        if self.brain is not None:
            self.brain.clear_history()
        self._add_notice_pill("• Conversation cleared.", is_error=False)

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

    def _refresh_audio_devices_full(self) -> None:
        """Re-scan Windows PortAudio devices so newly connected USB/Bluetooth mics appear."""
        def _worker() -> None:
            try:
                was_running = self._running_event.is_set()
                if self.listener is not None:
                    self.listener.close()
                if self.playback is not None:
                    self.playback.interrupt()
                    try:
                        self.playback._stream.stop()
                        self.playback._stream.close()
                    except Exception:
                        pass

                refresh_audio_backend()
                self._mic_devices = list_input_devices()
                self._speaker_devices = list_output_devices()

                mic_name = self._mic_var.get()
                spk_name = self._speaker_var.get()
                mic_idx = next((i for i, n in self._mic_devices if n == mic_name), None)
                spk_idx = next((i for i, n in self._speaker_devices if n == spk_name), None)

                if self.playback is not None:
                    self.playback.device_index = spk_idx
                    self.playback._stream = self.playback._open_output_stream()
                if self.listener is not None:
                    self.listener.device_index = mic_idx
                    self.listener.start()
                    if was_running:
                        self.listener.resume()

                self.root.after(0, self._refresh_audio_devices)
                self._post("sys", f"Refreshed audio devices ({len(self._mic_devices) - 1} mics found).")
            except Exception as exc:
                self._post("err", f"Audio refresh error: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def _on_mic_selected(self, _event: object = None) -> None:
        if self.listener is None:
            return
        chosen_name = self._mic_var.get()
        dev_idx = next((idx for idx, name in self._mic_devices if name == chosen_name), None)

        def _swap() -> None:
            try:
                assert self.listener is not None
                self.listener.set_device(dev_idx)
                self._silent_mic_ticks = 0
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

    def _on_gain_selected(self, _event: object = None) -> None:
        if self.listener is None:
            return
        gain = GAIN_OPTIONS.get(self._gain_var.get(), 2.0)
        self.listener.set_gain(gain)
        self._post("sys", f"Mic boost set to {self._gain_var.get()}.")

    def _on_sensitivity_selected(self, _event: object = None) -> None:
        if self.listener is None:
            return
        thresh = SENSITIVITY_OPTIONS.get(self._sens_var.get(), 0.30)
        self.listener.set_vad_threshold(thresh)
        self._post("sys", f"VAD sensitivity set to {self._sens_var.get()}.")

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
        text = self._get_entry_text()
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

            # Immediately show what you spoke in the chat section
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

        def _cleanup_audio() -> None:
            if self.listener is not None:
                self.listener.close()
            if self.playback is not None:
                self.playback.close()

        t = threading.Thread(target=_cleanup_audio, daemon=True)
        t.start()
        t.join(timeout=1.2)
        try:
            self.root.unbind_all("<MouseWheel>")
        except Exception:
            pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    VoiceAssistantGUI(root)
    root.mainloop()
    os._exit(0)


if __name__ == "__main__":
    main()
