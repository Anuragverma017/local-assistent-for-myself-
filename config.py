"""Centralized configuration for the offline multilingual voice assistant.

Hardware target: ASUS TUF A15 (16 GB System RAM, NVIDIA RTX 2050 4 GB VRAM).
VRAM budget (< 3.8 GB total):
  - STT (faster-whisper small, int8_float16 on CUDA): ~0.7 GB
  - LLM (Ollama qwen3:4b, num_ctx=2048 on CUDA):     ~2.8 GB
  - VAD (silero-vad on CPU):                           0.0 GB
  - TTS (kokoro-onnx / piper-tts on CPU):              0.0 GB
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
PIPER_MODELS_DIR: Path = MODELS_DIR / "piper"
KOKORO_MODELS_DIR: Path = MODELS_DIR / "kokoro"

# ---------------------------------------------------------------------------
# Audio & Voice Activity Detection (VAD)
# ---------------------------------------------------------------------------
SAMPLE_RATE: int = 16000
CHANNELS: int = 1
# Silero VAD requires 512 samples per window at 16 kHz (32 ms per chunk)
VAD_CHUNK_SAMPLES: int = 512

# Sensitivity and turn-taking timings
VAD_THRESHOLD: float = 0.50
VAD_SILENCE_MS: int = 650        # Silence duration to mark end of user speech
VAD_SPEECH_PAD_MS: int = 250     # Pre-roll audio kept before speech onset
MIN_SPEECH_MS: int = 250         # Ignore ultra-short clicks/pops below this
MAX_UTTERANCE_SEC: float = 20.0  # Safety cap per utterance

# Lightweight RMS energy fallback threshold (used only if Silero VAD fails to load)
RMS_ENERGY_THRESHOLD: float = 0.015

# Short guard delay after TTS stops before unmuting mic (prevents room echo)
POST_TTS_MIC_GUARD_SEC: float = 0.18

# Optional explicit audio device indices (None = system default)
INPUT_DEVICE_INDEX: int | None = None
OUTPUT_DEVICE_INDEX: int | None = None

# ---------------------------------------------------------------------------
# Speech-to-Text (faster-whisper on RTX 2050 GPU)
# ---------------------------------------------------------------------------
WHISPER_MODEL_SIZE: str = "small"
WHISPER_DEVICE: str = "cuda"
WHISPER_COMPUTE_TYPE: str = "int8_float16"  # ~0.7 GB VRAM
WHISPER_BEAM_SIZE: int = 2
WHISPER_CPU_THREADS: int = 4

# Bilingual prompt encourages clean Devanagari Hindi + English recognition while
# keeping automatic language detection (language=None) enabled.
WHISPER_INITIAL_PROMPT: str = (
    "नमस्ते, hello! आज का weather कैसा है? Let's talk in हिन्दी, English, or Hinglish."
)

# ---------------------------------------------------------------------------
# Local LLM (Ollama API on RTX 2050 GPU)
# ---------------------------------------------------------------------------
OLLAMA_HOST: str = "http://localhost:11434"
OLLAMA_MODEL: str = "qwen3.5:4b"
OLLAMA_FALLBACK_MODEL: str = "gemma3:4b"

# Strict context cap keeps KV cache small so total VRAM stays under 3.8 GB
OLLAMA_NUM_CTX: int = 1536
OLLAMA_NUM_PREDICT: int = 180
OLLAMA_TEMPERATURE: float = 0.55
OLLAMA_KEEP_ALIVE: str = "10m"

# Rolling conversation memory (last 6 user+assistant turns = 12 messages)
MAX_HISTORY_TURNS: int = 6

SYSTEM_PROMPT: str = (
    "You are a fast, friendly, helpful personal voice assistant running offline on the user's laptop. "
    "Understand and reply in 1 to 2 concise natural spoken sentences matching the user's language: "
    "reply in English if they spoke English; reply in Hindi or Hinglish if they spoke Hindi or Hinglish. "
    "CRITICAL PRONUNCIATION RULE FOR HINDI AND HINGLISH: Always write all Hindi words in Devanagari "
    "script and keep English words in English letters. NEVER write Hindi words in Roman/English letters. "
    "Examples: "
    "User: 'What is the capital of India?' -> 'The capital of India is New Delhi.' "
    "User: 'Hello, kaise ho?' -> 'मैं बिल्कुल ठीक हूँ! बताइए, आज मैं आपकी क्या help कर सकता हूँ?' "
    "User: 'आज का मौसम कैसा है?' -> 'आज का मौसम काफी सुहावना लग रहा है।' "
    "NEVER output markdown symbols, bullet points, numbered lists, asterisks, underscores, hashtags, "
    "backticks, URLs, or emojis, because your output is read aloud directly."
)

# ---------------------------------------------------------------------------
# Text-to-Speech (Kokoro-ONNX primary & Piper fallback on CPU, 0 GB VRAM)
# ---------------------------------------------------------------------------
KOKORO_MODEL_URL: str = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL: str = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/voices-v1.0.bin"
)
KOKORO_MODEL_PATH: Path = KOKORO_MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES_PATH: Path = KOKORO_MODELS_DIR / "voices-v1.0.bin"
KOKORO_SPEED: float = 1.0

KOKORO_VOICES: dict[str, str] = {
    "hf_alpha": "Kokoro Hindi Female (Alpha)",
    "hf_beta": "Kokoro Hindi Female (Beta)",
    "hm_omega": "Kokoro Hindi Male (Omega)",
    "hm_psi": "Kokoro Hindi Male (Psi)",
}

PIPER_VOICES: dict[str, dict[str, str]] = {
    "hi_IN-rohan-medium": {
        "onnx_url": (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx"
        ),
        "json_url": (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx.json"
        ),
    },
    "hi_IN-priyamvada-medium": {
        "onnx_url": (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx"
        ),
        "json_url": (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx.json"
        ),
    },
}

AVAILABLE_VOICES: tuple[str, ...] = (
    "kokoro:hf_alpha",
    "kokoro:hf_beta",
    "kokoro:hm_omega",
    "kokoro:hm_psi",
    "piper:hi_IN-rohan-medium",
    "piper:hi_IN-priyamvada-medium",
)

# Active TTS voice (default: Kokoro Hindi Female Alpha)
TTS_VOICE_NAME: str = "kokoro:hf_alpha"
PIPER_DEFAULT_VOICE: str = "hi_IN-rohan-medium"
TTS_MODEL_PATH: Path = PIPER_MODELS_DIR / f"{PIPER_DEFAULT_VOICE}.onnx"
TTS_CONFIG_PATH: Path = PIPER_MODELS_DIR / f"{PIPER_DEFAULT_VOICE}.onnx.json"

# Piper speaking style tuning
TTS_LENGTH_SCALE: float = 1.0       # < 1.0 faster, > 1.0 slower
TTS_NOISE_SCALE: float = 0.667
TTS_NOISE_W: float = 0.8
TTS_SENTENCE_SILENCE: float = 0.12  # Brief natural pause between sentences (seconds)

# ---------------------------------------------------------------------------
# Voice Exit Commands (English, Hinglish, and Devanagari Hindi equivalents)
# ---------------------------------------------------------------------------
EXIT_COMMANDS: tuple[str, ...] = (
    "exit",
    "quit",
    "stop",
    "band kar",
    "band karo",
    "band kar do",
    "bandh karo",
    "ruk jao",
    "बंद कर",
    "बंद करो",
    "बंद कर दो",
    "रुक जाओ",
)
