"""One-click setup and verification utility for the offline voice assistant.

Tasks performed:
1. Downloads missing Piper TTS Indian voice (.onnx and .onnx.json) from Hugging Face.
2. Verifies NVIDIA CUDA availability in PyTorch / CTranslate2 and checks VRAM budget.
3. Checks that the local Ollama daemon is running and `qwen3:4b` (or fallback) is pulled.
4. Optionally pulls the Ollama model or pre-caches Silero VAD + Whisper `small`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import requests

import config


def _print_header(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def download_file(url: str, dest_path: Path, label: str) -> bool:
    """Download a file with streaming progress and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    print(f"Downloading {label}...")
    print(f"  URL : {url}")
    print(f"  Dest: {dest_path}")

    try:
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            downloaded = 0

            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = min(100.0, (downloaded / total_bytes) * 100.0)
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total_bytes / (1024 * 1024)
                        print(
                            f"\r  Progress: {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MB)",
                            end="",
                            flush=True,
                        )
            print()

        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            print(f"[ERROR] Downloaded file for {label} was empty.")
            return False

        shutil.move(str(tmp_path), str(dest_path))
        print(f"[OK] Saved {dest_path.name}")
        return True

    except requests.RequestException as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"\n[ERROR] Failed to download {label}: {exc}")
        return False


def ensure_piper_voice(voice_name: str) -> bool:
    """Ensure the selected Piper .onnx and .onnx.json files exist locally."""
    _print_header(f"1. Piper TTS Indian Voice ({voice_name})")

    if voice_name not in config.PIPER_VOICES:
        available = ", ".join(config.PIPER_VOICES.keys())
        print(f"[ERROR] Unknown voice '{voice_name}'. Available: {available}")
        return False

    voice_info = config.PIPER_VOICES[voice_name]
    onnx_path = config.PIPER_MODELS_DIR / f"{voice_name}.onnx"
    json_path = config.PIPER_MODELS_DIR / f"{voice_name}.onnx.json"

    ok = True
    if onnx_path.exists() and onnx_path.stat().st_size > 1_000_000:
        size_mb = onnx_path.stat().st_size / (1024 * 1024)
        print(f"[OK] Model already present: {onnx_path} ({size_mb:.1f} MB)")
    else:
        ok = download_file(voice_info["onnx_url"], onnx_path, f"{voice_name}.onnx") and ok

    if json_path.exists() and json_path.stat().st_size > 100:
        print(f"[OK] Config already present: {json_path}")
    else:
        ok = download_file(voice_info["json_url"], json_path, f"{voice_name}.onnx.json") and ok

    return ok


def ensure_kokoro_models() -> bool:
    """Ensure Kokoro v1.0 ONNX model and voices bundle exist locally."""
    _print_header("1b. Kokoro-82M CPU TTS (Natural Hindi + English)")
    ok = True
    for label, path, url, min_size in (
        ("kokoro-v1.0.onnx", config.KOKORO_MODEL_PATH, config.KOKORO_MODEL_URL, 50_000_000),
        ("voices-v1.0.bin", config.KOKORO_VOICES_PATH, config.KOKORO_VOICES_URL, 1_000_000),
    ):
        if path.exists() and path.stat().st_size > min_size:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[OK] Already present: {path} ({size_mb:.1f} MB)")
        else:
            ok = download_file(url, path, label) and ok
    return ok


def verify_cuda() -> bool:
    """Check CUDA availability in PyTorch and CTranslate2."""
    _print_header("2. GPU & CUDA Verification (RTX 2050 4 GB VRAM)")
    cuda_ok = True

    try:
        import torch

        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"[OK] PyTorch CUDA detected: {dev_name} ({vram_gb:.2f} GB VRAM)")
        else:
            cuda_ok = False
            print("[WARN] PyTorch reports CUDA is NOT available.")
            print("       Install CUDA PyTorch for Windows:")
            print("       pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124")
    except ImportError:
        cuda_ok = False
        print("[ERROR] 'torch' is not installed. Run pip install instructions in README.md.")

    try:
        import ctranslate2

        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count > 0:
            print(f"[OK] CTranslate2 CUDA devices visible: {cuda_count}")
        else:
            cuda_ok = False
            print("[WARN] CTranslate2 sees 0 CUDA devices (faster-whisper cannot use GPU).")
    except ImportError:
        cuda_ok = False
        print("[ERROR] 'ctranslate2' / 'faster-whisper' is not installed.")
    except Exception as exc:
        cuda_ok = False
        print(f"[WARN] Could not query CTranslate2 CUDA devices: {exc}")

    return cuda_ok


def check_ollama(auto_pull: bool = False) -> bool:
    """Verify Ollama server is running and required model is pulled."""
    _print_header("3. Local Ollama LLM Verification")

    try:
        resp = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        print(f"[ERROR] Cannot reach Ollama at {config.OLLAMA_HOST}: {exc}")
        print("        Make sure the Ollama desktop app or 'ollama serve' is running.")
        return False

    models = [m.get("name", "") for m in data.get("models", [])]
    print(f"[OK] Ollama is running at {config.OLLAMA_HOST}")
    print(f"     Installed models: {models if models else '(none)'}")

    def _has_model(target: str) -> bool:
        return any(m == target or m.startswith(f"{target}:") for m in models)

    if _has_model(config.OLLAMA_MODEL):
        print(f"[OK] Primary model '{config.OLLAMA_MODEL}' is ready.")
        return True

    if _has_model(config.OLLAMA_FALLBACK_MODEL):
        print(
            f"[WARN] Primary model '{config.OLLAMA_MODEL}' not found, "
            f"but fallback '{config.OLLAMA_FALLBACK_MODEL}' is installed."
        )
        return True

    print(f"[WARN] Neither '{config.OLLAMA_MODEL}' nor '{config.OLLAMA_FALLBACK_MODEL}' is pulled.")
    if auto_pull:
        print(f"Pulling '{config.OLLAMA_MODEL}' via Ollama CLI...")
        try:
            subprocess.run(["ollama", "pull", config.OLLAMA_MODEL], check=True)
            print(f"[OK] Pulled '{config.OLLAMA_MODEL}'.")
            return True
        except FileNotFoundError:
            print("[ERROR] 'ollama' CLI not found on PATH.")
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] 'ollama pull {config.OLLAMA_MODEL}' failed: {exc}")
    else:
        print(f"       Run: ollama pull {config.OLLAMA_MODEL}")
        print("       (or re-run this script with --pull)")

    return False


def check_audio_devices() -> None:
    """List detected microphone and speaker devices for quick diagnostics."""
    _print_header("4. Audio Input / Output Devices")
    try:
        import sounddevice as sd

        default_in, default_out = sd.default.device
        devices = sd.query_devices()
        if not devices:
            print("[WARN] No audio devices found.")
            return

        if default_in is not None and default_in >= 0:
            print(f"[OK] Default Microphone: [{default_in}] {devices[default_in]['name']}")
        else:
            print("[WARN] No default input microphone detected.")

        if default_out is not None and default_out >= 0:
            print(f"[OK] Default Speaker   : [{default_out}] {devices[default_out]['name']}")
        else:
            print("[WARN] No default output speaker detected.")
    except Exception as exc:
        print(f"[WARN] Could not query audio devices: {exc}")


def preload_stt_and_vad() -> None:
    """Optionally pre-download Silero VAD and faster-whisper `small` weights."""
    _print_header("5. Pre-loading Silero VAD & Whisper 'small'")
    try:
        from silero_vad import load_silero_vad

        load_silero_vad()
        print("[OK] Silero VAD weights cached.")
    except Exception as exc:
        print(f"[WARN] Silero VAD pre-load failed (RMS fallback still works): {exc}")

    try:
        from faster_whisper import WhisperModel

        print(f"Downloading/verifying faster-whisper '{config.WHISPER_MODEL_SIZE}'...")
        WhisperModel(
            config.WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
        print(f"[OK] Whisper '{config.WHISPER_MODEL_SIZE}' cached.")
    except Exception as exc:
        print(f"[WARN] Whisper pre-load failed: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Setup and verify models for the offline multilingual voice assistant."
    )
    parser.add_argument(
        "--voice",
        default=config.PIPER_DEFAULT_VOICE,
        choices=list(config.PIPER_VOICES.keys()),
        help=f"Piper Indian voice to download (default: {config.PIPER_DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help=f"Automatically run 'ollama pull {config.OLLAMA_MODEL}' if missing.",
    )
    parser.add_argument(
        "--preload-stt",
        action="store_true",
        help="Pre-download Silero VAD and faster-whisper 'small' weights now.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    piper_ok = ensure_piper_voice(args.voice)
    kokoro_ok = ensure_kokoro_models()
    cuda_ok = verify_cuda()
    ollama_ok = check_ollama(auto_pull=args.pull)
    check_audio_devices()

    if args.preload_stt:
        preload_stt_and_vad()

    _print_header("Setup Summary")
    print(f"  Kokoro CPU TTS  : {'READY' if kokoro_ok else 'MISSING/FAILED'}")
    print(f"  Piper TTS Voice : {'READY' if piper_ok else 'MISSING/FAILED'}")
    print(f"  CUDA GPU        : {'READY' if cuda_ok else 'CHECK WARNINGS'}")
    print(f"  Ollama LLM      : {'READY' if ollama_ok else 'MISSING/OFFLINE'}")

    if (kokoro_ok or piper_ok) and cuda_ok and ollama_ok:
        print("\nAll checks passed! Start the assistant with:\n  python assistant.py")
        return 0

    print("\nResolve the warnings/errors above, then run:\n  python assistant.py")
    return 1


if __name__ == "__main__":
    sys.exit(main())
