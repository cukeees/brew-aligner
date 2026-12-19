"""Load audio and (optionally) isolate the vocals with Demucs."""
from __future__ import annotations

import numpy as np

_demucs = None


FFMPEG_FIRST = (".m4a", ".mp4", ".aac", ".alac", ".opus", ".webm", ".wma")


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg            # pip package that ships its own ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def _load_with_ffmpeg(path: str, sr: int, mono: bool) -> np.ndarray:
    import subprocess
    exe = _ffmpeg_exe()
    if not exe:
        raise ValueError("This file type needs ffmpeg. Run setup.bat again to install it.")
    ch = 1 if mono else 2
    cmd = [exe, "-v", "error", "-nostdin", "-i", path, "-vn",
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # no console flash on Windows
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
    if p.returncode != 0 or not p.stdout:
        msg = p.stderr.decode(errors="ignore").strip().splitlines()
        raise ValueError("Couldn't read this audio file" + (f": {msg[-1]}" if msg else "."))
    y = np.frombuffer(p.stdout, dtype=np.float32)
    if not mono:
        y = y.reshape(-1, 2).T
    return y.copy()


def load_audio(path: str, sr: int, mono: bool) -> np.ndarray:
    """Load any common audio file (MP3, WAV, M4A, FLAC...) resampled to `sr`."""
    if path.lower().endswith(FFMPEG_FIRST):
        return _load_with_ffmpeg(path, sr, mono)
    try:
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=mono)
        return y.astype(np.float32)
    except ValueError:
        raise
    except Exception:
        return _load_with_ffmpeg(path, sr, mono)       # fallback for anything librosa can't open


def isolate_vocals(path: str, device: str, log=print) -> tuple[np.ndarray, int]:
    """Return (mono vocals, sample rate) using Demucs htdemucs."""
    global _demucs
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if _demucs is None:
        log("Loading vocal separation model (first run downloads ~80 MB)...")
        _demucs = get_model("htdemucs")
        _demucs.eval()
    model = _demucs
    sr = model.samplerate
    y = load_audio(path, sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    wav = torch.from_numpy(y[:2].copy())
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    log("Isolating vocals...")
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, shifts=1,
                              split=True, overlap=0.25, progress=False)[0]
    sources = sources * std + mean
    vocals = sources[model.sources.index("vocals")].mean(0).cpu().numpy()
    return vocals.astype(np.float32), sr


def to_16k(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return y
    import librosa
    return librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)
