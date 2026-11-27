"""Decode any audio file to 16 kHz mono float32 with ffmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


class AudioError(Exception):
    pass


def ffmpeg_bin() -> str:
    """FFMPEG_BIN if set, else ffmpeg on the PATH, else the copy bundled with imageio-ffmpeg (Mac)."""
    if os.environ.get("FFMPEG_BIN"):
        return os.environ["FFMPEG_BIN"]
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
    except ImportError:
        return "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [ffmpeg_bin(), "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise AudioError("Could not decode the audio file: " + (" ".join(tail) or "unknown ffmpeg error"))
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise AudioError("Could not decode the audio file: it contains no audio.")
    return audio.copy()
