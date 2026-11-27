import math
import os
import struct
import wave

import pytest

try:
    import imageio_ffmpeg

    os.environ.setdefault("FFMPEG_BIN", imageio_ffmpeg.get_ffmpeg_exe())
except ImportError:  # in the container ffmpeg is on PATH
    pass

from transcribe_mcp import vad
from transcribe_mcp.config import load_settings
from transcribe_mcp.models import Segment


@pytest.fixture(autouse=True)
def energy_vad(monkeypatch):
    """Test audio is synthetic tones: use the energy detector even where Silero is installed."""
    monkeypatch.setattr(vad, "_silero_regions", lambda audio, sr: None)


def write_tone_wav(path, seconds=30.0, sr=16000, silent=()):
    """A 220 Hz tone (reads as 'speech' to the energy detector), silent in the given (s, e) ranges."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(int(seconds * sr)):
            t = i / sr
            quiet = any(s <= t < e for s, e in silent)
            v = 0 if quiet else int(8000 * math.sin(2 * math.pi * 220 * t))
            frames += struct.pack("<h", v)
        w.writeframes(bytes(frames))
    return path


class FakeEngine:
    """Returns scripted segments; records calls."""

    def __init__(self, segments=None, windows=None, fail=None):
        self.segments = segments if segments is not None else [Segment(0, 30, "hello world.")]
        self.windows = windows or {}
        self.fail = fail
        self.window_calls = []
        self.prompts = []

    def transcribe(self, audio, speech, prompt, progress):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError(self.fail)
        progress(0.5)
        return [Segment(s.start, s.end, s.text, s.kind) for s in self.segments]

    def transcribe_window(self, audio, start, end, prompt):
        self.window_calls.append((start, end))
        for (s, e), segs in self.windows.items():
            if abs(s - start) < 3 and abs(e - end) < 3:
                return segs
        return []


@pytest.fixture
def settings(tmp_path):
    return load_settings({"DATA_DIR": str(tmp_path / "data"), "CONNECTOR_SECRET": "testsecret",
                          "PUBLIC_BASE_URL": "https://example.test", "ENGINE": "fake",
                          "LONG_POLL_S": "5", "PART_CHARS": "200"})
