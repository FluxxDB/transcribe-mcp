"""Speech recognition engines.

The worker only needs the Engine protocol; the real Whisper engine is created by
make_engine and imports torch lazily, so the rest of the code runs without a GPU.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .config import Settings
from .models import Segment


Interval = tuple[float, float]


class Engine(Protocol):
    def transcribe(
        self, audio: np.ndarray, speech: list[Interval], prompt: str, progress: Callable[[float], None]
    ) -> list[Segment]:
        """Whole file. speech = voice-activity regions in seconds; prompt may be ""."""
        ...

    def transcribe_window(self, audio: np.ndarray, start: float, end: float, prompt: str) -> list[Segment]: ...


def make_engine(settings: Settings) -> Engine:
    if settings.engine == "whisper":
        from .whisper_engine import WhisperEngine

        return WhisperEngine(settings)
    raise ValueError(f"Unknown ENGINE {settings.engine!r}")
