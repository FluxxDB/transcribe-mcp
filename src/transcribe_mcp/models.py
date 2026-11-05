"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class Segment:
    """A stretch of transcript. kind="gap" marks speech nobody could transcribe."""

    start: float
    end: float
    text: str
    kind: Literal["speech", "gap"] = "speech"
