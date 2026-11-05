"""Turn Whisper segments into readable paragraphs and size-limited parts.

Nothing here may drop or duplicate words: every segment's words appear exactly
once, in order, and gap segments become [unclear ...] markers.
"""

from __future__ import annotations

import re

from .models import Segment


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def gap_marker(start: float, end: float) -> str:
    return f"[unclear {fmt_ts(start)}–{fmt_ts(end)}]"


def to_paragraphs(segments: list[Segment], pause_s: float = 2.0, max_words: int = 150) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []
    words = 0
    prev_end: float | None = None

    def flush() -> None:
        nonlocal current, words
        if current:
            paragraphs.append(" ".join(current))
        current, words = [], 0

    for seg in segments:
        piece = gap_marker(seg.start, seg.end) if seg.kind == "gap" else " ".join(seg.text.split())
        if not piece:
            prev_end = seg.end
            continue
        n = len(piece.split())
        if prev_end is not None and seg.start - prev_end >= pause_s:
            flush()
        elif words and words + n > max_words:
            flush()
        current.append(piece)
        words += n
        prev_end = seg.end
    flush()
    return paragraphs


_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split one paragraph into chunks <= max_chars, preferring sentence ends."""
    chunks: list[str] = []
    words = paragraph.split()
    current: list[str] = []
    length = 0
    last_sentence_idx = -1  # index in current after which a sentence ends
    for w in words:
        add = len(w) + (1 if current else 0)
        if current and length + add > max_chars:
            cut = last_sentence_idx + 1 if last_sentence_idx >= 0 else len(current)
            chunks.append(" ".join(current[:cut]))
            current = current[cut:]
            length = len(" ".join(current))
            last_sentence_idx = -1
            for i, cw in enumerate(current):
                if _SENTENCE_END.search(cw):
                    last_sentence_idx = i
            add = len(w) + (1 if current else 0)
        current.append(w)
        length += add
        if _SENTENCE_END.search(w):
            last_sentence_idx = len(current) - 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def split_parts(paragraphs: list[str], max_chars: int) -> list[str]:
    pieces: list[str] = []
    for p in paragraphs:
        pieces.extend(_split_long(p, max_chars) if len(p) > max_chars else [p])
    parts: list[str] = []
    current: list[str] = []
    length = 0
    for p in pieces:
        add = len(p) + (2 if current else 0)
        if current and length + add > max_chars:
            parts.append("\n\n".join(current))
            current, length = [], 0
            add = len(p)
        current.append(p)
        length += add
    if current:
        parts.append("\n\n".join(current))
    return parts or [""]
