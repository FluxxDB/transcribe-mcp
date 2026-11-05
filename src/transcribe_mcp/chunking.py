"""Cut audio into Whisper-sized chunks at silences, and judge each chunk's result.

Whisper reads 30 s at a time. Its own long-form modes either loop and invent text
(sequential) or drop and invent text at the joins (chunked pipeline). Cutting only
inside pauses and decoding each piece on its own avoided both in tests on real audio.
Every second of audio lands in exactly one chunk: nothing is skipped.
"""

from __future__ import annotations

from typing import Callable, Iterable, TypeVar

from .coverage import _compression_ratio, _has_repeated_ngram, _norm_words
from .models import Segment

Interval = tuple[float, float]
T = TypeVar("T")


def _silences(speech: list[Interval], duration: float) -> list[tuple[float, float]]:
    """(midpoint, length) of every pause, including before the first and after the last speech."""
    out = []
    prev_end = 0.0
    for s, e in sorted(speech):
        if s > prev_end:
            out.append(((prev_end + s) / 2, s - prev_end))
        prev_end = max(prev_end, e)
    if duration > prev_end:
        out.append(((prev_end + duration) / 2, duration - prev_end))
    return out


def plan_chunks(speech: list[Interval], duration: float, max_len: float = 28.0) -> list[Interval]:
    """Contiguous chunks covering [0, duration], each at most max_len, cut mid-pause where possible."""
    if duration <= 0:
        return []
    sil = _silences(speech, duration)
    chunks: list[Interval] = []
    start = 0.0
    while duration - start > max_len:
        cand = [(m, n) for m, n in sil if start + 1 < m <= start + max_len]
        good = [c for c in cand if c[1] >= 0.3 and c[0] > start + 10]
        if good:
            cut = good[-1][0]  # latest real pause: fewest, longest chunks
        elif cand:
            cut = max(cand, key=lambda c: c[1])[0]
        else:
            cut = start + max_len  # no pause at all: hard cut
        chunks.append((start, cut))
        start = cut
    chunks.append((start, duration))
    return chunks


def speech_seconds(speech: list[Interval], start: float, end: float) -> float:
    return sum(max(0.0, min(e, end) - max(s, start)) for s, e in speech)


def looks_looped(text: str) -> bool:
    """Whisper's repetition failure: the same words over and over."""
    return _has_repeated_ngram(_norm_words(text), 4) or (len(text) >= 60 and _compression_ratio(text) > 2.4)


def too_few_words(text: str, speech_s: float, min_rate: float = 1.0, min_speech_s: float = 4.0) -> bool:
    """Far fewer words than the speech in the chunk should produce (people say 2-3 words a second)."""
    return speech_s >= min_speech_s and len(_norm_words(text)) < min_rate * speech_s


def choose(candidates: Iterable[T], text_of: Callable[[T], str] = lambda c: c) -> T:  # type: ignore[assignment,return-value]
    """Pick the decode that isn't looping and keeps the most words."""
    cands = list(candidates)
    clean = [c for c in cands if not looks_looped(text_of(c))]
    pool = clean or cands
    return max(pool, key=lambda c: len(_norm_words(text_of(c))))


def pick(candidates: Iterable[T], text_of: Callable[[T], str] = lambda c: c, margin: int = 3) -> T:  # type: ignore[assignment,return-value]
    """Choose between decodes of the same chunk. The first is preferred (main model, slide hints);
    another clean decode wins only if it has at least `margin` more words, i.e. the first dropped a
    phrase rather than an "um" or a repeated word."""
    cands = list(candidates)
    first = cands[0]
    best = choose(cands, text_of)
    if looks_looped(text_of(first)):
        return best
    gain = len(_norm_words(text_of(best))) - len(_norm_words(text_of(first)))
    return best if gain >= margin else first


def offsets_to_segments(offsets: list[dict], text: str, c0: float, c1: float) -> list[Segment]:
    """Turn Whisper's chunk-relative timestamps into absolute segments inside [c0, c1]."""
    if not offsets:
        return [Segment(c0, c1, text.strip())] if text.strip() else []
    segs = []
    for o in offsets:
        t = o["text"].strip()
        if not t:
            continue
        a, b = o["timestamp"]
        start = min(max(c0 + (a or 0.0), c0), c1)
        end = c1 if b is None else min(max(c0 + b, c0), c1)
        segs.append(Segment(start, max(start, end), t))
    return segs
