"""Find places where the transcript may have lost content.

Two failure modes of Whisper are checked:
- speech the voice detector heard but no transcript segment covers (skipped audio);
- repetition loops (the same words over and over), which usually replace real speech.
"""

from __future__ import annotations

import re
import zlib

from .models import Segment

Interval = tuple[float, float]


def _merge(intervals: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def find_uncovered(
    speech: list[Interval], segments: list[Segment], min_gap_s: float = 8.0, slack_s: float = 1.0
) -> list[Interval]:
    covered = _merge(
        [(seg.start - slack_s, seg.end + slack_s) for seg in segments if seg.kind == "speech" and seg.text.strip()]
    )
    gaps: list[Interval] = []
    for s, e in _merge(speech):
        cursor = s
        for cs, ce in covered:
            if ce <= cursor or cs >= e:
                continue
            if cs > cursor:
                gaps.append((cursor, cs))
            cursor = max(cursor, ce)
            if cursor >= e:
                break
        if cursor < e:
            gaps.append((cursor, e))
    # Join pieces separated by tiny covered blips, then keep only long runs.
    joined: list[Interval] = []
    for g in gaps:
        if joined and g[0] - joined[-1][1] <= slack_s:
            joined[-1] = (joined[-1][0], g[1])
        else:
            joined.append(g)
    return [g for g in joined if g[1] - g[0] >= min_gap_s]


_WORD = re.compile(r"[a-z0-9']+")


def _norm_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _has_repeated_ngram(words: list[str], min_repeats: int) -> bool:
    for n in range(1, 9):
        if len(words) < n * min_repeats:
            break
        for i in range(0, len(words) - n * min_repeats + 1):
            gram = words[i : i + n]
            reps = 1
            j = i + n
            while words[j : j + n] == gram:
                reps += 1
                j += n
            # single words repeating a few times ("no no no") are normal speech
            needed = max(min_repeats, 6) if n == 1 else min_repeats
            if reps >= needed:
                return True
    return False


def _compression_ratio(text: str) -> float:
    data = text.encode()
    return len(data) / len(zlib.compress(data)) if data else 0.0


def find_loops(segments: list[Segment], min_repeats: int = 4) -> list[Interval]:
    windows: list[Interval] = []
    for seg in segments:
        if seg.kind != "speech":
            continue
        words = _norm_words(seg.text)
        if _has_repeated_ngram(words, min_repeats) or (len(seg.text) >= 60 and _compression_ratio(seg.text) > 2.4):
            windows.append((seg.start, seg.end))
    # identical consecutive segments (Whisper repeating a whole line)
    run_start = 0
    for i in range(1, len(segments) + 1):
        same = (
            i < len(segments)
            and segments[i].kind == "speech"
            and _norm_words(segments[i].text)
            and _norm_words(segments[i].text) == _norm_words(segments[run_start].text)
        )
        if not same:
            if i - run_start >= 3:
                windows.append((segments[run_start].start, segments[i - 1].end))
            run_start = i
    return _merge(windows)


def merge_fill(segments: list[Segment], window: Interval, new_segments: list[Segment]) -> list[Segment]:
    ws, we = window
    kept = [s for s in segments if s.end <= ws or s.start >= we]
    fill = [s for s in new_segments if s.text.strip() or s.kind == "gap"]
    if not fill:
        fill = [Segment(ws, we, "", "gap")]
    return sorted(kept + fill, key=lambda s: (s.start, s.end))


def widen(window: Interval, segments: list[Segment]) -> Interval:
    """Grow a window to whole segments, so re-running it never removes words outside it."""
    ws, we = window
    for s in segments:
        if s.end > ws and s.start < we:
            ws, we = min(ws, s.start), max(we, s.end)
    return ws, we
