"""Find where someone is talking, to check the transcript covers all of it.

Uses Silero VAD when it's installed (in the container); otherwise a simple
energy detector, which is good enough for tests.
"""

from __future__ import annotations

import numpy as np

Interval = tuple[float, float]


def _energy_regions(audio: np.ndarray, sr: int) -> list[Interval]:
    frame = int(0.03 * sr)
    n = len(audio) // frame
    if n == 0:
        return []
    frames = audio[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-10
    db = 20 * np.log10(rms)
    floor = np.percentile(db, 10)
    # Speech is well above the noise floor; cap the bar so loud recordings still count.
    active = db > max(min(floor + 12, -30), -50)
    regions: list[Interval] = []
    start = None
    hang = int(0.5 / 0.03)
    quiet = 0
    for i, a in enumerate(active):
        if a:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > hang:
                regions.append((start * 0.03, (i - quiet + 1) * 0.03))
                start, quiet = None, 0
    if start is not None:
        regions.append((start * 0.03, (n - quiet) * 0.03))
    return [(s, e) for s, e in regions if e - s >= 0.3]


def _silero_regions(audio: np.ndarray, sr: int) -> list[Interval] | None:
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        return None
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=sr,
                               threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=500)
    return [(t["start"] / sr, t["end"] / sr) for t in ts]


def speech_regions(audio: np.ndarray, sr: int = 16000, method: str = "auto") -> list[Interval]:
    if method in ("auto", "silero"):
        regions = _silero_regions(audio, sr)
        if regions is not None:
            return regions
    return _energy_regions(audio, sr)
