"""Runs transcription jobs one at a time on a background thread."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path

from .audio import SAMPLE_RATE, AudioError, decode_audio
from .config import Settings
from .chunking import MARK_BELOW_WORDS_PER_S, speech_seconds, too_few_words
from .coverage import _merge, find_loops, find_uncovered, merge_fill, widen
from .engine import Engine
from .jobs import JobStore
from .models import Segment
from .prompts import build_prompt
from .textshape import to_paragraphs
from .vad import speech_regions

log = logging.getLogger(__name__)


class Worker:
    def __init__(self, store: JobStore, engine: Engine, settings: Settings):
        self.store = store
        self.engine = engine
        self.settings = settings
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="transcribe-worker", daemon=True)
        self._thread.start()

    def submit(self, job_id: str) -> None:
        self._queue.put(job_id)

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self.process(job_id)
            except Exception:  # never let the worker thread die
                log.exception("job %s crashed", job_id)

    def process(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or not job.audio_path:
            return
        audio_path = Path(job.audio_path)
        self.store.update(job, status="transcribing", progress=0.0, started_at=time.time())
        try:
            audio = decode_audio(audio_path)
            duration = len(audio) / SAMPLE_RATE
            self.store.update(job, duration_s=duration)
            prompt = build_prompt(job.hint_terms)

            def progress(frac: float) -> None:
                self.store.update(job, progress=round(min(max(frac, 0.0), 1.0) * 0.9, 3))

            speech = speech_regions(audio, SAMPLE_RATE)
            segments = self.engine.transcribe(audio, speech, prompt, progress)
            segments, retried = self._repair(audio, speech, segments, prompt)
            self.store.update(job, progress=0.97)
            self._write(job, segments, duration, retried)
            gaps = [[s.start, s.end] for s in segments if s.kind == "gap"]
            self.store.update(job, status="done", progress=1.0, gaps=gaps, retried_windows=retried,
                              finished_at=time.time())
        except AudioError as e:
            self.store.update(job, status="failed", error=str(e), finished_at=time.time())
        except Exception as e:
            log.exception("transcription failed for %s", job.id)
            self.store.update(job, status="failed", error=f"Transcription failed: {e}", finished_at=time.time())
        finally:
            audio_path.unlink(missing_ok=True)
            self.store.update(job, audio_path=None)

    def _repair(self, audio, speech, segments: list[Segment], prompt: str) -> tuple[list[Segment], int]:
        """Re-run stretches with uncovered speech or repetition loops; mark what stays empty."""
        windows = _merge([widen(w, segments) for w in find_uncovered(speech, segments) + find_loops(segments)])
        for start, end in windows:
            new = self.engine.transcribe_window(audio, start, end, prompt)
            said = " ".join(s.text for s in new if s.kind == "speech")
            # Still looping, or far too few words for the speech in it: keep the stretch marked.
            if find_loops(new) or too_few_words(said, speech_seconds(speech, start, end),
                                                min_rate=MARK_BELOW_WORDS_PER_S):
                new = []
            segments = merge_fill(segments, (start, end), new)
        return segments, len(windows)

    def _write(self, job, segments: list[Segment], duration: float, retried: int) -> None:
        tdir = self.store.transcripts_dir
        text = "\n\n".join(to_paragraphs(segments))
        (tdir / f"{job.id}.txt").write_text(text)
        (tdir / f"{job.id}.json").write_text(json.dumps({
            "job_id": job.id, "filename": job.filename, "duration_s": duration,
            "retried_windows": retried, "segments": [asdict(s) for s in segments],
        }))
