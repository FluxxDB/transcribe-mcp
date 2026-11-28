"""Whisper on the GPU (AMD via ROCm, or Apple Silicon via MPS): transformers in fp16, decoding
silence-cut chunks in batches.

Measured on the RX 7900 GRE with an hour of two-person podcast audio (see README): large-v3-turbo
in this mode ran about 70x real time in 2.3 GB of VRAM, with no repetition loops and no long
stretches dropped. A single pass still drops an occasional short phrase, and a different model
drops different ones, so every chunk is decoded three or four ways (main model, second model, main model
with a generic prompt, and main model without slide terms when there are some). The most complete version is kept, and any phrase only another version
heard is merged into it. A chunk that still loops or has far fewer words than its speech should
produce is decoded again, and one that still looks thin gets a visible [unclear] marker.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .audio import SAMPLE_RATE
from .chunking import MARK_BELOW_WORDS_PER_S, choose, looks_looped, merge_insertions, offsets_to_segments, pick, plan_chunks, speech_seconds, too_few_words
from .config import Settings
from .coverage import _norm_words
from .models import Segment
from .vad import speech_regions

log = logging.getLogger(__name__)

MAX_CHUNK_S = 28.0
RETRY_TEMPERATURES = (0.2, 0.4, 0.6, 0.8, 1.0)
# Used as an extra decode when there are no slide terms: on test audio a prompted decode kept
# interjections and crosstalk ("Did you go get money out of the ATM?") that plain decodes dropped.
GENERIC_PROMPT = "Okay. So, um, yeah, I mean, you know, right? Let's get started."


@dataclass
class _Decoded:
    text: str
    offsets: list[dict]

    @property
    def words(self) -> int:
        return len(_norm_words(self.text))


def _exit(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(3)


class WhisperEngine:
    def __init__(self, settings: Settings):
        import torch

        self.torch = torch
        t0 = time.time()
        if torch.cuda.is_available():  # the PC (ROCm reports itself as CUDA)
            self.device = "cuda"
            free, _total = torch.cuda.mem_get_info()
            free_gb = free / 1024**3
            if free_gb < settings.min_free_vram_gb:
                _exit(f"Not enough free GPU memory ({free_gb:.1f} GB free). Stop vLLM "
                      "(`cd ~/Projects/vllm-serve && docker compose down`) and start again.")
            log.info("GPU: %s, %.1f GB free", torch.cuda.get_device_name(0), free_gb)
        elif torch.backends.mps.is_available():  # Apple Silicon Mac; memory is shared with the system
            self.device = "mps"
            log.info("GPU: Apple Silicon (MPS)")
        else:
            _exit("No GPU found. Check that the container has /dev/dxg and the ROCDXG mounts (see compose.yaml).")
        ids = [settings.model_id] + ([settings.second_model_id] if settings.second_model_id else [])
        self.models = [self._load(m) for m in ids]
        self.language = settings.language
        self.batch = max(1, settings.batch_size)
        for i in range(len(self.models)):  # warm-up: first kernels compile here
            self._decode(i, [np.zeros(SAMPLE_RATE, np.float32)], "")
        log.info("models ready in %.1f s: %s", time.time() - t0, ", ".join(ids))

    def _load(self, model_id: str):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch = self.torch
        model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, attn_implementation="sdpa"
        ).to(self.device).eval()
        return model, WhisperProcessor.from_pretrained(model_id)

    # ---- decoding --------------------------------------------------------

    def _decode(self, which: int, pieces: list[np.ndarray], prompt: str,
                temperature: float | None = None) -> list[_Decoded]:
        torch = self.torch
        model, proc = self.models[which]
        feats = proc.feature_extractor(pieces, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        kw: dict = dict(language=self.language, task="transcribe", return_timestamps=True)
        if prompt:
            kw["prompt_ids"] = torch.tensor(proc.get_prompt_ids(prompt)).to(self.device)
        if temperature:
            kw.update(do_sample=True, temperature=temperature)
        with torch.inference_mode():
            out = model.generate(feats.input_features.to(self.device, torch.float16), **kw)
        seqs = (out.sequences if hasattr(out, "sequences") else out).cpu()
        if self.device == "mps":  # the MPS driver keeps each batch's peak memory unless told to free it
            torch.mps.empty_cache()
        res = []
        for seq in seqs:
            d = proc.tokenizer.decode(seq, skip_special_tokens=True, output_offsets=True)
            text, offs = (d["text"], d.get("offsets") or []) if isinstance(d, dict) else (d, [])
            if prompt:
                text, offs = _strip_echo(text, offs, prompt)
            res.append(_Decoded(text, list(offs)))
        return res

    def _retry(self, piece: np.ndarray, current: _Decoded, speech_s: float) -> _Decoded:
        cands = [current]
        for t in RETRY_TEMPERATURES:
            r = self._decode(0, [piece], "", t)[0]
            cands.append(r)
            if not looks_looped(r.text) and not too_few_words(r.text, speech_s):
                break
        return choose(cands, text_of=lambda c: c.text)

    def _run_chunks(self, audio: np.ndarray, offset: float, chunks: list[tuple[float, float]],
                    speech: list[tuple[float, float]], prompt: str,
                    progress: Callable[[float], None] | None) -> list[Segment]:
        pieces = [audio[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] for s, e in chunks]
        n = len(pieces)
        results: list[_Decoded] = []
        alternatives: list[list[_Decoded]] = []
        # Each chunk is decoded several ways; the first is preferred (main model, with slide terms).
        # Slide terms help spelling but can make Whisper drop speech, so with hints the main model
        # also decodes without them.
        variants = [(0, prompt)] + [(i, prompt) for i in range(1, len(self.models))]
        if prompt:
            variants.append((0, ""))
        variants.append((0, GENERIC_PROMPT))
        wins = [0] * len(variants)
        for b in range(0, n, self.batch):
            batch = pieces[b:b + self.batch]
            decoded = [self._decode(m, batch, p) for m, p in variants]
            for cands in zip(*decoded):
                chosen = pick(list(cands), text_of=lambda d: d.text)
                wins[[id(c) for c in cands].index(id(chosen))] += 1
                results.append(chosen)
                alternatives.append([c for c in cands if c is not chosen and not looks_looped(c.text)])
            if progress:
                progress(0.9 * len(results) / n)
        segments: list[Segment] = []
        redone = marked = added = 0
        for i, ((s, e), r) in enumerate(zip(chunks, results)):
            sp = speech_seconds(speech, s, e)
            if looks_looped(r.text) or too_few_words(r.text, sp):
                r = self._retry(pieces[i], r, sp)
                redone += 1
            segs = offsets_to_segments(r.offsets, r.text, offset + s, offset + e)
            for alt in alternatives[i]:  # phrases only another decode heard (interjections, crosstalk)
                segs, k = merge_insertions(segs, alt.text)
                added += k
            if too_few_words(" ".join(x.text for x in segs), sp, min_rate=MARK_BELOW_WORDS_PER_S):
                segs.append(Segment(offset + s, offset + e, "", "gap"))
                marked += 1
            segments.extend(segs)
        if progress:
            progress(1.0)
        log.info("%d chunks, %d decoded again, %d marked unclear, %d phrases merged in from other decodes; "
                 "chunks won per decode %s: %s", n, redone, marked, added, [(m, bool(p)) for m, p in variants], wins)
        return segments

    # ---- Engine protocol -------------------------------------------------

    def transcribe(self, audio: np.ndarray, speech: list[tuple[float, float]], prompt: str,
                   progress: Callable[[float], None]) -> list[Segment]:
        duration = len(audio) / SAMPLE_RATE
        chunks = plan_chunks(speech, duration, MAX_CHUNK_S)
        return self._run_chunks(audio, 0.0, chunks, speech, prompt, progress)

    def transcribe_window(self, audio: np.ndarray, start: float, end: float, prompt: str) -> list[Segment]:
        """A second try at one stretch, on its own (no slide prompt, which is the riskier mode)."""
        sub = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
        if len(sub) == 0:
            return []
        speech = speech_regions(sub, SAMPLE_RATE)
        chunks = plan_chunks(speech, len(sub) / SAMPLE_RATE, MAX_CHUNK_S)
        return self._run_chunks(sub, start, chunks, speech, "", None)


def _strip_echo(text: str, offsets: list[dict], prompt: str) -> tuple[str, list[dict]]:
    """Drop the prompt if Whisper repeats it at the start of its output."""
    p = prompt.strip()
    if text.strip().startswith(p):
        text = text.strip()[len(p):]
        if offsets and offsets[0]["text"].strip().startswith(p):
            first = dict(offsets[0], text=offsets[0]["text"].strip()[len(p):])
            offsets = [first] + offsets[1:]
    return text, offsets
