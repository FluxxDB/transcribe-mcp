# transcribe-mcp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Docker Compose service on the owner's PC that claude.ai uses as a custom connector to transcribe lecture audio on the local AMD GPU, returning a raw transcript that Claude corrects lightly.

**Architecture:** One Python process: a FastMCP (MCP SDK 1.x) Streamable HTTP app with the MCP endpoint at `/<secret>/mcp`, plus plain routes `PUT /upload/<token>` and `GET /healthz`. A single background worker thread runs jobs one at a time: decode with ffmpeg → Whisper on GPU → coverage check (VAD gaps, repetition loops) → re-run problem windows → paragraphs + gap markers → saved transcript. Jobs persist as JSON in a data volume.

**Tech Stack:** Python 3.12 (container base may dictate 3.13), `mcp>=1.29,<2`, uvicorn, Starlette (via mcp), numpy, ffmpeg; PyTorch ROCm + Whisper engine chosen from the GPU spike; pytest + pytest-asyncio + httpx for tests; uv for local dev.

**Spec:** `docs/superpowers/specs/2026-11-05-transcribe-mcp-design.md`

## Global Constraints

- Never silently lose content: uncovered speech becomes `[unclear M:SS–M:SS]` (hours as `H:MM:SS`), never just missing.
- Claude may fix misheard/misspelled words only; no grammar, filler, repeat, punctuation or structure changes; unsure → leave Whisper's word.
- Default output: one plain code block, no `.md` file unless asked.
- Connector URL `https://soybean-wsl.taila3fd19.ts.net/<secret>/mcp`; secret auto-generated, persisted at `<DATA_DIR>/secret`, overridable with `CONNECTOR_SECRET`.
- Container listens on 8765; compose publishes `127.0.0.1:8765:8765` only.
- claude.ai limits: tool call ≤ 240 s (long-poll waits ≤ 100 s), result ≤ ~150,000 chars (parts ≤ 25,000 chars).
- Upload: token valid 2 h, max 2 GB, any ffmpeg-decodable format; single `PUT /upload/<token>` or chunked `PUT /upload/<token>?chunk=<i>` + `POST /upload/<token>/complete?chunks=<n>`; audio deleted after the job ends.
- Whisper language fixed via `WHISPER_LANGUAGE` (default `en`).
- Too long for one reply → Claude stops at a paragraph boundary and asks the owner to reply "continue" (in RULES_REMINDER).
- Transcripts kept 30 days. Jobs running at restart become `failed` with "server restarted, upload again".
- Not enough free VRAM at start → exit non-zero with a message telling the owner to stop vLLM. No silent CPU fallback.
- Git commits carry no AI attribution.

## Review Focus

- Upload interrupted halfway (curl dies) → job stays `waiting_for_upload`, partial file removed, token still usable until it expires. Test in Task 5.
- File that isn't audio / ffmpeg can't decode → job `failed` with ffmpeg's reason, audio deleted. Test in Task 4.
- Very long recording (3 h) → transcript splits into several parts, each ≤ 25,000 chars, no paragraph lost or duplicated across parts. Test in Task 2.
- Whisper returns nothing for a stretch with speech, or loops → marker or re-run, never a silent hole. Test in Task 3.
- `get_transcript` called with an unknown/expired job id or a part number out of range → clear error text, not a crash. Test in Task 5.

---

### Task 1: Project skeleton and settings

**Files:**
- Create: `pyproject.toml`, `src/transcribe_mcp/__init__.py`, `src/transcribe_mcp/config.py`, `tests/test_config.py`, `.gitignore`

**Interfaces:**
- Produces: `Settings` dataclass with fields `data_dir: Path`, `public_base_url: str` (default `https://soybean-wsl.taila3fd19.ts.net`), `port: int` (8765), `connector_secret: str`, `model_id: str`, `min_free_vram_gb: float` (4.0), `retention_days: int` (30), `max_upload_bytes: int` (2 GiB), `part_chars: int` (25000), `upload_token_ttl_s: int` (7200), `long_poll_s: float` (100.0), `engine: str` ("whisper"; "fake" for tests). `load_settings(env: Mapping[str,str] | None = None) -> Settings`. `connector_url(s) -> str`.

- [ ] Step 1: tests — `test_secret_generated_and_persisted` (two loads with same data dir give same 40+ char urlsafe secret, file mode 0600), `test_secret_env_overrides`, `test_connector_url` (`== f"{base}/{secret}/mcp"`, trailing slash on base stripped).
- [ ] Step 2: run, expect fail. Step 3: implement. Step 4: pass. Step 5: commit.

### Task 2: Transcript shaping (pure functions)

**Files:** Create `src/transcribe_mcp/textshape.py`, `tests/test_textshape.py`

**Interfaces:**
- Produces: `Segment(start: float, end: float, text: str, kind: Literal["speech","gap"]="speech")` (dataclass, in `transcribe_mcp/models.py`); `fmt_ts(seconds: float) -> str` (`75→"1:15"`, `3725→"1:02:05"`); `gap_marker(start, end) -> str` (`"[unclear 12:31–12:40]"`, en dash); `to_paragraphs(segments, pause_s=2.0, max_words=150) -> list[str]` (gap segments become their own marker inside the flow, never dropped); `split_parts(paragraphs, max_chars) -> list[str]` (joins with `"\n\n"`, splits only at paragraph boundaries; a single paragraph longer than max_chars is split at sentence/word boundary).

- [ ] Tests: `fmt_ts` cases above; paragraph break on pause ≥ 2.0 s and after 150 words; gap marker present in output; `split_parts` on 3-hour synthetic input (2,000 segments) → every part ≤ max_chars and `"".join` of words across parts equals the input words exactly (no loss/dup); oversized single paragraph split without losing words.
- [ ] Implement, pass, commit.

### Task 3: Coverage check (pure functions)

**Files:** Create `src/transcribe_mcp/coverage.py`, `tests/test_coverage.py`

**Interfaces:**
- Produces: `find_uncovered(speech: list[tuple[float,float]], segments: list[Segment], min_gap_s=8.0, slack_s=1.0) -> list[tuple[float,float]]` — speech time not overlapped by any speech segment (after padding segments by slack), merged, keeping only runs ≥ min_gap_s. `find_loops(segments, min_repeats=4) -> list[tuple[float,float]]` — time windows where the same normalized n-gram (n=3..8 words) repeats ≥ min_repeats consecutively, or a segment's gzip compression ratio > 2.4. `merge_fill(segments, window, new_segments) -> list[Segment]` — replace segments inside window with new ones; if new_segments has no text, insert `Segment(window[0], window[1], "", "gap")`.

- [ ] Tests: speech 0–100 s with segments covering 0–40 and 60–100 → `[(40,60)]` (approx, with slack); a 5 s hole is ignored; loop of "and then we" ×10 detected; merge with empty result inserts a gap segment and keeps segments outside the window untouched and ordered.
- [ ] Implement, pass, commit.

### Task 4: Engine interface, audio decode, worker

**Files:** Create `src/transcribe_mcp/audio.py`, `src/transcribe_mcp/engine.py`, `src/transcribe_mcp/vad.py`, `src/transcribe_mcp/jobs.py`, `src/transcribe_mcp/worker.py`, tests `tests/test_jobs.py`, `tests/test_worker.py`

**Interfaces:**
- `decode_audio(path: Path, sr=16000) -> np.ndarray` (float32 mono via ffmpeg subprocess; raises `AudioError(message)` with ffmpeg stderr tail).
- `class Engine(Protocol)`: `transcribe(audio: np.ndarray, prompt: str, progress: Callable[[float],None]) -> list[Segment]`; `transcribe_window(audio, start: float, end: float, prompt: str) -> list[Segment]` (times absolute). `FakeEngine(script)` for tests. `make_engine(settings) -> Engine` (real one from spike results; imports torch lazily).
- `speech_regions(audio: np.ndarray, sr=16000) -> list[tuple[float,float]]` (method chosen after spike; energy-based fallback).
- `JobStore(data_dir)`: `create(filename, hint_terms) -> Job`, `get(job_id) -> Job | None`, `by_token(token) -> Job | None`, `update(job, **fields)`, `recent(limit=20)`, `recover_after_restart()`, `prune(retention_days)`. `Job` fields: `id, filename, hint_terms, status ("waiting_for_upload"|"queued"|"transcribing"|"done"|"failed"), progress: float, error: str|None, created_at, token, token_expires_at, duration_s, audio_path, gaps: list[[s,e]], parts: int`. Transcript files `<data>/transcripts/<id>.json` (segments, coverage report) and `<id>.txt` (paragraph text).
- `Worker(store, engine, settings)`: `start()`, `submit(job_id)`, thread processes FIFO.
- `build_prompt(hint_terms) -> str` lives in `prompts.py` (Task 5) — worker imports it.

- [ ] Tests (with FakeEngine and a tiny generated WAV via ffmpeg `sine`/`anullsrc`): job goes queued→transcribing→done, `.txt` written, audio deleted; decode of a text file → `failed` with reason, audio deleted; uncovered speech → engine `transcribe_window` called for that window, and if it returns nothing the `.txt` contains a marker; restart recovery marks `transcribing`/`queued` jobs failed with "server restarted, upload again"; prune deletes jobs older than 30 days.
- [ ] Implement, pass, commit.

### Task 5: MCP server, upload route, prompts

**Files:** Create `src/transcribe_mcp/prompts.py`, `src/transcribe_mcp/server.py`, `src/transcribe_mcp/__main__.py`, `tests/test_server.py`

**Interfaces:**
- `prompts.py`: `SERVER_INSTRUCTIONS`, `START_DESC`, `GET_DESC`, `LIST_DESC`, `RULES_REMINDER` (exact copy below), `build_prompt(hint_terms) -> str` (filler-friendly lead-in + up to ~40 terms, truncated to ≤ 200 Whisper tokens ≈ 800 chars).
- `create_app(settings, store, worker) -> Starlette` (FastMCP with `stateless_http=True`, `json_response=True`, `streamable_http_path=f"/{secret}/mcp"`, DNS-rebinding protection off; custom routes `PUT /upload/{token}`, `GET /healthz`).
- Tools: `start_transcription(filename: str, hint_terms: list[str] | None = None) -> str`, `get_transcript(job_id: str, part: int = 1) -> str`, `list_transcripts() -> str`.

RULES_REMINDER (fixed copy):
```
RULES FOR THIS TRANSCRIPT
- Fix only words Whisper misheard or misspelled (use the slides and context). Do not change grammar, filler words (um, uh), repeated words, false starts, sentence structure or punctuation. If unsure, keep Whisper's word.
- Never drop, summarize, merge or reorder anything. Keep every [unclear ...] marker exactly.
- Unless the user asked for something else: reply with the whole corrected transcript in ONE plain code block (all parts, in order), nothing inside it but the transcript. No .md or other file unless asked.
```

- [ ] Tests (httpx ASGI client + MCP client over the ASGI app, FakeEngine): `start_transcription` returns job id, upload URL under `public_base_url`, and a `curl -sS --fail -T` command; PUT to token streams file and queues job; second PUT with same token → 410; expired token → 410; body over max → 413 and partial file removed; client disconnect mid-upload → job still `waiting_for_upload`, no partial file; `get_transcript` long-polls (returns early when done), returns part 1 of N with `RULES_REMINDER` on the final part; unknown job → "No job with id ..." text; part out of range → message naming valid range; wrong secret path → 404; `/healthz` → 200 JSON `{"ok": true, "model_loaded": ...}`.
- [ ] Implement, pass, commit.

### Task 6: Real engine, Docker image, compose

**Files:** Create `Dockerfile`, `compose.yaml`, `.env.example`, `.dockerignore`; finish `engine.py` real engine and `vad.py` per spike.

- [ ] Engine per spike recommendation (fp16 on ROCm, sequential long-form unless spike shows otherwise), prompt applied to all windows, word-level/segment timestamps.
- [ ] Startup: check `torch.cuda.is_available()` and free VRAM ≥ `min_free_vram_gb` else exit 3 with "Not enough free GPU memory (X GB free). Stop vLLM (`cd ~/Projects/vllm-serve && docker compose down`) and start again."; load model; print banner with connector URL.
- [ ] compose: service `transcriber`, GPU mounts/env copied from the owner's vLLM compose, `HF_HOME` shared cache mount, `./data:/data`, `127.0.0.1:8765:8765`, healthcheck on `/healthz` with `model_loaded`, `restart: "no"`.
- [ ] Verify on PC: `docker compose up -d --wait` healthy; logs show URL.
- [ ] Commit.

### Task 7: End-to-end test and README

**Files:** Create `scripts/e2e.py`, `README.md`

- [ ] `scripts/e2e.py URL AUDIO [--hint term ...]`: MCP client (streamable HTTP) → `start_transcription` → `curl` upload → poll `get_transcript` → fetch all parts → print stats (time, words, parts, gaps) and save text.
- [ ] Run against the public Funnel URL from the Mac with the real lecture; check end timestamp ≈ audio duration, gaps reported, every part ≤ 25,000 chars.
- [ ] README: what it is, one-time setup (Funnel command, first start, adding the connector in claude.ai, claude.ai code execution + network access), daily start/stop, troubleshooting (VRAM/vLLM, server unreachable, re-fetching old transcripts).
- [ ] Commit and push.
