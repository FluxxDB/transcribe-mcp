# transcribe-mcp — design

Date: 2026-11-05
Status: approved in chat (owner asked to build and test end to end, then review)

## Why

The owner records university lectures (audio only, MP3 or M4A, usually about an hour; the
professor talks over slides). They want claude.ai chats to "listen to" these recordings without
paying for API credits. The plan is to run speech recognition on their own PC's GPU and let
Claude, which they already use, fix the recognition errors with the slides as context.

They chose not to host a local LLM: Claude already does the text pass, and a local LLM costs too
much compute for no extra benefit. Whisper is a speech model, not a chat model, and is light by
comparison.

## How it's used

1. On the PC, the owner runs `docker compose up -d` (in WSL). The server starts, loads Whisper on
   the GPU, and prints its connector URL. When they're done: `docker compose down`.
2. From any computer, in claude.ai, they attach the lecture (and usually the slides) and type
   "Transcribe this".
3. Claude (using the connector):
   1. picks key terms from the slides (names, technical terms, formulas) to use as hints;
   2. calls `start_transcription`, which returns a one-time upload URL;
   3. uploads the file from its code sandbox (`/mnt/user-data/uploads/...`) with `curl`;
   4. calls `get_transcript` until it's done (the call waits up to ~100 s each time);
   5. fixes misheard words only;
   6. replies with the whole transcript in **one plain code block**.

The owner's account has code execution on and sandbox network access set to "all domains". This
was checked: a 61 MB MP3 attached in a chat appears at `/mnt/user-data/uploads/<name>.mp3`.

## Goals

- "Transcribe this" with attached audio produces the full lecture transcript in one code block
  that copies cleanly.
- Runs on the owner's PC hardware: no paid APIs, no paid hosting.
- One command to start, one to stop. The connector URL never changes, so it's pasted into
  claude.ai once.
- An hour of audio transcribes in a few minutes on the GPU.

## The hard rule: never lose content

Every spoken sentence must reach the final transcript. This is the most important requirement and
applies at both stages:

- **Transcription.** Settings must not skip quiet, messy or overlapping stretches. After
  transcribing, the server checks coverage: it finds stretches with speech (voice activity
  detection) that have no transcript text, re-transcribes those stretches on their own, and if they
  still come back empty, puts a marker in the text such as `[unclear 12:31–12:40]`. Content can't
  disappear silently. Repetition loops (the same phrase over and over, a known Whisper failure)
  are detected and those windows re-run.
- **Correction.** Claude corrects in order, part by part. It doesn't summarize, merge, reorder,
  skip, or "clean up" anything. Tangents, jokes, announcements and student questions stay. Markers
  stay.

## What Claude is allowed to change (owner's decision)

Keep the transcript raw so nothing changes the meaning.

- **Fix:** words Whisper misheard or misspelled, using the slides and context (for example
  "eigen vector" → "eigenvector", "lamb duh" → "lambda", a misspelled name from the slides).
- **Don't touch:** grammar, filler words ("um", "uh"), repeated words, false starts, sentence
  structure, Whisper's punctuation.
- **When unsure** what a word should be, leave Whisper's version. Don't guess.

Example:

```
Whisper: So the the eigen vector of A is, um, there's two of them, right? If lambda is real.
Claude:  So the the eigenvector of A is, um, there's two of them, right? If lambda is real.
```

Whisper tends to drop fillers and repeats on its own, and Claude never adds back what Whisper
didn't write. (A filler-heavy prompt was tested to keep more of them, but it made Whisper collapse
whole 30 s stretches to a word or two, so it isn't used as the main decode.)

## Output (owner's decision)

- Default ("Transcribe this"): the whole corrected transcript in a single code block, plain text.
  No headings, timestamps, speaker labels, or commentary inside the block.
- No `.md` or other file unless the owner asks for one.
- If the owner asks for something else (summary, headings, notes), Claude follows the request,
  working from the corrected transcript.
- Several audio files in one request: each is transcribed separately, in the order given, one code
  block each.

- **When the transcript is too long for one reply** (builder's call, owner to review): an hour
  (~50–60k characters) normally fits in one reply. If it doesn't, Claude stops at a paragraph
  boundary, closes the code block, and says "Reply *continue* for the rest". The next reply
  continues in a new code block from exactly where it stopped. Nothing is skipped to make it fit.

## Language (builder's call, owner to review)

The lectures are assumed to be English. Whisper's language is fixed to English
(`WHISPER_LANGUAGE=en`, changeable in `.env`), because auto-detection on a quiet opening can garble
a whole file.

## Upload robustness (builder's call)

Nobody has yet tried sending a 60 MB+ upload from the claude.ai sandbox to the Funnel URL. Only
the owner can test that, in claude.ai. So the server accepts both a single `PUT` of the whole file
and a chunked fallback: `PUT /upload/<token>?chunk=<i>` for each piece (Claude uses
`split -b 16m`), then `POST /upload/<token>/complete?chunks=<n>`. The tool result tells Claude to
use the chunked way if the single `PUT` fails.

## Build and test access

The builder reaches the PC over SSH (`soybean@soybean-wsl` on Tailscale) and builds and tests
there. The real test lecture is `~/Downloads/APO4084624539.mp3` on the Mac (61 MB). End-to-end
tests run the whole flow over the public URL with an MCP client and `curl`, standing in for
claude.ai. The owner runs the final real claude.ai chat test.

## Where it runs (owner's decision)

- **Server:** the owner's Windows 11 PC, inside WSL2 (Ubuntu 22.04), with Docker Engine in WSL. GPU:
  AMD Radeon RX 7900 GRE (16 GB, gfx1100). The container reaches the GPU the same way the owner's
  existing vLLM setup does (`~/Projects/configs/windows/vllm/compose.yaml`): `/dev/dxg`, Windows'
  `libdxcore.so`, the host's ROCDXG library and `dids.conf`, `HSA_ENABLE_DXG_DETECTION=1`.
- **Tunnel:** Tailscale Funnel on the Tailscale daemon that already runs in WSL (userspace
  networking). Public HTTPS on port 443 of `https://soybean-wsl.taila3fd19.ts.net` proxies to
  `http://127.0.0.1:8765`. The owner set this up once (`tailscale funnel --bg`); it persists, so
  `docker compose up` doesn't touch Tailscale. When the container is down, the URL returns an error
  and Claude tells the owner to start the transcriber.
- **Not 24/7.** The owner starts it when needed. A free always-on cloud host is a possible later
  step (the same compose file should work on any Docker host), but not part of this build.
- **Can't share the GPU with vLLM.** The owner's vLLM setup uses about 14 GB of the 16 GB. If
  there isn't enough free VRAM at start, the server exits with a clear message saying to stop vLLM.
  It doesn't fall back to CPU quietly.

## Connector interface (builder's design, owner to review)

Transport: MCP Streamable HTTP, Python MCP SDK 1.x (`FastMCP`). Stateless, JSON responses. No
OAuth. The URL path carries a long random secret:

```
https://soybean-wsl.taila3fd19.ts.net/<secret>/mcp
```

The secret is generated on first start, stored in the data volume, and printed (with the full
URL) in the logs on every start. It can be set explicitly with `CONNECTOR_SECRET`.

claude.ai limits (from Anthropic's connector docs): tool calls time out after 240 s, and results
are capped at about 150,000 characters. The tools are designed well inside both.

Tools:

- `start_transcription(filename, hint_terms?)`: creates a job and returns `job_id`, a
  single-use `upload_url` (valid for 2 hours), and the exact `curl` command to run in the sandbox
  (`curl -sS --fail -T /mnt/user-data/uploads/<filename> <upload_url>`). `hint_terms` is a short
  list of terms from the slides, which go into Whisper's prompt.
- Upload endpoint (plain HTTP, not MCP): `PUT /upload/<token>` streams the body to disk (limit
  2 GB), then queues the job. Any format ffmpeg can decode works.
- `get_transcript(job_id, part?)`: waits up to about 100 s for the job to progress. It returns the
  status (`waiting_for_upload`, `queued`, `transcribing` with % done, `done`, `failed` with the
  reason). When done, it returns one part of the transcript (about 25,000 characters per part,
  split at paragraph boundaries) plus "part N of M", the audio length, any gap markers, and a short
  reminder of the correction rules and output format.
- `list_transcripts()`: recent jobs (id, filename, date, length, status), so a transcript can be
  fetched again from a new chat without re-uploading.

Instructions to Claude live in three places so they're hard to miss: the MCP server
`instructions`, the tool descriptions, and the reminder appended to finished `get_transcript`
results. They cover the workflow, the correction rules, the output format, and what to do when the
server is unreachable: tell the owner to run `docker compose up -d` on the PC, and don't transcribe
some other way.

## Data on the PC

- Uploaded audio: deleted as soon as its transcription finishes or fails.
- Raw transcripts (text, segments with timestamps, and coverage report): kept in the data volume
  for 30 days, then pruned. (Builder's call.)
- If the server restarts during a job, that job is marked failed with "server restarted, upload
  again"; finished transcripts survive restarts.

## Transcript text shape (builder's call)

The raw text is Whisper's output joined into paragraphs, with a new paragraph at long pauses or
after about 150 words, so the code block is readable. There are no timestamps in the text except
gap markers.

## Non-goals

- Speaker labels (diarization), translation, video.
- A local LLM.
- Running on the Mac (Docker on macOS can't reach the Mac GPU), CPU fallback as a feature, or 24/7
  hosting.
- OAuth or multiple users.
- Changing the owner's Tailscale beyond the one-time Funnel setup, or their vLLM setup.

## Anti-goals (would make it a failure even if it technically works)

- Any silently dropped content: missing sentences, a truncated ending, a skipped minute.
- Claude "improving" the professor's wording, fixing grammar, or summarizing when asked to
  transcribe.
- Needing to re-paste the connector URL or reconfigure claude.ai after each restart.
- A public endpoint anyone can use without the secret.

## Engine (builder's call, from measurements on the PC)

A GPU test compared Whisper modes on a 64-minute recording. Transformers' long-form modes lost
content: sequential decoding looped and invented text, and the chunked pipeline dropped and
invented text at its 30 s joins. Cutting the audio only inside pauses (Silero VAD, pieces of at
most 28 s) and decoding the pieces independently in batches had no loops or long drops.

The build runs PyTorch for ROCm 7.13 (AMD's pip wheels) on `python:3.12-slim`, with
transformers in fp16. Each piece is decoded three or four ways (large-v3-turbo with the slide
terms; large-v3; turbo with a generic prompt; turbo without slide terms when there are some), the most complete version is kept, and 3+-word phrases only another version
heard are merged in. Pieces that loop or are far too short for their speech are decoded again at
higher temperature, then marked `[unclear …]` if still thin. About 3–4 minutes per hour of audio.

## Left to the builder

- Whisper engine, model and settings: see "Engine" above.
- The exact voice activity detection method, gap thresholds, and loop detection.
- Image choice, provided it reaches the GPU through the `/dev/dxg` bridge.
- Code layout, test strategy, and the README for setup (Funnel command, starting, stopping,
  adding the connector in claude.ai).
