"""Everything Claude reads: server instructions, tool descriptions, reminders.

Also builds the Whisper prompt (hint terms from the slides).
"""

from __future__ import annotations

# Only slide terms go in Whisper's prompt. A filler-laden lead-in ("Um, so, uh...") made Whisper keep
# more fillers on test audio but also collapsed whole 30 s chunks to a word or two, so it is not used.
_MAX_PROMPT_CHARS = 400  # ~100 tokens; the prompt shares Whisper's 448-token window with the output


def build_prompt(hint_terms: list[str] | None) -> str:
    """Comma-separated hint terms for Whisper, or "" when there are none."""
    terms: list[str] = []
    seen: set[str] = set()
    length = 0
    for t in hint_terms or []:
        t = " ".join(str(t).split())
        if not t or t.lower() in seen:
            continue
        if length + len(t) + 2 > _MAX_PROMPT_CHARS:
            break
        terms.append(t)
        seen.add(t.lower())
        length += len(t) + 2
    return f"{', '.join(terms)}." if terms else ""


SANDBOX_UPLOADS = "/mnt/user-data/uploads"

SERVER_INSTRUCTIONS = """\
This connector transcribes audio (lecture recordings: mp3, m4a, wav, anything ffmpeg reads) with \
Whisper on the user's own PC, then you correct the result.

Workflow when the user attaches audio and asks to transcribe it:
1. If slides or notes are attached, pick up to ~40 key terms from them (names, technical terms, \
symbols spelled out) and pass them as hint_terms.
2. Call start_transcription with the attached file's name. It returns an upload command.
3. Run that exact command in your code execution sandbox (the file is in /mnt/user-data/uploads/).
4. Call get_transcript with the job_id until status is done, then fetch every part.
5. Correct the transcript (rules below) and reply.

Correction rules (the user wants the transcript raw):
- Fix ONLY words Whisper misheard or misspelled, using the slides and the surrounding context.
- Do NOT change grammar, filler words (um, uh), repeated words, false starts, sentence structure or \
punctuation. If unsure what a word should be, keep Whisper's word.
- Never drop, summarize, merge or reorder anything. Keep every [unclear ...] marker exactly.

Output, unless the user asks for something else:
- The whole corrected transcript in ONE plain code block (all parts joined in order). Nothing else \
inside the block: no headings, timestamps or notes.
- No .md or other file unless the user asks for one.
- If it is too long for one reply, stop at a paragraph boundary, close the code block, and tell the \
user to reply "continue"; continue in a new code block from exactly where you stopped.
- Several audio files: transcribe each separately, in order, one code block each.
If the user asks for a summary, headings or notes instead, do that, working from the corrected \
transcript.

If the connector can't be reached or a tool call fails to connect, the transcriber on the user's PC \
is probably off: tell the user to start it (in WSL: cd ~/Projects/transcribe-mcp && docker compose \
up -d). Do not try to transcribe the audio another way."""

START_DESC = """\
Start transcribing an audio file the user attached in this chat (lecture recordings: mp3, m4a, wav, \
etc.). Returns a job_id and a shell command that uploads the file from your code execution sandbox \
to the user's transcriber; run it, then call get_transcript. \
filename: the attached file's name as it appears in /mnt/user-data/uploads/ (or its full path). \
hint_terms: optional list of up to ~40 key terms from the attached slides/notes (names, technical \
vocabulary) to help Whisper spell them right."""

GET_DESC = """\
Get the status or result of a transcription job. Waits up to about 100 seconds for progress, so \
call it again with the same job_id while the status is queued or transcribing. When done, returns \
the raw Whisper transcript one part at a time (part=1, 2, ...); fetch ALL parts before replying. \
Then correct only misheard words (keep grammar, fillers, repeats and punctuation as they are; \
never drop anything) and reply with the whole transcript in one plain code block unless the user \
asked for something else."""

LIST_DESC = """\
List recent transcription jobs on the user's transcriber (newest first), with job_id, file name, \
date, audio length and status. Use it to fetch an earlier transcript again with get_transcript \
without re-uploading."""

RULES_REMINDER = """\
RULES FOR THIS TRANSCRIPT
- Fix only words Whisper misheard or misspelled (use the slides and context). Do not change \
grammar, filler words (um, uh), repeated words, false starts, sentence structure or punctuation. If \
unsure, keep Whisper's word.
- Never drop, summarize, merge or reorder anything. Keep every [unclear ...] marker exactly.
- Unless the user asked for something else: reply with the whole corrected transcript in ONE plain \
code block (all parts, in order), nothing inside it but the transcript. No .md or other file unless \
asked. If it doesn't fit in one reply, stop at a paragraph boundary and ask the user to reply \
"continue"."""
