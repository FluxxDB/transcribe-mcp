"""The connector: MCP tools for Claude plus a plain HTTP upload endpoint."""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from typing import AsyncIterator

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse

from .config import Settings
from .jobs import Job, JobStore
from .prompts import (
    GET_DESC,
    LIST_DESC,
    RULES_REMINDER,
    SANDBOX_UPLOADS,
    SERVER_INSTRUCTIONS,
    START_DESC,
)
from .textshape import fmt_ts, gap_marker, split_parts
from .worker import Worker

STATUS_LABELS = {
    "waiting_for_upload": "waiting for upload",
    "queued": "queued",
    "transcribing": "transcribing",
    "done": "done",
    "failed": "failed",
}


def _q(s: str) -> str:
    """Single-quote for a POSIX shell."""
    return "'" + s.replace("'", "'\"'\"'") + "'"


class Service:
    def __init__(self, settings: Settings, store: JobStore, worker: Worker, state: dict):
        self.settings = settings
        self.store = store
        self.worker = worker
        self.state = state

    # ---- MCP tools -------------------------------------------------------

    def start_transcription(self, filename: str, hint_terms: list[str] | None = None) -> str:
        name = filename.strip()
        path = name if name.startswith("/") else f"{SANDBOX_UPLOADS}/{name}"
        job = self.store.create(name.rsplit("/", 1)[-1], hint_terms)
        url = f"{self.settings.public_base_url}/upload/{job.token}"
        tmp = f"/tmp/upload_{job.id}"
        single = f"curl -sS --fail-with-body -T {_q(path)} {_q(url)}"
        chunked = (
            f"mkdir -p {tmp} && split -b 16m {_q(path)} {tmp}/c_ && i=0 && "
            f"for f in {tmp}/c_*; do curl -sS --fail-with-body -T \"$f\" {_q(url + '?chunk=')}$i || exit 1; "
            f"i=$((i+1)); done && curl -sS --fail-with-body -X POST {_q(url + '/complete?chunks=')}$i"
        )
        return (
            f'Created job_id "{job.id}" for "{job.filename}".\n\n'
            "Step 1: upload the file by running this exact command in your code execution sandbox:\n"
            f"{single}\n"
            "It prints a line starting with \"uploaded\" when it worked.\n"
            "If it fails (an error, a timeout, or HTTP 413), upload in pieces instead:\n"
            f"{chunked}\n\n"
            f'Step 2: call get_transcript with job_id "{job.id}". Each call waits up to about '
            f"{int(self.settings.long_poll_s)} seconds; keep calling until the status is done, then fetch "
            "every part.\n"
            f"The upload link works for {self.settings.upload_token_ttl_s // 3600} hours."
        )

    async def get_transcript(self, job_id: str, part: int = 1) -> str:
        job = self.store.get(job_id)
        if job is None:
            return f'No job with id "{job_id}". Use list_transcripts to see recent jobs.'
        deadline = time.monotonic() + self.settings.long_poll_s
        while job.status in ("queued", "transcribing") and time.monotonic() < deadline:
            await asyncio.sleep(0.5)
        return self._render(job, part)

    def list_transcripts(self) -> str:
        jobs = self.store.recent()
        if not jobs:
            return "No transcription jobs yet."
        lines = ["Recent jobs, newest first:"]
        for j in jobs:
            when = dt.datetime.fromtimestamp(j.created_at).strftime("%Y-%m-%d %H:%M")
            length = fmt_ts(j.duration_s) if j.duration_s else "length unknown"
            lines.append(f'- job_id "{j.id}": {j.filename}, {when}, {length}, {STATUS_LABELS[j.status]}')
        return "\n".join(lines)

    # ---- rendering -------------------------------------------------------

    def _render(self, job: Job, part: int) -> str:
        audio = f"audio {fmt_ts(job.duration_s)}" if job.duration_s else "audio length not known yet"
        if job.status == "waiting_for_upload":
            expired = time.time() > job.token_expires_at
            if expired:
                return ("Status: the upload link expired before a file arrived. Call start_transcription "
                        "again to get a new one.")
            return ("Status: waiting for the upload. Run the upload command from start_transcription in your "
                    f'code sandbox first, then call get_transcript with job_id "{job.id}" again.')
        if job.status == "queued":
            return (f"Status: queued; another file is being transcribed first. Call get_transcript with "
                    f'job_id "{job.id}" again.')
        if job.status == "transcribing":
            return (f"Status: transcribing, {int(job.progress * 100)}% done ({audio}). Call get_transcript "
                    f'with job_id "{job.id}" again.')
        if job.status == "failed":
            return (f"Status: failed. Reason: {job.error}\nTell the user what happened. Do not try to "
                    "transcribe the audio another way.")
        text = self.store.transcript_text(job)
        if text is None:
            return "Status: done, but the transcript file is missing on the server. Start a new transcription."
        parts = split_parts(text.split("\n\n"), self.settings.part_chars)
        n = len(parts)
        if not 1 <= part <= n:
            return f"There are {n} parts for this job; use part 1 to {n}."
        if job.gaps:
            markers = ", ".join(gap_marker(s, e) for s, e in job.gaps)
            gaps = (f"{len(job.gaps)} stretch(es) of speech could not be transcribed and are marked in the "
                    f"text: {markers}. Keep these markers.")
        else:
            gaps = "No untranscribable stretches."
        header = (f'Job "{job.id}": {job.filename}, {audio}. Raw Whisper transcript, part {part} of {n}.\n'
                  f"{gaps}\n")
        footer = (RULES_REMINDER if part == n else
                  f"Fetch part {part + 1} next (get_transcript with part={part + 1}). Reply to the user only "
                  f"after you have all {n} parts.")
        return f"{header}-----\n{parts[part - 1]}\n-----\n{footer}"

    # ---- uploads ---------------------------------------------------------

    def _check_token(self, token: str) -> tuple[Job | None, int, str]:
        job = self.store.by_token(token)
        if job is None:
            return None, 404, "Unknown upload link."
        if job.status != "waiting_for_upload":
            return None, 410, "This upload link was already used."
        if time.time() > job.token_expires_at:
            return None, 410, "This upload link expired. Call start_transcription again."
        return job, 200, ""

    def _queue(self, job: Job, path) -> None:
        self.store.update(job, status="queued", audio_path=str(path), progress=0.0)
        self.worker.submit(job.id)

    async def receive_upload(self, token: str, body: AsyncIterator[bytes], chunk: int | None = None) -> tuple[int, str]:
        job, code, msg = self._check_token(token)
        if job is None:
            return code, msg
        uploads = self.store.uploads_dir
        final = uploads / (f"{job.id}.chunk{chunk}" if chunk is not None else f"{job.id}.audio")
        tmp = final.with_name(final.name + ".part")
        size = 0
        if chunk is not None:
            size = sum(p.stat().st_size for p in uploads.glob(f"{job.id}.chunk*") if p != final and p.suffix != ".part")
        limit = self.settings.max_upload_bytes
        try:
            with open(tmp, "wb") as f:
                async for data in body:
                    size += len(data)
                    if size > limit:
                        raise _TooLarge()
                    f.write(data)
        except _TooLarge:
            tmp.unlink(missing_ok=True)
            return 413, f"File is larger than the {limit // 1024**2} MB limit."
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(final)
        if chunk is not None:
            return 200, f"uploaded chunk {chunk} ({final.stat().st_size} bytes)"
        self._queue(job, final)
        return 200, f'uploaded {size} bytes; now call get_transcript with job_id "{job.id}"'

    def complete_upload(self, token: str, chunks: int) -> tuple[int, str]:
        job, code, msg = self._check_token(token)
        if job is None:
            return code, msg
        uploads = self.store.uploads_dir
        names = [uploads / f"{job.id}.chunk{i}" for i in range(chunks)]
        missing = [str(i) for i, p in enumerate(names) if not p.exists()]
        if chunks < 1 or missing:
            return 400, f"Missing chunk(s): {', '.join(missing) or 'none sent'}. Upload them, then complete again."
        final = uploads / f"{job.id}.audio"
        with open(final, "wb") as out:
            for p in names:
                with open(p, "rb") as f:
                    while data := f.read(1 << 20):
                        out.write(data)
        size = final.stat().st_size
        for p in names:
            p.unlink(missing_ok=True)
        self._queue(job, final)
        return 200, f'uploaded {size} bytes in {chunks} chunks; now call get_transcript with job_id "{job.id}"'


class _TooLarge(Exception):
    pass


def create_app(svc: Service) -> Starlette:
    s = svc.settings
    mcp = FastMCP(
        name="transcribe",
        instructions=SERVER_INSTRUCTIONS,
        host="0.0.0.0",
        port=s.port,
        streamable_http_path=f"/{s.connector_secret}/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.tool(description=START_DESC)
    def start_transcription(filename: str, hint_terms: list[str] | None = None) -> str:
        return svc.start_transcription(filename, hint_terms)

    @mcp.tool(description=GET_DESC)
    async def get_transcript(job_id: str, part: int = 1) -> str:
        return await svc.get_transcript(job_id, part)

    @mcp.tool(description=LIST_DESC)
    def list_transcripts() -> str:
        return svc.list_transcripts()

    @mcp.custom_route("/upload/{token}", methods=["PUT", "POST"])
    async def upload(request: Request):
        chunk = request.query_params.get("chunk")
        try:
            code, msg = await svc.receive_upload(
                request.path_params["token"], request.stream(), int(chunk) if chunk is not None else None
            )
        except ClientDisconnect:
            return PlainTextResponse("upload interrupted\n", status_code=400)
        except ValueError:
            return PlainTextResponse("chunk must be a number\n", status_code=400)
        return PlainTextResponse(msg + "\n", status_code=code)

    @mcp.custom_route("/upload/{token}/complete", methods=["POST"])
    async def complete(request: Request):
        try:
            chunks = int(request.query_params.get("chunks", "0"))
        except ValueError:
            return PlainTextResponse("chunks must be a number\n", status_code=400)
        code, msg = svc.complete_upload(request.path_params["token"], chunks)
        return PlainTextResponse(msg + "\n", status_code=code)

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request):
        return JSONResponse({"ok": True, "model_loaded": bool(svc.state.get("model_loaded"))})

    return mcp.streamable_http_app()
