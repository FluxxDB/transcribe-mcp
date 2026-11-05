"""Run the whole claude.ai flow against a running transcriber, without claude.ai.

    python scripts/e2e.py CONNECTOR_URL AUDIO_FILE [--hint TERM ...] [--chunked] [--out FILE]

Does what Claude does: start_transcription -> upload with curl -> get_transcript until
done -> fetch every part. Prints timing and checks, saves the joined raw transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import subprocess
import sys
import time
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


def text_of(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")


async def run(url: str, audio: Path, hints: list[str], chunked: bool, out: Path) -> int:
    t0 = time.time()
    async with streamablehttp_client(url, timeout=30, sse_read_timeout=300) as (r, w, _):
        async with ClientSession(r, w) as session:
            init = await session.initialize()
            print(f"connected: {init.serverInfo.name}; instructions: {len(init.instructions or '')} chars")
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            print("tools:", tools)

            start = text_of(await session.call_tool(
                "start_transcription", {"filename": audio.name, "hint_terms": hints}))
            job_id = re.search(r'job_id "([0-9a-f]{8})"', start).group(1)
            upload_url = re.search(r"'(https?://[^']+/upload/[A-Za-z0-9_-]+)'", start).group(1)
            print("job:", job_id)

            t_up = time.time()
            if chunked:
                cmd = re.search(r"^(mkdir -p .*)$", start, re.M).group(1)
                cmd = cmd.replace(f"'/mnt/user-data/uploads/{audio.name}'", f"'{audio}'")
                proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
            else:
                proc = subprocess.run(["curl", "-sS", "--fail", "-T", str(audio), upload_url],
                                      capture_output=True, text=True)
            print(f"upload ({'chunked' if chunked else 'single PUT'}): {proc.stdout.strip()[-200:]} "
                  f"{proc.stderr.strip()[-200:]} [{time.time() - t_up:.1f}s]")
            if proc.returncode != 0:
                return 1

            t_tr = time.time()
            calls = 0
            while True:
                calls += 1
                res = text_of(await session.call_tool("get_transcript", {"job_id": job_id}))
                first_line = res.splitlines()[0]
                print(f"  [{time.time() - t_tr:6.1f}s] {first_line[:120]}")
                if "part 1 of" in res or "failed" in first_line.lower():
                    break
            if "failed" in res.splitlines()[0].lower():
                print(res)
                return 1
            n = int(re.search(r"part 1 of (\d+)", res).group(1))
            parts = [res] + [text_of(await session.call_tool("get_transcript", {"job_id": job_id, "part": i}))
                             for i in range(2, n + 1)]
            bodies = [p.split("-----\n", 1)[1].rsplit("\n-----", 1)[0] for p in parts]
            joined = "\n\n".join(bodies)
            out.write_text(joined)
            longest = max(len(p) for p in parts)
            print(f"\ntranscribe time: {time.time() - t_tr:.1f}s over {calls} get_transcript calls")
            print(f"parts: {n}; largest tool result: {longest} chars (claude.ai cap ~150000)")
            print(f"words: {len(joined.split())}; unclear markers: {joined.count('[unclear')}")
            print("header:", parts[0].splitlines()[0])
            print("gaps line:", parts[0].splitlines()[1])
            print("final part ends with rules:", "RULES FOR THIS TRANSCRIPT" in parts[-1])
            print(f"total: {time.time() - t0:.1f}s; saved to {out}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("audio", type=Path)
    ap.add_argument("--hint", action="append", default=[])
    ap.add_argument("--chunked", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("e2e-transcript.txt"))
    a = ap.parse_args()
    sys.exit(asyncio.run(run(a.url, a.audio, a.hint, a.chunked, a.out)))


if __name__ == "__main__":
    main()
