import asyncio
import time

import pytest
from conftest import FakeEngine, write_tone_wav
from starlette.requests import ClientDisconnect
from starlette.testclient import TestClient

from transcribe_mcp.jobs import JobStore
from transcribe_mcp.models import Segment
from transcribe_mcp.prompts import RULES_REMINDER
from transcribe_mcp.server import Service, create_app
from transcribe_mcp.worker import Worker


def make(settings, engine=None):
    store = JobStore(settings.data_dir, token_ttl_s=settings.upload_token_ttl_s)
    engine = engine or FakeEngine([Segment(i * 3, i * 3 + 3, f"Sentence {i} about eigen vectors.") for i in range(10)])
    worker = Worker(store, engine, settings)
    worker.start()
    svc = Service(settings, store, worker, state={"model_loaded": True})
    return svc, store


def _url_token(text):
    import re
    url = re.search(r"https://example\.test/upload/[A-Za-z0-9_-]+", text).group(0)
    return url, url.rsplit("/", 1)[1]


def _job_id(text):
    import re
    return re.search(r'job_id "([0-9a-f]{8})"', text).group(1)


def test_start_returns_job_and_command(settings):
    svc, store = make(settings)
    out = svc.start_transcription("lec 1.mp3", ["eigenvector"])
    job_id = _job_id(out)
    url, token = _url_token(out)
    assert "curl -sS --fail-with-body -T '/mnt/user-data/uploads/lec 1.mp3' '" + url + "'" in out
    assert "?chunk=" in out and "/complete?chunks=" in out
    assert store.get(job_id).hint_terms == ["eigenvector"]


def test_upload_put_queues_and_transcribes(settings, tmp_path):
    svc, store = make(settings)
    out = svc.start_transcription("a.wav")
    url, token = _url_token(out)
    wav = write_tone_wav(tmp_path / "a.wav", seconds=30)
    with TestClient(create_app(svc)) as client:
        r = client.put(f"/upload/{token}", content=wav.read_bytes())
        assert r.status_code == 200, r.text
        r2 = client.put(f"/upload/{token}", content=b"again")
        assert r2.status_code == 410
    job = store.get(_job_id(out))
    deadline = time.time() + 10
    while store.get(job.id).status != "done" and time.time() < deadline:
        time.sleep(0.05)
    assert store.get(job.id).status == "done"


def test_expired_token_410(settings, tmp_path):
    svc, store = make(settings)
    out = svc.start_transcription("a.wav")
    _, token = _url_token(out)
    store.update(store.get(_job_id(out)), token_expires_at=time.time() - 1)
    with TestClient(create_app(svc)) as client:
        assert client.put(f"/upload/{token}", content=b"x").status_code == 410
        assert client.put("/upload/unknowntoken", content=b"x").status_code == 404


def test_upload_too_large_413_and_cleaned(settings):
    from dataclasses import replace
    small = replace(settings, max_upload_bytes=1000)
    svc, store = make(small)
    out = svc.start_transcription("a.wav")
    _, token = _url_token(out)
    with TestClient(create_app(svc)) as client:
        assert client.put(f"/upload/{token}", content=b"x" * 5000).status_code == 413
    assert list(store.uploads_dir.iterdir()) == []
    assert store.get(_job_id(out)).status == "waiting_for_upload"


async def test_disconnect_mid_upload_keeps_job_waiting(settings):
    svc, store = make(settings)
    out = svc.start_transcription("a.wav")
    _, token = _url_token(out)

    async def body():
        yield b"x" * 100
        raise ClientDisconnect()

    with pytest.raises(ClientDisconnect):
        await svc.receive_upload(token, body())
    assert list(store.uploads_dir.iterdir()) == []
    assert store.get(_job_id(out)).status == "waiting_for_upload"


def test_chunked_upload(settings, tmp_path):
    svc, store = make(settings)
    out = svc.start_transcription("a.wav")
    _, token = _url_token(out)
    data = write_tone_wav(tmp_path / "a.wav", seconds=30).read_bytes()
    pieces = [data[i:i + 300_000] for i in range(0, len(data), 300_000)]
    with TestClient(create_app(svc)) as client:
        for i, p in enumerate(pieces):
            assert client.put(f"/upload/{token}?chunk={i}", content=p).status_code == 200
        bad = client.post(f"/upload/{token}/complete?chunks={len(pieces) + 1}")
        assert bad.status_code == 400 and "missing" in bad.text.lower()
        assert client.post(f"/upload/{token}/complete?chunks={len(pieces)}").status_code == 200
    job_id = _job_id(out)
    deadline = time.time() + 10
    while store.get(job_id).status != "done" and time.time() < deadline:
        time.sleep(0.05)
    assert store.get(job_id).status == "done"
    assert abs(store.get(job_id).duration_s - 30) < 0.5


async def test_get_transcript_long_polls_and_pages(settings, tmp_path):
    svc, store = make(settings)
    out = svc.start_transcription("a.wav")
    job_id = _job_id(out)
    _, token = _url_token(out)
    wav = write_tone_wav(tmp_path / "a.wav", seconds=30).read_bytes()

    async def body():
        yield wav

    assert "waiting for the upload" in (await svc.get_transcript(job_id)).lower()
    await svc.receive_upload(token, body())
    t0 = time.time()
    first = await svc.get_transcript(job_id)
    assert time.time() - t0 < 5
    assert "part 1 of" in first.lower()
    n = int(first.lower().split("part 1 of ")[1].split()[0].strip(".,"))
    assert n > 1  # PART_CHARS=200 in the test settings
    assert RULES_REMINDER not in first
    texts = [first] + [await svc.get_transcript(job_id, part=i) for i in range(2, n + 1)]
    assert RULES_REMINDER in texts[-1]
    joined = " ".join(t.split("-----\n", 1)[1].split("\n-----")[0] for t in texts)
    for i in range(10):
        assert f"Sentence {i} about eigen vectors." in joined
    bad = await svc.get_transcript(job_id, part=n + 1)
    assert f"1 to {n}" in bad


async def test_unknown_job(settings):
    svc, _ = make(settings)
    assert "No job with id" in await svc.get_transcript("deadbeef")


async def test_failed_job_reports_reason(settings, tmp_path):
    svc, store = make(settings, FakeEngine(fail="HIP out of memory"))
    out = svc.start_transcription("a.wav")
    _, token = _url_token(out)
    wav = write_tone_wav(tmp_path / "a.wav", seconds=5).read_bytes()

    async def body():
        yield wav

    await svc.receive_upload(token, body())
    res = await svc.get_transcript(_job_id(out))
    assert "failed" in res.lower() and "HIP out of memory" in res


def test_list_transcripts(settings):
    svc, _ = make(settings)
    svc.start_transcription("one.mp3")
    out = svc.list_transcripts()
    assert "one.mp3" in out and "waiting for upload" in out


def test_routes_secret_and_health(settings):
    svc, _ = make(settings)
    with TestClient(create_app(svc)) as client:
        assert client.get("/healthz").json() == {"ok": True, "model_loaded": True}
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "1"}}}
        headers = {"Accept": "application/json, text/event-stream", "Host": "soybean-wsl.taila3fd19.ts.net"}
        ok = client.post("/testsecret/mcp", json=init, headers=headers)
        assert ok.status_code == 200, ok.text
        assert "transcribe" in ok.text
        assert client.post("/wrongsecret/mcp", json=init, headers=headers).status_code == 404
        tools = client.post("/testsecret/mcp", headers=headers,
                            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tools.json()["result"]["tools"]}
        assert names == {"start_transcription", "get_transcript", "list_transcripts"}
