import json
import time

from transcribe_mcp.jobs import JobStore


def test_create_and_lookup(tmp_path):
    store = JobStore(tmp_path, token_ttl_s=7200)
    job = store.create("lec.mp3", ["eigenvector"])
    assert job.status == "waiting_for_upload"
    assert store.get(job.id).filename == "lec.mp3"
    assert store.by_token(job.token).id == job.id
    assert store.by_token("nope") is None


def test_persisted_across_instances(tmp_path):
    a = JobStore(tmp_path, token_ttl_s=7200)
    job = a.create("lec.mp3", [])
    a.update(job, status="done", duration_s=12.5)
    b = JobStore(tmp_path, token_ttl_s=7200)
    assert b.get(job.id).status == "done"
    assert b.get(job.id).duration_s == 12.5


def test_recover_after_restart(tmp_path):
    a = JobStore(tmp_path, token_ttl_s=7200)
    j1 = a.create("a.mp3", [])
    j2 = a.create("b.mp3", [])
    j3 = a.create("c.mp3", [])
    a.update(j1, status="transcribing")
    a.update(j2, status="queued")
    a.update(j3, status="done")
    b = JobStore(tmp_path, token_ttl_s=7200)
    b.recover_after_restart()
    assert b.get(j1.id).status == "failed"
    assert b.get(j1.id).error == "server restarted, upload again"
    assert b.get(j2.id).status == "failed"
    assert b.get(j3.id).status == "done"


def test_prune_old_jobs(tmp_path):
    store = JobStore(tmp_path, token_ttl_s=7200)
    old = store.create("old.mp3", [])
    new = store.create("new.mp3", [])
    store.update(old, created_at=time.time() - 31 * 86400)
    (tmp_path / "transcripts").mkdir(exist_ok=True)
    (tmp_path / "transcripts" / f"{old.id}.txt").write_text("x")
    store.prune(30)
    assert store.get(old.id) is None
    assert not (tmp_path / "transcripts" / f"{old.id}.txt").exists()
    assert store.get(new.id) is not None


def test_recent_newest_first(tmp_path):
    store = JobStore(tmp_path, token_ttl_s=7200)
    a = store.create("a.mp3", [])
    store.update(a, created_at=time.time() - 100)
    b = store.create("b.mp3", [])
    assert [j.id for j in store.recent()] == [b.id, a.id]
