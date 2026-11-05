from conftest import FakeEngine, write_tone_wav

from transcribe_mcp.jobs import JobStore
from transcribe_mcp.models import Segment
from transcribe_mcp.worker import Worker


def _job_with_audio(settings, store, wav_name="a.wav", **wav_kw):
    job = store.create("lecture.mp3", ["eigenvector", "lambda"])
    path = settings.data_dir / "uploads" / f"{job.id}.audio"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tone_wav(path, **wav_kw)
    store.update(job, status="queued", audio_path=str(path))
    return job, path


def test_job_done_text_written_audio_deleted(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    engine = FakeEngine([Segment(0, 30, "So the eigen vector, um, is here.")])
    job, path = _job_with_audio(settings, store)
    Worker(store, engine, settings).process(job.id)
    job = store.get(job.id)
    assert job.status == "done", job.error
    assert job.progress == 1.0
    assert abs(job.duration_s - 30) < 0.5
    txt = (settings.data_dir / "transcripts" / f"{job.id}.txt").read_text()
    assert "So the eigen vector, um, is here." in txt
    assert not path.exists()
    assert "eigenvector" in engine.prompts[0]


def test_undecodable_file_fails_and_is_deleted(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    job = store.create("notes.mp3", [])
    path = settings.data_dir / "uploads" / f"{job.id}.audio"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("this is not audio")
    store.update(job, status="queued", audio_path=str(path))
    Worker(store, FakeEngine(), settings).process(job.id)
    job = store.get(job.id)
    assert job.status == "failed"
    assert "decode" in job.error.lower()
    assert not path.exists()


def test_uncovered_speech_retried_then_marked(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    engine = FakeEngine([Segment(0, 10, "First part."), Segment(20, 30, "Last part.")])
    job, _ = _job_with_audio(settings, store)
    Worker(store, engine, settings).process(job.id)
    assert engine.window_calls, "the uncovered stretch should be re-transcribed"
    txt = (settings.data_dir / "transcripts" / f"{job.id}.txt").read_text()
    assert "[unclear 0:1" in txt
    assert txt.index("First part.") < txt.index("[unclear") < txt.index("Last part.")
    assert store.get(job.id).gaps


def test_uncovered_speech_recovered_by_retry(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    engine = FakeEngine([Segment(0, 10, "First part."), Segment(20, 30, "Last part.")],
                        windows={(11, 19): [Segment(11, 19, "And this is the middle part, which the first pass had skipped entirely.")]})
    job, _ = _job_with_audio(settings, store)
    Worker(store, engine, settings).process(job.id)
    txt = (settings.data_dir / "transcripts" / f"{job.id}.txt").read_text()
    assert "the middle part" in txt and "[unclear" not in txt


def test_silence_is_not_marked(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    engine = FakeEngine([Segment(0, 10, "First part."), Segment(20, 30, "Last part.")])
    job, _ = _job_with_audio(settings, store, silent=[(10, 20)])
    Worker(store, engine, settings).process(job.id)
    txt = (settings.data_dir / "transcripts" / f"{job.id}.txt").read_text()
    assert "[unclear" not in txt


def test_engine_crash_fails_job_and_deletes_audio(settings):
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    job, path = _job_with_audio(settings, store)
    Worker(store, FakeEngine(fail="HIP out of memory"), settings).process(job.id)
    job = store.get(job.id)
    assert job.status == "failed" and "HIP out of memory" in job.error
    assert not path.exists()


def test_thin_retry_is_still_marked(settings):
    # The re-run of a stretch with ~8 s of speech returns one word: the stretch must stay marked.
    store = JobStore(settings.data_dir, token_ttl_s=7200)
    engine = FakeEngine([Segment(0, 10, "First part."), Segment(20, 30, "Last part.")],
                        windows={(11, 19): [Segment(11, 12, "Okay.")]})
    job, _ = _job_with_audio(settings, store)
    Worker(store, engine, settings).process(job.id)
    txt = (settings.data_dir / "transcripts" / f"{job.id}.txt").read_text()
    assert "[unclear" in txt
    assert store.get(job.id).gaps
