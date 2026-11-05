"""Job records, persisted as one JSON file per job in <data>/jobs/."""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Job:
    id: str
    filename: str
    hint_terms: list[str]
    status: str  # waiting_for_upload | queued | transcribing | done | failed
    created_at: float
    token: str
    token_expires_at: float
    progress: float = 0.0
    error: str | None = None
    duration_s: float | None = None
    audio_path: str | None = None
    gaps: list[list[float]] = field(default_factory=list)
    retried_windows: int = 0
    started_at: float | None = None
    finished_at: float | None = None


class JobStore:
    def __init__(self, data_dir: Path, token_ttl_s: int):
        self.data_dir = Path(data_dir)
        self.jobs_dir = self.data_dir / "jobs"
        self.transcripts_dir = self.data_dir / "transcripts"
        self.uploads_dir = self.data_dir / "uploads"
        for d in (self.jobs_dir, self.transcripts_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.token_ttl_s = token_ttl_s
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        for p in self.jobs_dir.glob("*.json"):
            try:
                self._jobs[p.stem] = Job(**json.loads(p.read_text()))
            except (ValueError, TypeError):
                continue

    def _save(self, job: Job) -> None:
        tmp = self.jobs_dir / f"{job.id}.json.tmp"
        tmp.write_text(json.dumps(asdict(job)))
        tmp.replace(self.jobs_dir / f"{job.id}.json")

    def create(self, filename: str, hint_terms: list[str] | None) -> Job:
        with self._lock:
            job_id = secrets.token_hex(4)
            while job_id in self._jobs:
                job_id = secrets.token_hex(4)
            now = time.time()
            job = Job(id=job_id, filename=filename, hint_terms=list(hint_terms or []),
                      status="waiting_for_upload", created_at=now,
                      token=secrets.token_urlsafe(24), token_expires_at=now + self.token_ttl_s)
            self._jobs[job_id] = job
            self._save(job)
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id.strip())

    def by_token(self, token: str) -> Job | None:
        with self._lock:
            for job in self._jobs.values():
                if secrets.compare_digest(job.token, token):
                    return job
            return None

    def update(self, job: Job, **fields) -> Job:
        with self._lock:
            for k, v in fields.items():
                setattr(job, k, v)
            self._save(job)
            return job

    def recent(self, limit: int = 20) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    def recover_after_restart(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                if job.status in ("queued", "transcribing"):
                    self._delete_audio(job)
                    self.update(job, status="failed", error="server restarted, upload again")

    def _delete_audio(self, job: Job) -> None:
        for p in self.uploads_dir.glob(f"{job.id}*"):
            p.unlink(missing_ok=True)

    def prune(self, retention_days: int) -> None:
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            for job in [j for j in self._jobs.values() if j.created_at < cutoff]:
                self._delete_audio(job)
                for p in self.transcripts_dir.glob(f"{job.id}.*"):
                    p.unlink(missing_ok=True)
                (self.jobs_dir / f"{job.id}.json").unlink(missing_ok=True)
                del self._jobs[job.id]

    def transcript_text(self, job: Job) -> str | None:
        p = self.transcripts_dir / f"{job.id}.txt"
        return p.read_text() if p.exists() else None
