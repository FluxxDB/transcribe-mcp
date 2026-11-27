"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    public_base_url: str
    port: int
    connector_secret: str
    model_id: str
    language: str
    min_free_vram_gb: float
    retention_days: int
    max_upload_bytes: int
    part_chars: int
    upload_token_ttl_s: int
    long_poll_s: float
    engine: str
    batch_size: int
    second_model_id: str
    host: str


def _secret(data_dir: Path, env: Mapping[str, str]) -> str:
    explicit = env.get("CONNECTOR_SECRET", "").strip()
    if explicit:
        return explicit
    path = data_dir / "secret"
    if path.exists():
        return path.read_text().strip()
    value = secrets.token_urlsafe(32)  # 43 chars
    data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value + "\n")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    data_dir = Path(env.get("DATA_DIR", "/data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        public_base_url=env.get("PUBLIC_BASE_URL", "https://soybean-wsl.taila3fd19.ts.net").rstrip("/"),
        port=int(env.get("PORT", "8765")),
        connector_secret=_secret(data_dir, env),
        model_id=env.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo"),
        language=env.get("WHISPER_LANGUAGE", "en"),
        min_free_vram_gb=float(env.get("MIN_FREE_VRAM_GB", "8")),
        retention_days=int(env.get("RETENTION_DAYS", "30")),
        max_upload_bytes=int(env.get("MAX_UPLOAD_BYTES", str(2 * 1024**3))),
        part_chars=int(env.get("PART_CHARS", "25000")),
        upload_token_ttl_s=int(env.get("UPLOAD_TOKEN_TTL_S", "7200")),
        long_poll_s=float(env.get("LONG_POLL_S", "100")),
        engine=env.get("ENGINE", "whisper"),
        batch_size=int(env.get("WHISPER_BATCH", "8")),
        second_model_id=env.get("WHISPER_SECOND_MODEL", "openai/whisper-large-v3").strip(),
        host=env.get("HOST", "0.0.0.0"),
    )


def connector_url(s: Settings) -> str:
    return f"{s.public_base_url}/{s.connector_secret}/mcp"
