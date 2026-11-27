"""Start the transcriber: load Whisper on the GPU, then serve the connector."""

from __future__ import annotations

import logging
import sys

import uvicorn

from .config import connector_url, load_settings
from .engine import make_engine
from .jobs import JobStore
from .server import Service, create_app
from .worker import Worker


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("transcribe_mcp")
    settings = load_settings()
    store = JobStore(settings.data_dir, token_ttl_s=settings.upload_token_ttl_s)
    store.recover_after_restart()
    store.prune(settings.retention_days)

    try:
        engine = make_engine(settings)
    except SystemExit:
        raise
    except Exception as e:  # make start-up failures readable in `docker compose logs`
        log.error("Could not start the transcription engine: %s", e)
        sys.exit(2)

    worker = Worker(store, engine, settings)
    worker.start()
    state = {"model_loaded": True}
    app = create_app(Service(settings, store, worker, state))

    url = connector_url(settings)
    bar = "=" * max(60, len(url) + 4)
    print(f"\n{bar}\n  Transcriber ready. Connector URL for claude.ai:\n  {url}\n{bar}\n", flush=True)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
