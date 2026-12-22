"""Standalone background worker process entry point (`python -m ops_harness.worker.main`)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal

from ops_harness.config import Settings
from ops_harness.observability.logging import configure_logging
from ops_harness.runtime import build_container

logger = logging.getLogger(__name__)


async def run_worker() -> None:
    settings = Settings()
    configure_logging(level=settings.log_level, component="worker")
    container = build_container(settings)
    try:
        await container.startup()

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)

        logger.info(
            "Standalone worker initialized",
            extra={
                "event": "worker_ready",
                "storage_backend": settings.storage_backend,
                "llm_provider": container.model_adapter.provider_name,
            },
        )
        await container.worker.run_forever(stop_event=stop_event)
    finally:
        await container.shutdown()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
