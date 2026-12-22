"""Standalone HTTP API process entry point (`python -m ops_harness.api.main`)."""

from __future__ import annotations

import uvicorn

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from ops_harness.observability.logging import configure_logging


def main() -> None:
    settings = Settings()
    configure_logging(level=settings.log_level, component="api")
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,
    )


if __name__ == "__main__":
    main()
