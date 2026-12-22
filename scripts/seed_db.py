#!/usr/bin/env python3
"""On-demand idempotent seeder populating MongoDB (or configured storage) with ops dataset.

Usage:
    uv run python scripts/seed_db.py
"""

from __future__ import annotations

import asyncio

from ops_harness.config import Settings
from ops_harness.dataset.seeder import seed_storage
from ops_harness.observability.logging import configure_logging
from ops_harness.runtime import build_storage


async def _run() -> None:
    settings = Settings(seed_on_startup=False)
    configure_logging(level=settings.log_level, component="seeder")
    storage = build_storage(settings)
    try:
        await storage.ensure_indexes()
        result = await seed_storage(storage, settings=settings)
        print(
            f"Seeded dataset from {result.source} "
            f"(kb={result.knowledge_base_count}, services={result.services_count}, "
            f"eval_scenarios={result.eval_scenarios_count})"
        )
    finally:
        await storage.close()


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
