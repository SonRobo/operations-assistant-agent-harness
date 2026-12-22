"""Idempotent operational dataset seeder for MongoDB and in-memory storage."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ops_harness.config import Settings
from ops_harness.dataset.loader import HFDownloader, load_dataset
from ops_harness.storage.protocol import StorageBundle

logger = logging.getLogger(__name__)


class SeedResult(BaseModel):
    """Summary returned after an idempotent dataset seeding run."""

    source: Literal["huggingface", "local"]
    repo_id: str | None = None
    knowledge_base_count: int
    services_count: int
    eval_scenarios_count: int


async def seed_storage(
    storage: StorageBundle,
    *,
    settings: Settings | None = None,
    local_dataset_dir: Path | None = None,
    hf_downloader: HFDownloader | None = None,
) -> SeedResult:
    """Idempotently seed knowledge_base and services collections into storage."""
    hf_repo = settings.hf_dataset_repo if settings is not None else None
    hf_token = settings.hf_token if settings is not None else None

    loaded = await asyncio.to_thread(
        load_dataset,
        hf_dataset_repo=hf_repo,
        hf_token=hf_token,
        local_dataset_dir=local_dataset_dir,
        hf_downloader=hf_downloader,
    )
    kb_count = await storage.upsert_knowledge_docs(loaded.knowledge_base)
    svc_count = await storage.upsert_services(loaded.services)

    result = SeedResult(
        source=loaded.source,
        repo_id=loaded.repo_id,
        knowledge_base_count=kb_count,
        services_count=svc_count,
        eval_scenarios_count=len(loaded.eval_scenarios),
    )
    logger.info(
        "Seeded operational dataset",
        extra={
            "event": "dataset_seeded",
            "source": result.source,
            "repo_id": result.repo_id,
            "knowledge_base_count": result.knowledge_base_count,
            "services_count": result.services_count,
        },
    )
    return result
