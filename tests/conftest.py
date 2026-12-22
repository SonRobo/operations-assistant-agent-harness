"""Top-level HTTP + Worker drain test seam shared across the test suite."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx
import pytest

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from ops_harness.domain.models import JobRecord
from ops_harness.llm.scripted import ScriptedModelAdapter
from ops_harness.runtime import AppContainer, build_container
from ops_harness.storage.memory import InMemoryStorageBundle


@dataclass
class HarnessTestClient:
    """Single top-level test seam: HTTP client + deterministic worker drain."""

    http: httpx.AsyncClient
    container: AppContainer
    model: ScriptedModelAdapter

    async def drain_worker(self, max_jobs: int = 50) -> list[JobRecord]:
        """Process queued jobs deterministically until queue is empty."""
        processed: list[JobRecord] = []
        for _ in range(max_jobs):
            job = await self.container.worker.process_next_job()
            if job is None:
                break
            processed.append(job)
        return processed


@pytest.fixture
async def harness_factory() -> AsyncIterator[Callable[..., Awaitable[HarnessTestClient]]]:
    """Create configured HarnessTestClient instances with automatic cleanup."""
    created: list[tuple[httpx.AsyncClient, AppContainer]] = []

    async def _create(
        *,
        settings: Settings | None = None,
        storage: InMemoryStorageBundle | None = None,
        model: ScriptedModelAdapter | None = None,
    ) -> HarnessTestClient:
        effective_settings = settings or Settings(
            storage_backend="memory",
            llm_provider="mock",
            opik_enabled=False,
            seed_on_startup=True,
        )
        effective_storage = storage or InMemoryStorageBundle()
        effective_model = model or ScriptedModelAdapter()
        container = build_container(
            effective_settings,
            storage=effective_storage,
            model_adapter=effective_model,
        )
        await container.startup()
        app = create_app(container=container)
        transport = httpx.ASGITransport(app=app)
        http_client = httpx.AsyncClient(transport=transport, base_url="http://test")
        created.append((http_client, container))
        return HarnessTestClient(http=http_client, container=container, model=effective_model)

    yield _create

    for http_client, container in reversed(created):
        await http_client.aclose()
        await container.shutdown()


@pytest.fixture
async def harness(
    harness_factory: Callable[..., Awaitable[HarnessTestClient]],
) -> HarnessTestClient:
    """Default in-memory HTTP + Worker test harness."""
    return await harness_factory()
