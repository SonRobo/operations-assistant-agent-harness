"""Runtime dependency container wiring storage, checkpointer, LLM, tracing, and worker."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ops_harness.config import Settings
from ops_harness.dataset.seeder import SeedResult, seed_storage
from ops_harness.graph.orchestrator import HarnessOrchestrator
from ops_harness.llm.base import ModelAdapter
from ops_harness.llm.factory import build_model_adapter
from ops_harness.observability.opik_adapter import OpikCallbackFactory
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.storage.checkpointer import CheckpointerHandle, build_checkpointer
from ops_harness.storage.memory import InMemoryStorageBundle
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.ask_user_tool import register_ask_user_tool
from ops_harness.tools.incident_tool import register_incident_tool
from ops_harness.tools.read_tools import build_default_tool_registry
from ops_harness.tools.registry import ToolExecutor, ToolRegistry
from ops_harness.worker.runner import Worker

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Shared dependency graph used by both the FastAPI app and standalone worker."""

    settings: Settings
    storage: StorageBundle
    checkpointer_handle: CheckpointerHandle
    model_adapter: ModelAdapter
    trace_recorder: ExecutionTraceRecorder
    opik_factory: OpikCallbackFactory
    tool_registry: ToolRegistry
    tool_executor: ToolExecutor
    orchestrator: HarnessOrchestrator
    worker: Worker
    last_seed_result: SeedResult | None = field(default=None)

    async def startup(self, *, fail_fast: bool = True) -> None:
        try:
            await self.storage.ensure_indexes()
            await self.checkpointer_handle.ensure_indexes()
            if self.settings.seed_on_startup:
                self.last_seed_result = await seed_storage(
                    self.storage,
                    settings=self.settings,
                )
        except Exception as exc:
            if fail_fast:
                raise
            logger.warning(
                "Startup storage initialization failed; continuing in degraded mode",
                extra={
                    "event": "startup_degraded",
                    "storage_backend": self.settings.storage_backend,
                    "error_type": exc.__class__.__name__,
                },
            )

    async def shutdown(self) -> None:
        await self.opik_factory.aflush()
        aclose = getattr(self.model_adapter, "aclose", None)
        if callable(aclose):
            await aclose()
        await self.checkpointer_handle.close()
        await self.storage.close()


def build_storage(settings: Settings) -> StorageBundle:
    """Instantiate only the configured StorageBundle without LLM or checkpointer wiring."""
    if settings.storage_backend == "memory":
        return InMemoryStorageBundle()
    from ops_harness.storage.mongo import MongoStorageBundle

    return MongoStorageBundle(
        uri=settings.mongodb_uri,
        db_name=settings.mongodb_db_name,
    )


def build_container(
    settings: Settings | None = None,
    *,
    storage: StorageBundle | None = None,
    checkpointer_handle: CheckpointerHandle | None = None,
    model_adapter: ModelAdapter | None = None,
    opik_factory: OpikCallbackFactory | None = None,
) -> AppContainer:
    """Construct a wired AppContainer with optional adapter overrides."""
    effective_settings = settings or Settings()
    effective_storage = storage or build_storage(effective_settings)
    effective_cp = checkpointer_handle or build_checkpointer(effective_settings)
    effective_model = model_adapter or build_model_adapter(effective_settings)
    effective_opik = opik_factory or OpikCallbackFactory(effective_settings)
    trace_recorder = ExecutionTraceRecorder(effective_storage)
    tool_registry = build_default_tool_registry(effective_storage)
    register_incident_tool(tool_registry, effective_storage)
    register_ask_user_tool(tool_registry)
    tool_executor = ToolExecutor(
        registry=tool_registry,
        trace_recorder=trace_recorder,
        default_timeout_seconds=effective_settings.default_tool_timeout_seconds,
        max_retries=effective_settings.tool_max_retries,
        retry_base_delay_seconds=effective_settings.tool_retry_base_delay_seconds,
    )

    orchestrator = HarnessOrchestrator(
        settings=effective_settings,
        storage=effective_storage,
        checkpointer=effective_cp.saver,
        model_adapter=effective_model,
        trace_recorder=trace_recorder,
        opik_factory=effective_opik,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
    )
    worker = Worker(
        storage=effective_storage,
        orchestrator=orchestrator,
        lease_seconds=effective_settings.worker_lease_seconds,
        heartbeat_seconds=effective_settings.worker_heartbeat_seconds,
        poll_interval_seconds=effective_settings.worker_poll_interval_seconds,
    )
    return AppContainer(
        settings=effective_settings,
        storage=effective_storage,
        checkpointer_handle=effective_cp,
        model_adapter=effective_model,
        trace_recorder=trace_recorder,
        opik_factory=effective_opik,
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        orchestrator=orchestrator,
        worker=worker,
    )
