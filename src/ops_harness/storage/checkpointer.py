"""LangGraph checkpointer wiring (MemorySaver vs lazy MongoDBSaver)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver
from pymongo import MongoClient

from ops_harness.config import Settings
from ops_harness.storage.mongo import build_mongo_timeout_kwargs

DEFAULT_CHECKPOINTER_TIMEOUT_MS = 5000


class LazyMongoDBSaver(BaseCheckpointSaver[str]):
    """Defers MongoDBSaver construction and index creation until startup or first use.

    ``langgraph-checkpoint-mongodb`` creates collection indexes synchronously inside
    ``MongoDBSaver.__init__``. Wrapping it lazily prevents synchronous API construction
    from crashing when MongoDB is temporarily unavailable, allowing ``/api/v1/health``
    to report ``503 degraded`` cleanly.
    """

    def __init__(
        self,
        *,
        uri: str,
        db_name: str,
        checkpoint_collection_name: str = "checkpoints",
        writes_collection_name: str = "checkpoint_writes",
        timeout_ms: int | None = DEFAULT_CHECKPOINTER_TIMEOUT_MS,
    ) -> None:
        super().__init__()
        self._uri = uri
        self._db_name = db_name
        self._checkpoint_collection_name = checkpoint_collection_name
        self._writes_collection_name = writes_collection_name
        self._timeout_ms = timeout_ms
        self._lock = threading.Lock()
        self._sync_client: MongoClient[dict[str, Any]] | None = None
        self._saver: BaseCheckpointSaver[str] | None = None

    def ensure_initialized(self) -> BaseCheckpointSaver[str]:
        """Connect sync MongoClient and instantiate MongoDBSaver (creating indexes once)."""
        if self._saver is not None:
            return self._saver
        with self._lock:
            if self._saver is not None:
                return self._saver
            from langgraph.checkpoint.mongodb import MongoDBSaver

            sync_client: MongoClient[dict[str, Any]] = MongoClient(
                self._uri,
                **build_mongo_timeout_kwargs(self._uri, self._timeout_ms),
            )
            try:
                saver = MongoDBSaver(
                    client=sync_client,
                    db_name=self._db_name,
                    checkpoint_collection_name=self._checkpoint_collection_name,
                    writes_collection_name=self._writes_collection_name,
                )
            except Exception:
                sync_client.close()
                raise
            self._sync_client = sync_client
            self._saver = cast(BaseCheckpointSaver[str], saver)
            return self._saver

    async def _aensure_initialized(self) -> BaseCheckpointSaver[str]:
        if self._saver is not None:
            return self._saver
        return await asyncio.to_thread(self.ensure_initialized)

    def close(self) -> None:
        """Close the underlying synchronous MongoClient if initialized."""
        with self._lock:
            self._saver = None
            if self._sync_client is not None:
                client = self._sync_client
                self._sync_client = None
                client.close()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.ensure_initialized().get_tuple(config)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        saver = await self._aensure_initialized()
        return await saver.aget_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return self.ensure_initialized().list(config, filter=filter, before=before, limit=limit)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        saver = await self._aensure_initialized()
        async for item in saver.alist(config, filter=filter, before=before, limit=limit):
            yield item

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.ensure_initialized().put(config, checkpoint, metadata, new_versions)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        saver = await self._aensure_initialized()
        return await saver.aput(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.ensure_initialized().put_writes(config, writes, task_id, task_path)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        saver = await self._aensure_initialized()
        await saver.aput_writes(config, writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        self.ensure_initialized().delete_thread(thread_id)

    async def adelete_thread(self, thread_id: str) -> None:
        saver = await self._aensure_initialized()
        await saver.adelete_thread(thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        if self._saver is not None:
            return self._saver.get_next_version(current, channel)
        return super().get_next_version(current, channel)


@dataclass
class CheckpointerHandle:
    """Owns a LangGraph checkpointer and any underlying sync MongoDB client lifecycle."""

    saver: BaseCheckpointSaver[Any]
    _lazy_mongo: LazyMongoDBSaver | None = None

    async def ensure_indexes(self) -> None:
        """Idempotently initialize MongoDBSaver (which creates its own indexes automatically)."""
        if self._lazy_mongo is None:
            return
        await asyncio.to_thread(self._lazy_mongo.ensure_initialized)

    async def close(self) -> None:
        if self._lazy_mongo is not None:
            self._lazy_mongo.close()


def build_checkpointer(settings: Settings) -> CheckpointerHandle:
    """Build the appropriate LangGraph checkpointer for the configured storage backend.

    Note: langgraph-checkpoint-mongodb==0.5.x exports only MongoDBSaver, which requires
    a synchronous pymongo.MongoClient (its async methods delegate via run_in_executor).
    Initialization is deferred via LazyMongoDBSaver until startup/first use.
    """
    if settings.storage_backend == "memory":
        return CheckpointerHandle(saver=MemorySaver())

    lazy_saver = LazyMongoDBSaver(
        uri=settings.mongodb_uri,
        db_name=settings.mongodb_db_name,
        checkpoint_collection_name="checkpoints",
        writes_collection_name="checkpoint_writes",
        timeout_ms=DEFAULT_CHECKPOINTER_TIMEOUT_MS,
    )
    return CheckpointerHandle(saver=lazy_saver, _lazy_mongo=lazy_saver)
