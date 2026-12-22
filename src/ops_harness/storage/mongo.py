"""PyMongo AsyncMongoClient StorageBundle adapter for production and integration tests."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from pymongo import ASCENDING, DESCENDING, TEXT, AsyncMongoClient, ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from ops_harness.domain.enums import (
    ApprovalStatus,
    IncidentStatus,
    JobStatus,
    RunStatus,
    Severity,
)
from ops_harness.domain.errors import ErrorDetail
from ops_harness.domain.models import (
    ApprovalRecord,
    IncidentRecord,
    JobRecord,
    KnowledgeBaseDoc,
    RunRecord,
    ServiceStatusRecord,
    TraceEvent,
    utc_now,
)
from ops_harness.storage.memory import _KB_STOPWORDS, score_knowledge_docs

DEFAULT_SERVER_SELECTION_TIMEOUT_MS = 5000
DEFAULT_PING_TIMEOUT_SECONDS = 5.0


def _strip_mongo_id(doc: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(doc)
    cleaned.pop("_id", None)
    return cleaned


def _serialize_value(value: Any) -> Any:
    """Recursively convert models and Enums into BSON-safe primitives while keeping datetimes."""
    if hasattr(value, "model_dump"):
        return _serialize_value(value.model_dump(mode="python"))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return value


def _serialize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    return {key: _serialize_value(value) for key, value in fields.items()}


def build_mongo_timeout_kwargs(
    uri: str,
    server_selection_timeout_ms: int | None,
) -> dict[str, Any]:
    """Build bounded PyMongo timeout kwargs unless already specified in the URI."""
    kwargs: dict[str, Any] = {}
    if server_selection_timeout_ms is None:
        return kwargs
    uri_lower = uri.lower()
    if "serverselectiontimeoutms=" not in uri_lower:
        kwargs["serverSelectionTimeoutMS"] = server_selection_timeout_ms
    if "connecttimeoutms=" not in uri_lower:
        kwargs["connectTimeoutMS"] = server_selection_timeout_ms
    return kwargs


class MongoStorageBundle:
    """Async PyMongo implementation of StorageBundle."""

    def __init__(
        self,
        *,
        uri: str,
        db_name: str,
        server_selection_timeout_ms: int | None = DEFAULT_SERVER_SELECTION_TIMEOUT_MS,
    ) -> None:
        timeout_kwargs = build_mongo_timeout_kwargs(uri, server_selection_timeout_ms)
        self._client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            uri,
            tz_aware=True,
            **timeout_kwargs,
        )
        self._db: AsyncDatabase[dict[str, Any]] = self._client[db_name]

    @property
    def runs(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["runs"]

    @property
    def jobs(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["jobs"]

    @property
    def traces(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["execution_traces"]

    @property
    def trace_counters(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["trace_counters"]

    @property
    def approvals(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["approvals"]

    @property
    def incidents(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["incidents"]

    @property
    def knowledge_base(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["knowledge_base"]

    @property
    def services(self) -> AsyncCollection[dict[str, Any]]:
        return self._db["services"]

    async def ping(self) -> bool:
        try:
            await asyncio.wait_for(
                self._db.command("ping"),
                timeout=DEFAULT_PING_TIMEOUT_SECONDS,
            )
            return True
        except Exception:
            return False

    async def ensure_indexes(self) -> None:
        await self.runs.create_index([("status", ASCENDING), ("created_at", DESCENDING)])
        await self.runs.create_index([("thread_id", ASCENDING)])
        await self.jobs.create_index(
            [("status", ASCENDING), ("lease_expires_at", ASCENDING), ("created_at", ASCENDING)]
        )
        await self.jobs.create_index([("run_id", ASCENDING)])
        await self.traces.create_index([("run_id", ASCENDING), ("seq", ASCENDING)], unique=True)
        await self.approvals.create_index([("idempotency_key", ASCENDING)], unique=True)
        await self.approvals.create_index([("run_id", ASCENDING), ("status", ASCENDING)])
        await self.incidents.create_index([("idempotency_key", ASCENDING)], unique=True)
        await self.incidents.create_index([("run_id", ASCENDING)])
        await self.knowledge_base.create_index(
            [
                ("title", TEXT),
                ("tags", TEXT),
                ("service", TEXT),
                ("category", TEXT),
                ("content", TEXT),
            ],
            weights={"title": 10, "service": 8, "tags": 6, "category": 4, "content": 2},
            name="kb_text_search",
        )
        await self.services.create_index([("service_name", ASCENDING)], unique=True)

    async def close(self) -> None:
        await self._client.close()

    # --- Runs ---
    async def create_run(self, run: RunRecord) -> RunRecord:
        doc = _serialize_value(run.model_dump(mode="python"))
        doc["_id"] = run.run_id
        await self.runs.insert_one(doc)
        return run.model_copy(deep=True)

    async def get_run(self, run_id: str) -> RunRecord | None:
        doc = await self.runs.find_one({"_id": run_id})
        return RunRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        query: dict[str, Any] = {}
        if status is not None:
            query["status"] = status.value
        cursor = self.runs.find(query).sort("created_at", DESCENDING).limit(limit)
        docs = await cursor.to_list(length=limit)
        return [RunRecord.model_validate(_strip_mongo_id(doc)) for doc in docs]

    async def update_run(self, run_id: str, **fields: Any) -> RunRecord | None:
        updates = _serialize_fields(fields)
        updates.setdefault("updated_at", utc_now())
        doc = await self.runs.find_one_and_update(
            {"_id": run_id},
            {"$set": updates},
            return_document=ReturnDocument.AFTER,
        )
        return RunRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def update_run_if_status(
        self,
        run_id: str,
        *,
        expected_statuses: Sequence[RunStatus],
        **fields: Any,
    ) -> RunRecord | None:
        updates = _serialize_fields(fields)
        updates.setdefault("updated_at", utc_now())
        doc = await self.runs.find_one_and_update(
            {"_id": run_id, "status": {"$in": [s.value for s in expected_statuses]}},
            {"$set": updates},
            return_document=ReturnDocument.AFTER,
        )
        return RunRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def cancel_run(
        self,
        run_id: str,
        *,
        error: ErrorDetail,
        allowed_statuses: set[RunStatus],
    ) -> tuple[RunRecord, RunStatus] | None:
        now = utc_now()
        before_doc = await self.runs.find_one_and_update(
            {
                "_id": run_id,
                "status": {"$in": [s.value for s in allowed_statuses]},
            },
            {
                "$set": {
                    "status": RunStatus.CANCELLED.value,
                    "pending_question": None,
                    "pending_approval_id": None,
                    "error": _serialize_value(error.model_dump(mode="python")),
                    "completed_at": now,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.BEFORE,
        )
        if before_doc is None:
            return None
        before_run = RunRecord.model_validate(_strip_mongo_id(before_doc))
        previous_status = before_run.status
        effective_error = error.model_copy(
            update={"details": {**error.details, "previous_status": previous_status.value}},
            deep=True,
        )
        if error.details.get("previous_status") != previous_status.value:
            await self.runs.update_one(
                {"_id": run_id, "status": RunStatus.CANCELLED.value},
                {"$set": {"error": _serialize_value(effective_error.model_dump(mode="python"))}},
            )
        cancelled = before_run.model_copy(
            update={
                "status": RunStatus.CANCELLED,
                "pending_question": None,
                "pending_approval_id": None,
                "error": effective_error,
                "completed_at": now,
                "updated_at": now,
            },
            deep=True,
        )
        return cancelled, previous_status

    # --- Jobs ---
    async def enqueue_job(self, job: JobRecord) -> JobRecord:
        doc = _serialize_value(job.model_dump(mode="python"))
        doc["_id"] = job.job_id
        await self.jobs.insert_one(doc)
        return job.model_copy(deep=True)

    async def get_job(self, job_id: str) -> JobRecord | None:
        doc = await self.jobs.find_one({"_id": job_id})
        return JobRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def claim_next_job(
        self,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> JobRecord | None:
        current_time = now or utc_now()
        lease_expires = current_time + timedelta(seconds=lease_seconds)
        doc = await self.jobs.find_one_and_update(
            {
                "$or": [
                    {"status": JobStatus.QUEUED.value},
                    {
                        "status": JobStatus.PROCESSING.value,
                        "lease_expires_at": {"$lte": current_time},
                    },
                ]
            },
            {
                "$set": {
                    "status": JobStatus.PROCESSING.value,
                    "worker_id": worker_id,
                    "locked_at": current_time,
                    "lease_expires_at": lease_expires,
                    "updated_at": current_time,
                },
                "$inc": {"attempts": 1},
            },
            sort=[("created_at", ASCENDING)],
            return_document=ReturnDocument.AFTER,
        )
        return JobRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def renew_job_lease(
        self,
        job_id: str,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> bool:
        current_time = now or utc_now()
        result = await self.jobs.update_one(
            {
                "_id": job_id,
                "status": JobStatus.PROCESSING.value,
                "worker_id": worker_id,
            },
            {
                "$set": {
                    "lease_expires_at": current_time + timedelta(seconds=lease_seconds),
                    "updated_at": current_time,
                }
            },
        )
        return result.matched_count > 0

    async def _transition_processing_job(
        self,
        job_id: str,
        worker_id: str,
        *,
        new_status: JobStatus,
        error: ErrorDetail | None = None,
    ) -> JobRecord | None:
        updates: dict[str, Any] = {
            "status": new_status.value,
            "updated_at": utc_now(),
        }
        if error is not None:
            updates["error"] = _serialize_value(error.model_dump(mode="python"))
        doc = await self.jobs.find_one_and_update(
            {
                "_id": job_id,
                "worker_id": worker_id,
                "status": JobStatus.PROCESSING.value,
            },
            {"$set": updates},
            return_document=ReturnDocument.AFTER,
        )
        return JobRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def complete_job(self, job_id: str, worker_id: str) -> JobRecord | None:
        return await self._transition_processing_job(
            job_id,
            worker_id,
            new_status=JobStatus.COMPLETED,
        )

    async def cancel_job(self, job_id: str, worker_id: str) -> JobRecord | None:
        return await self._transition_processing_job(
            job_id,
            worker_id,
            new_status=JobStatus.CANCELLED,
        )

    async def fail_job(
        self,
        job_id: str,
        worker_id: str,
        error: ErrorDetail,
    ) -> JobRecord | None:
        return await self._transition_processing_job(
            job_id,
            worker_id,
            new_status=JobStatus.FAILED,
            error=error,
        )

    async def cancel_jobs_for_run(self, run_id: str) -> int:
        result = await self.jobs.update_many(
            {"run_id": run_id, "status": JobStatus.QUEUED.value},
            {"$set": {"status": JobStatus.CANCELLED.value, "updated_at": utc_now()}},
        )
        return int(result.modified_count)

    # --- Traces ---
    async def next_trace_seq(self, run_id: str) -> int:
        try:
            doc = await self.trace_counters.find_one_and_update(
                {"_id": run_id},
                {"$inc": {"seq": 1}},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            doc = await self.trace_counters.find_one_and_update(
                {"_id": run_id},
                {"$inc": {"seq": 1}},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        assert doc is not None
        return int(doc["seq"])

    async def append_trace(self, event: TraceEvent) -> TraceEvent:
        doc = _serialize_value(event.model_dump(mode="python"))
        doc["_id"] = event.trace_id
        await self.traces.insert_one(doc)
        return event.model_copy(deep=True)

    async def list_traces(self, run_id: str, *, after_seq: int = 0) -> list[TraceEvent]:
        query: dict[str, Any] = {"run_id": run_id}
        if after_seq > 0:
            query["seq"] = {"$gt": after_seq}
        cursor = self.traces.find(query).sort("seq", ASCENDING)
        docs = await cursor.to_list(length=None)
        return [TraceEvent.model_validate(_strip_mongo_id(doc)) for doc in docs]

    # --- Approvals ---
    async def create_approval(self, approval: ApprovalRecord) -> ApprovalRecord:
        doc = _serialize_value(approval.model_dump(mode="python"))
        doc["_id"] = approval.approval_id
        try:
            await self.approvals.insert_one(doc)
            return approval.model_copy(deep=True)
        except DuplicateKeyError:
            existing = await self.get_approval_by_idempotency_key(
                approval.idempotency_key
            ) or await self.get_approval(approval.approval_id)
            assert existing is not None
            return existing

    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        doc = await self.approvals.find_one({"_id": approval_id})
        return ApprovalRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def get_approvals_by_ids(
        self,
        approval_ids: Sequence[str],
    ) -> dict[str, ApprovalRecord]:
        unique_ids = list(dict.fromkeys(approval_ids))
        if not unique_ids:
            return {}
        cursor = self.approvals.find({"_id": {"$in": unique_ids}})
        docs = await cursor.to_list(length=len(unique_ids))
        records = [ApprovalRecord.model_validate(_strip_mongo_id(doc)) for doc in docs]
        return {record.approval_id: record for record in records}

    async def get_approval_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> ApprovalRecord | None:
        doc = await self.approvals.find_one({"idempotency_key": idempotency_key})
        return ApprovalRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def update_approval(
        self,
        approval_id: str,
        **fields: Any,
    ) -> ApprovalRecord | None:
        updates = _serialize_fields(fields)
        doc = await self.approvals.find_one_and_update(
            {"_id": approval_id},
            {"$set": updates},
            return_document=ReturnDocument.AFTER,
        )
        return ApprovalRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def list_approvals(
        self,
        *,
        run_id: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApprovalRecord]:
        query: dict[str, Any] = {}
        if run_id is not None:
            query["run_id"] = run_id
        if status is not None:
            query["status"] = status.value
        cursor = self.approvals.find(query).sort("created_at", DESCENDING).limit(limit)
        docs = await cursor.to_list(length=limit)
        return [ApprovalRecord.model_validate(_strip_mongo_id(doc)) for doc in docs]

    async def cancel_pending_approvals_for_run(self, run_id: str) -> int:
        result = await self.approvals.update_many(
            {"run_id": run_id, "status": ApprovalStatus.PENDING.value},
            {"$set": {"status": ApprovalStatus.CANCELLED.value, "decided_at": utc_now()}},
        )
        return int(result.modified_count)

    # --- Incidents ---
    async def create_incident(self, incident: IncidentRecord) -> IncidentRecord:
        doc = _serialize_value(incident.model_dump(mode="python"))
        doc["_id"] = incident.incident_id
        try:
            await self.incidents.insert_one(doc)
            return incident.model_copy(deep=True)
        except DuplicateKeyError:
            existing = await self.get_incident_by_idempotency_key(incident.idempotency_key)
            if existing is None:
                raw = await self.incidents.find_one({"_id": incident.incident_id})
                existing = IncidentRecord.model_validate(_strip_mongo_id(raw)) if raw else None
            assert existing is not None
            return existing

    async def get_incident(self, incident_id: str) -> IncidentRecord | None:
        doc = await self.incidents.find_one({"_id": incident_id})
        return IncidentRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def get_incident_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> IncidentRecord | None:
        doc = await self.incidents.find_one({"idempotency_key": idempotency_key})
        return IncidentRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def update_incident(
        self,
        incident_id: str,
        updates: dict[str, Any],
    ) -> IncidentRecord | None:
        patch = _serialize_fields({**updates, "updated_at": utc_now()})
        doc = await self.incidents.find_one_and_update(
            {"_id": incident_id},
            {"$set": patch},
            return_document=ReturnDocument.AFTER,
        )
        return IncidentRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def list_incidents(
        self,
        *,
        run_id: str | None = None,
        severity: Severity | None = None,
        status: IncidentStatus | None = None,
        limit: int = 50,
    ) -> list[IncidentRecord]:
        query: dict[str, Any] = {}
        if run_id is not None:
            query["run_id"] = run_id
        if severity is not None:
            query["severity"] = severity.value
        if status is not None:
            query["status"] = status.value
        cursor = self.incidents.find(query).sort("created_at", DESCENDING).limit(limit)
        docs = await cursor.to_list(length=limit)
        return [IncidentRecord.model_validate(_strip_mongo_id(doc)) for doc in docs]

    # --- Knowledge Base & Services ---
    async def upsert_knowledge_docs(self, docs: list[KnowledgeBaseDoc]) -> int:
        for kb_doc in docs:
            payload = _serialize_value(kb_doc.model_dump(mode="python"))
            payload["_id"] = kb_doc.doc_id
            try:
                await self.knowledge_base.replace_one(
                    {"_id": kb_doc.doc_id},
                    payload,
                    upsert=True,
                )
            except DuplicateKeyError:
                await self.knowledge_base.replace_one(
                    {"_id": kb_doc.doc_id},
                    payload,
                    upsert=True,
                )
        return len(docs)

    async def list_knowledge_docs(self) -> list[KnowledgeBaseDoc]:
        cursor = self.knowledge_base.find({}).sort("doc_id", ASCENDING)
        docs = await cursor.to_list(length=None)
        return [KnowledgeBaseDoc.model_validate(_strip_mongo_id(doc)) for doc in docs]

    async def search_knowledge_base(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[KnowledgeBaseDoc, float]]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        candidate_limit = max(limit * 6, 40)
        cursor = (
            self.knowledge_base.find(
                {"$text": {"$search": cleaned_query}},
                {"score": {"$meta": "textScore"}},
            )
            .sort([("score", {"$meta": "textScore"}), ("doc_id", ASCENDING)])
            .limit(candidate_limit)
        )
        docs = await cursor.to_list(length=candidate_limit)
        if docs:
            parsed_text_docs = [
                KnowledgeBaseDoc.model_validate(
                    _strip_mongo_id({k: v for k, v in raw.items() if k != "score"})
                )
                for raw in docs
            ]
            scored_text = score_knowledge_docs(parsed_text_docs, cleaned_query, limit=limit)
            if scored_text:
                return scored_text

        # Fallback regex match for partial or hyphenated identifiers not stemmed by $text
        tokens = list(
            dict.fromkeys(
                t
                for t in re.findall(r"[a-z0-9_-]+", cleaned_query.lower())
                if len(t) > 1 and t not in _KB_STOPWORDS
            )
        )
        if not tokens:
            return []
        regex_pattern = "|".join(re.escape(tok) for tok in tokens)
        regex_filter = {
            "$or": [
                {"title": {"$regex": regex_pattern, "$options": "i"}},
                {"service": {"$regex": regex_pattern, "$options": "i"}},
                {"tags": {"$regex": regex_pattern, "$options": "i"}},
                {"category": {"$regex": regex_pattern, "$options": "i"}},
                {"content": {"$regex": regex_pattern, "$options": "i"}},
            ]
        }
        fallback_docs = await self.knowledge_base.find(regex_filter).to_list(length=None)
        parsed_docs = [
            KnowledgeBaseDoc.model_validate(_strip_mongo_id(raw)) for raw in fallback_docs
        ]
        return score_knowledge_docs(parsed_docs, cleaned_query, limit=limit)

    async def upsert_services(self, services: list[ServiceStatusRecord]) -> int:
        for svc in services:
            key = svc.service_name.strip().lower()
            payload = _serialize_value(svc.model_dump(mode="python"))
            payload["_id"] = key
            try:
                await self.services.replace_one(
                    {"_id": key},
                    payload,
                    upsert=True,
                )
            except DuplicateKeyError:
                await self.services.replace_one(
                    {"_id": key},
                    payload,
                    upsert=True,
                )
        return len(services)

    async def get_service(self, service_name: str) -> ServiceStatusRecord | None:
        doc = await self.services.find_one({"_id": service_name.strip().lower()})
        return ServiceStatusRecord.model_validate(_strip_mongo_id(doc)) if doc else None

    async def list_services(self) -> list[ServiceStatusRecord]:
        cursor = self.services.find({}).sort("service_name", ASCENDING)
        docs = await cursor.to_list(length=None)
        return [ServiceStatusRecord.model_validate(_strip_mongo_id(doc)) for doc in docs]
