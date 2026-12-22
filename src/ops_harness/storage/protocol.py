"""StorageBundle protocol defining the persistence seam."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

from ops_harness.domain.enums import ApprovalStatus, IncidentStatus, RunStatus, Severity
from ops_harness.domain.errors import ErrorDetail
from ops_harness.domain.models import (
    ApprovalRecord,
    IncidentRecord,
    JobRecord,
    KnowledgeBaseDoc,
    RunRecord,
    ServiceStatusRecord,
    TraceEvent,
)


class StorageBundle(Protocol):
    """Deep repository interface implemented by InMemoryStorageBundle and MongoStorageBundle."""

    # Lifecycle & health
    async def ping(self) -> bool: ...
    async def ensure_indexes(self) -> None: ...
    async def close(self) -> None: ...

    # Runs
    async def create_run(self, run: RunRecord) -> RunRecord: ...
    async def get_run(self, run_id: str) -> RunRecord | None: ...
    async def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 50,
    ) -> list[RunRecord]: ...
    async def update_run(self, run_id: str, **fields: Any) -> RunRecord | None: ...
    async def update_run_if_status(
        self,
        run_id: str,
        *,
        expected_statuses: Sequence[RunStatus],
        **fields: Any,
    ) -> RunRecord | None: ...
    async def cancel_run(
        self,
        run_id: str,
        *,
        error: ErrorDetail,
        allowed_statuses: set[RunStatus],
    ) -> tuple[RunRecord, RunStatus] | None: ...

    # Jobs
    async def enqueue_job(self, job: JobRecord) -> JobRecord: ...
    async def get_job(self, job_id: str) -> JobRecord | None: ...
    async def claim_next_job(
        self,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> JobRecord | None: ...
    async def renew_job_lease(
        self,
        job_id: str,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> bool: ...
    async def complete_job(self, job_id: str, worker_id: str) -> JobRecord | None: ...
    async def cancel_job(self, job_id: str, worker_id: str) -> JobRecord | None: ...
    async def fail_job(
        self,
        job_id: str,
        worker_id: str,
        error: ErrorDetail,
    ) -> JobRecord | None: ...
    async def cancel_jobs_for_run(self, run_id: str) -> int: ...

    # Traces
    async def next_trace_seq(self, run_id: str) -> int: ...
    async def append_trace(self, event: TraceEvent) -> TraceEvent: ...
    async def list_traces(self, run_id: str, *, after_seq: int = 0) -> list[TraceEvent]: ...

    # Approvals
    async def create_approval(self, approval: ApprovalRecord) -> ApprovalRecord: ...
    async def get_approval(self, approval_id: str) -> ApprovalRecord | None: ...
    async def get_approvals_by_ids(
        self,
        approval_ids: Sequence[str],
    ) -> dict[str, ApprovalRecord]: ...
    async def get_approval_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> ApprovalRecord | None: ...
    async def update_approval(
        self,
        approval_id: str,
        **fields: Any,
    ) -> ApprovalRecord | None: ...
    async def list_approvals(
        self,
        *,
        run_id: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApprovalRecord]: ...
    async def cancel_pending_approvals_for_run(self, run_id: str) -> int: ...

    # Incidents
    async def create_incident(self, incident: IncidentRecord) -> IncidentRecord: ...
    async def get_incident(self, incident_id: str) -> IncidentRecord | None: ...
    async def get_incident_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> IncidentRecord | None: ...
    async def update_incident(
        self,
        incident_id: str,
        updates: dict[str, Any],
    ) -> IncidentRecord | None: ...
    async def list_incidents(
        self,
        *,
        run_id: str | None = None,
        severity: Severity | None = None,
        status: IncidentStatus | None = None,
        limit: int = 50,
    ) -> list[IncidentRecord]: ...

    # Knowledge Base & Services
    async def upsert_knowledge_docs(self, docs: list[KnowledgeBaseDoc]) -> int: ...
    async def list_knowledge_docs(self) -> list[KnowledgeBaseDoc]: ...
    async def search_knowledge_base(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[KnowledgeBaseDoc, float]]: ...
    async def upsert_services(self, services: list[ServiceStatusRecord]) -> int: ...
    async def get_service(self, service_name: str) -> ServiceStatusRecord | None: ...
    async def list_services(self) -> list[ServiceStatusRecord]: ...
