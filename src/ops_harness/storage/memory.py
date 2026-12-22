"""In-memory StorageBundle adapter for fast deterministic offline tests."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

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

_KB_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def _extract_doc_tokens(text: str) -> set[str]:
    base_tokens = set(re.findall(r"[a-z0-9_-]+", text.lower()))
    expanded = set(base_tokens)
    for tok in base_tokens:
        for part in re.split(r"[-_]+", tok):
            if len(part) > 1:
                expanded.add(part)
    return expanded


def _token_matches_doc(query_token: str, doc_tokens: set[str]) -> bool:
    if query_token in doc_tokens:
        return True
    if len(query_token) >= 4:
        if f"{query_token}s" in doc_tokens or f"{query_token}es" in doc_tokens:
            return True
        if (
            query_token.endswith("s")
            and not query_token.endswith("ss")
            and query_token[:-1] in doc_tokens
        ):
            return True
        if (
            query_token.endswith("es")
            and len(query_token) >= 6
            and query_token[:-2] in doc_tokens
        ):
            return True
        if query_token.endswith("y") and f"{query_token[:-1]}ies" in doc_tokens:
            return True
        if (
            query_token.endswith("ies")
            and len(query_token) >= 6
            and f"{query_token[:-3]}y" in doc_tokens
        ):
            return True
    return False


def score_knowledge_docs(
    docs: Iterable[KnowledgeBaseDoc],
    query: str,
    *,
    limit: int = 5,
) -> list[tuple[KnowledgeBaseDoc, float]]:
    """Score and rank knowledge base docs deterministically with doc_id tie-breaking."""
    normalized_query = query.strip().lower()
    raw_tokens = re.findall(r"[a-z0-9_-]+", normalized_query)
    tokens: list[str] = []
    seen_tokens: set[str] = set()
    for tok in raw_tokens:
        if len(tok) > 1 and tok not in _KB_STOPWORDS and tok not in seen_tokens:
            tokens.append(tok)
            seen_tokens.add(tok)
    if not tokens:
        return []

    min_matches = 1 if len(tokens) == 1 else max(2, math.ceil(len(tokens) * 0.5))

    scored: list[tuple[KnowledgeBaseDoc, float]] = []
    for doc in docs:
        title_lower = doc.title.lower()
        content_lower = doc.content.lower()
        title_tokens = _extract_doc_tokens(doc.title)
        service_tokens = _extract_doc_tokens(doc.service or "")
        tags_tokens = _extract_doc_tokens(" ".join(doc.tags))
        category_tokens = _extract_doc_tokens(doc.category)
        content_tokens = _extract_doc_tokens(doc.content)
        all_tokens = (
            title_tokens | service_tokens | tags_tokens | category_tokens | content_tokens
        )

        matched_tokens = [tok for tok in tokens if _token_matches_doc(tok, all_tokens)]
        exact_service_match = bool(doc.service and doc.service.lower() in seen_tokens)
        if len(matched_tokens) < min_matches and not exact_service_match:
            continue

        score = 0.0
        if normalized_query in title_lower:
            score += 4.0
        elif normalized_query in content_lower:
            score += 1.5
        for tok in matched_tokens:
            if _token_matches_doc(tok, title_tokens):
                score += 3.0
            if _token_matches_doc(tok, service_tokens):
                score += 2.5
            if _token_matches_doc(tok, tags_tokens):
                score += 2.0
            if _token_matches_doc(tok, category_tokens):
                score += 1.5
            if _token_matches_doc(tok, content_tokens):
                score += 1.0
        if score > 0:
            scored.append((doc.model_copy(deep=True), score))
    scored.sort(key=lambda pair: (-pair[1], pair[0].doc_id))
    return scored[:limit]


class InMemoryStorageBundle:
    """Task-safe (single event loop) in-memory implementation of StorageBundle."""

    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self._lock = asyncio.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._traces: dict[str, list[TraceEvent]] = {}
        self._trace_seqs: dict[str, int] = {}
        self._approvals: dict[str, ApprovalRecord] = {}
        self._approvals_by_key: dict[str, str] = {}
        self._incidents: dict[str, IncidentRecord] = {}
        self._incidents_by_key: dict[str, str] = {}
        self._kb_docs: dict[str, KnowledgeBaseDoc] = {}
        self._services: dict[str, ServiceStatusRecord] = {}

    async def ping(self) -> bool:
        return self.healthy

    async def ensure_indexes(self) -> None:
        return None

    async def close(self) -> None:
        return None

    # --- Runs ---
    async def create_run(self, run: RunRecord) -> RunRecord:
        async with self._lock:
            stored = run.model_copy(deep=True)
            self._runs[stored.run_id] = stored
            return stored.model_copy(deep=True)

    async def get_run(self, run_id: str) -> RunRecord | None:
        async with self._lock:
            run = self._runs.get(run_id)
            return run.model_copy(deep=True) if run is not None else None

    async def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        async with self._lock:
            items = list(reversed(list(self._runs.values())))
            if status is not None:
                items = [r for r in items if r.status == status]
            items.sort(key=lambda r: r.created_at, reverse=True)
            return [r.model_copy(deep=True) for r in items[:limit]]

    async def update_run(self, run_id: str, **fields: Any) -> RunRecord | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            updates = dict(fields)
            updates.setdefault("updated_at", utc_now())
            updated = run.model_copy(update=updates, deep=True)
            self._runs[run_id] = updated
            return updated.model_copy(deep=True)

    async def update_run_if_status(
        self,
        run_id: str,
        *,
        expected_statuses: Sequence[RunStatus],
        **fields: Any,
    ) -> RunRecord | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.status not in expected_statuses:
                return None
            updates = dict(fields)
            updates.setdefault("updated_at", utc_now())
            updated = run.model_copy(update=updates, deep=True)
            self._runs[run_id] = updated
            return updated.model_copy(deep=True)

    async def cancel_run(
        self,
        run_id: str,
        *,
        error: ErrorDetail,
        allowed_statuses: set[RunStatus],
    ) -> tuple[RunRecord, RunStatus] | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.status not in allowed_statuses:
                return None
            previous_status = run.status
            now = utc_now()
            effective_error = error.model_copy(
                update={"details": {**error.details, "previous_status": previous_status.value}},
                deep=True,
            )
            updated = run.model_copy(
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
            self._runs[run_id] = updated
            return updated.model_copy(deep=True), previous_status
    # --- Jobs ---
    async def enqueue_job(self, job: JobRecord) -> JobRecord:
        async with self._lock:
            stored = job.model_copy(deep=True)
            self._jobs[stored.job_id] = stored
            return stored.model_copy(deep=True)

    async def get_job(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    async def claim_next_job(
        self,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> JobRecord | None:
        async with self._lock:
            current_time = now or utc_now()
            eligible = [
                j
                for j in self._jobs.values()
                if j.status == JobStatus.QUEUED
                or (
                    j.status == JobStatus.PROCESSING
                    and j.lease_expires_at is not None
                    and j.lease_expires_at <= current_time
                )
            ]
            if not eligible:
                return None
            eligible.sort(key=lambda j: j.created_at)
            target = eligible[0]
            updated = target.model_copy(
                update={
                    "status": JobStatus.PROCESSING,
                    "worker_id": worker_id,
                    "locked_at": current_time,
                    "lease_expires_at": current_time + timedelta(seconds=lease_seconds),
                    "attempts": target.attempts + 1,
                    "updated_at": current_time,
                },
                deep=True,
            )
            self._jobs[target.job_id] = updated
            return updated.model_copy(deep=True)

    async def renew_job_lease(
        self,
        job_id: str,
        worker_id: str,
        lease_seconds: int,
        *,
        now: datetime | None = None,
    ) -> bool:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.PROCESSING or job.worker_id != worker_id:
                return False
            current_time = now or utc_now()
            self._jobs[job_id] = job.model_copy(
                update={
                    "lease_expires_at": current_time + timedelta(seconds=lease_seconds),
                    "updated_at": current_time,
                },
                deep=True,
            )
            return True

    async def _transition_processing_job(
        self,
        job_id: str,
        worker_id: str,
        *,
        new_status: JobStatus,
        error: ErrorDetail | None = None,
    ) -> JobRecord | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.worker_id != worker_id or job.status != JobStatus.PROCESSING:
                return None
            updates: dict[str, Any] = {
                "status": new_status,
                "updated_at": utc_now(),
            }
            if error is not None:
                updates["error"] = error.model_copy(deep=True)
            updated = job.model_copy(update=updates, deep=True)
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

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
        async with self._lock:
            cancelled = 0
            now = utc_now()
            for job_id, job in list(self._jobs.items()):
                if job.run_id == run_id and job.status == JobStatus.QUEUED:
                    self._jobs[job_id] = job.model_copy(
                        update={"status": JobStatus.CANCELLED, "updated_at": now},
                        deep=True,
                    )
                    cancelled += 1
            return cancelled

    # --- Traces ---
    async def next_trace_seq(self, run_id: str) -> int:
        async with self._lock:
            nxt = self._trace_seqs.get(run_id, 0) + 1
            self._trace_seqs[run_id] = nxt
            return nxt

    async def append_trace(self, event: TraceEvent) -> TraceEvent:
        async with self._lock:
            stored = event.model_copy(deep=True)
            self._traces.setdefault(stored.run_id, []).append(stored)
            return stored.model_copy(deep=True)

    async def list_traces(self, run_id: str, *, after_seq: int = 0) -> list[TraceEvent]:
        async with self._lock:
            events = [e for e in self._traces.get(run_id, []) if e.seq > after_seq]
            events.sort(key=lambda e: e.seq)
            return [e.model_copy(deep=True) for e in events]

    # --- Approvals ---
    async def create_approval(self, approval: ApprovalRecord) -> ApprovalRecord:
        async with self._lock:
            existing_id = self._approvals_by_key.get(approval.idempotency_key)
            if existing_id is not None:
                return self._approvals[existing_id].model_copy(deep=True)
            stored = approval.model_copy(deep=True)
            self._approvals[stored.approval_id] = stored
            self._approvals_by_key[stored.idempotency_key] = stored.approval_id
            return stored.model_copy(deep=True)

    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        async with self._lock:
            record = self._approvals.get(approval_id)
            return record.model_copy(deep=True) if record is not None else None

    async def get_approvals_by_ids(
        self,
        approval_ids: Sequence[str],
    ) -> dict[str, ApprovalRecord]:
        if not approval_ids:
            return {}
        async with self._lock:
            return {
                aid: self._approvals[aid].model_copy(deep=True)
                for aid in approval_ids
                if aid in self._approvals
            }

    async def get_approval_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> ApprovalRecord | None:
        async with self._lock:
            approval_id = self._approvals_by_key.get(idempotency_key)
            if approval_id is None:
                return None
            return self._approvals[approval_id].model_copy(deep=True)

    async def update_approval(
        self,
        approval_id: str,
        **fields: Any,
    ) -> ApprovalRecord | None:
        async with self._lock:
            record = self._approvals.get(approval_id)
            if record is None:
                return None
            updated = record.model_copy(update=fields, deep=True)
            self._approvals[approval_id] = updated
            return updated.model_copy(deep=True)

    async def list_approvals(
        self,
        *,
        run_id: str | None = None,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApprovalRecord]:
        async with self._lock:
            items = list(self._approvals.values())
            if run_id is not None:
                items = [a for a in items if a.run_id == run_id]
            if status is not None:
                items = [a for a in items if a.status == status]
            items.sort(key=lambda a: a.created_at, reverse=True)
            return [a.model_copy(deep=True) for a in items[:limit]]

    async def cancel_pending_approvals_for_run(self, run_id: str) -> int:
        async with self._lock:
            cancelled = 0
            now = utc_now()
            for approval_id, record in list(self._approvals.items()):
                if record.run_id == run_id and record.status == ApprovalStatus.PENDING:
                    self._approvals[approval_id] = record.model_copy(
                        update={"status": ApprovalStatus.CANCELLED, "decided_at": now},
                        deep=True,
                    )
                    cancelled += 1
            return cancelled

    # --- Incidents ---
    async def create_incident(self, incident: IncidentRecord) -> IncidentRecord:
        async with self._lock:
            existing_id = self._incidents_by_key.get(incident.idempotency_key)
            if existing_id is not None:
                return self._incidents[existing_id].model_copy(deep=True)
            stored = incident.model_copy(deep=True)
            self._incidents[stored.incident_id] = stored
            self._incidents_by_key[stored.idempotency_key] = stored.incident_id
            return stored.model_copy(deep=True)

    async def get_incident(self, incident_id: str) -> IncidentRecord | None:
        async with self._lock:
            record = self._incidents.get(incident_id)
            return record.model_copy(deep=True) if record is not None else None

    async def get_incident_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> IncidentRecord | None:
        async with self._lock:
            incident_id = self._incidents_by_key.get(idempotency_key)
            if incident_id is None:
                return None
            return self._incidents[incident_id].model_copy(deep=True)

    async def update_incident(
        self,
        incident_id: str,
        updates: dict[str, Any],
    ) -> IncidentRecord | None:
        async with self._lock:
            record = self._incidents.get(incident_id)
            if record is None:
                return None
            patch = {**updates, "updated_at": utc_now()}
            updated = record.model_copy(update=patch, deep=True)
            self._incidents[incident_id] = updated
            return updated.model_copy(deep=True)

    async def list_incidents(
        self,
        *,
        run_id: str | None = None,
        severity: Severity | None = None,
        status: IncidentStatus | None = None,
        limit: int = 50,
    ) -> list[IncidentRecord]:
        async with self._lock:
            items = list(self._incidents.values())
            if run_id is not None:
                items = [i for i in items if i.run_id == run_id]
            if severity is not None:
                items = [i for i in items if i.severity == severity]
            if status is not None:
                items = [i for i in items if i.status == status]
            items.sort(key=lambda i: i.created_at, reverse=True)
            return [i.model_copy(deep=True) for i in items[:limit]]

    # --- Knowledge Base & Services ---
    async def upsert_knowledge_docs(self, docs: list[KnowledgeBaseDoc]) -> int:
        async with self._lock:
            for doc in docs:
                self._kb_docs[doc.doc_id] = doc.model_copy(deep=True)
            return len(docs)

    async def list_knowledge_docs(self) -> list[KnowledgeBaseDoc]:
        async with self._lock:
            items = list(self._kb_docs.values())
            items.sort(key=lambda d: d.doc_id)
            return [d.model_copy(deep=True) for d in items]

    async def search_knowledge_base(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[tuple[KnowledgeBaseDoc, float]]:
        async with self._lock:
            return score_knowledge_docs(self._kb_docs.values(), query, limit=limit)

    async def upsert_services(self, services: list[ServiceStatusRecord]) -> int:
        async with self._lock:
            for svc in services:
                self._services[svc.service_name.strip().lower()] = svc.model_copy(deep=True)
            return len(services)

    async def get_service(self, service_name: str) -> ServiceStatusRecord | None:
        async with self._lock:
            svc = self._services.get(service_name.strip().lower())
            return svc.model_copy(deep=True) if svc is not None else None

    async def list_services(self) -> list[ServiceStatusRecord]:
        async with self._lock:
            items = list(self._services.values())
            items.sort(key=lambda s: s.service_name)
            return [s.model_copy(deep=True) for s in items]
