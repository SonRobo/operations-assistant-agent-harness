"""Core Pydantic v2 domain models persisted in storage and surfaced over HTTP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from ops_harness.domain.enums import (
    ApprovalStatus,
    FaultMode,
    IncidentStatus,
    JobStatus,
    JobType,
    RunStatus,
    Severity,
    TraceEventType,
)
from ops_harness.domain.errors import ErrorDetail


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Generate a readable prefixed unique identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


def clean_optional_str(value: str | None) -> str | None:
    """Strip an optional string and normalize empty or whitespace-only values to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def truncate_at_word_boundary(text: str, max_length: int) -> str:
    """Collapse whitespace and truncate at a word boundary without slicing mid-word."""
    clean = " ".join(text.split())
    if len(clean) <= max_length:
        return clean
    budget = max(1, max_length - 3)
    cut = clean[:budget]
    if clean[budget] != " ":
        last_space = cut.rfind(" ")
        if last_space > 0:
            cut = cut[:last_space]
    trimmed = cut.rstrip(" ,;:-") or cut
    return f"{trimmed}..."


def add_usage(
    prior_usage: dict[str, Any] | None,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    llm_calls: int = 0,
    tool_calls: int = 0,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Return a new serialized RunUsage dict incremented by the supplied deltas."""
    base = prior_usage or {}
    return {
        "input_tokens": int(base.get("input_tokens", 0)) + input_tokens,
        "output_tokens": int(base.get("output_tokens", 0)) + output_tokens,
        "total_tokens": int(base.get("total_tokens", 0)) + total_tokens,
        "llm_calls": int(base.get("llm_calls", 0)) + llm_calls,
        "tool_calls": int(base.get("tool_calls", 0)) + tool_calls,
        "total_latency_ms": round(float(base.get("total_latency_ms", 0.0)) + latency_ms, 2),
    }


class RunConfig(BaseModel):
    """Effective per-run execution limits after applying defaults and hard caps."""

    max_steps: int = Field(gt=0)
    max_duration_seconds: float = Field(gt=0)
    tool_timeout_seconds: float = Field(gt=0)


class FaultRule(BaseModel):
    """Deterministic fault-injection rule scoped to a single tool on a run."""

    mode: FaultMode
    fail_times: int | None = Field(default=None, ge=1)
    delay_seconds: float | None = Field(default=None, ge=0)
    error_message: str | None = None


class RunUsage(BaseModel):
    """Aggregated token and latency metrics for a run."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    total_latency_ms: float = 0.0


class PendingQuestion(BaseModel):
    """Clarifying question payload stored when a run pauses in WAITING_INPUT."""

    question: str
    context: str | None = None
    suggested_options: list[str] = Field(default_factory=list)
    tool_call_id: str | None = None


class RunRecord(BaseModel):
    """Persistent representation of an operational assistant run."""

    run_id: str = Field(default_factory=lambda: new_id("run"))
    thread_id: str = Field(default_factory=lambda: new_id("thr"))
    objective: str
    status: RunStatus = RunStatus.QUEUED
    config: RunConfig
    debug_faults: dict[str, FaultRule] = Field(default_factory=dict)
    latest_reasoning: str | None = None
    final_response: str | None = None
    pending_approval_id: str | None = None
    pending_question: PendingQuestion | None = None
    step_count: int = 0
    usage: RunUsage = Field(default_factory=RunUsage)
    error: ErrorDetail | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None


class JobRecord(BaseModel):
    """Persistent background job claimed atomically by workers."""

    job_id: str = Field(default_factory=lambda: new_id("job"))
    run_id: str
    job_type: JobType
    payload: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = JobStatus.QUEUED
    worker_id: str | None = None
    locked_at: datetime | None = None
    lease_expires_at: datetime | None = None
    attempts: int = 0
    error: ErrorDetail | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TraceEvent(BaseModel):
    """Ordered audit event belonging to a run's execution timeline."""

    trace_id: str = Field(default_factory=lambda: new_id("trc"))
    run_id: str
    job_id: str | None = None
    seq: int = Field(ge=1)
    step: int = Field(default=0, ge=0)
    event_type: TraceEventType
    timestamp: datetime = Field(default_factory=utc_now)
    duration_ms: float | None = None
    reasoning: str | None = None
    tool_name: str | None = None
    input_payload: dict[str, Any] | None = None
    output_payload: dict[str, Any] | None = None
    attempt: int | None = None
    usage: dict[str, int] | None = None
    error: ErrorDetail | None = None


class ApprovalRecord(BaseModel):
    """Human-in-the-loop approval record guarding side-effecting actions."""

    approval_id: str = Field(default_factory=lambda: new_id("apr"))
    run_id: str
    thread_id: str
    tool_call_id: str | None = None
    tool_name: str
    proposed_args: dict[str, Any]
    edited_args: dict[str, Any] | None = None
    final_args: dict[str, Any] | None = None
    idempotency_key: str
    reasoning: str | None = None
    status: ApprovalStatus = ApprovalStatus.PENDING
    reviewer: str | None = None
    decision_note: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    decided_at: datetime | None = None


class IncidentRecord(BaseModel):
    """Created operational incident persisted idempotently."""

    incident_id: str = Field(default_factory=lambda: new_id("inc"))
    run_id: str
    approval_id: str
    idempotency_key: str
    title: str
    description: str
    severity: Severity
    status: IncidentStatus = IncidentStatus.OPEN
    notes: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime | None = None


class KnowledgeBaseDoc(BaseModel):
    """Internal operations runbook, architecture note, or severity policy document."""

    doc_id: str
    title: str
    service: str | None = None
    category: str
    tags: list[str] = Field(default_factory=list)
    content: str
    updated_at: datetime = Field(default_factory=utc_now)


class ServiceStatusRecord(BaseModel):
    """Service telemetry snapshot stored in the services catalog."""

    service_name: str
    status: str
    owner_team: str
    latency_p95_ms: float
    error_rate_pct: float
    uptime_24h_pct: float
    dependencies: list[str] = Field(default_factory=list)
    recent_deployments: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""
    updated_at: datetime = Field(default_factory=utc_now)
