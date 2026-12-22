"""Canonical domain enumerations shared across the entire harness."""

from __future__ import annotations

from enum import StrEnum


class RunStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    WAITING_INPUT = "WAITING_INPUT"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"
    CANCELLED = "CANCELLED"


TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.TIMED_OUT,
        RunStatus.MAX_STEPS_EXCEEDED,
        RunStatus.CANCELLED,
    }
)

TERMINAL_RUN_STATUS_VALUES: frozenset[str] = frozenset(
    status.value for status in TERMINAL_RUN_STATUSES
)

ACTIVE_RUN_STATUSES: tuple[RunStatus, ...] = (
    RunStatus.QUEUED,
    RunStatus.RUNNING,
    RunStatus.WAITING_APPROVAL,
    RunStatus.WAITING_INPUT,
)

PAUSED_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.WAITING_APPROVAL,
        RunStatus.WAITING_INPUT,
    }
)


class JobType(StrEnum):
    START_RUN = "START_RUN"
    RESUME_APPROVAL = "RESUME_APPROVAL"
    RESUME_INPUT = "RESUME_INPUT"
    CONTINUE_RUN = "CONTINUE_RUN"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ApprovalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class ApprovalDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


class Severity(StrEnum):
    SEV1 = "SEV1"
    SEV2 = "SEV2"
    SEV3 = "SEV3"
    SEV4 = "SEV4"


class IncidentStatus(StrEnum):
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    MITIGATED = "MITIGATED"
    RESOLVED = "RESOLVED"


class TraceEventType(StrEnum):
    RUN_STARTED = "run_started"
    LLM_CALL = "llm_call"
    LLM_MALFORMED = "llm_malformed"
    TOOL_CALL = "tool_call"
    TOOL_RETRY = "tool_retry"
    TOOL_ERROR = "tool_error"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_DECIDED = "approval_decided"
    INPUT_REQUESTED = "input_requested"
    INPUT_RECEIVED = "input_received"
    LIMIT_REACHED = "limit_reached"
    RUN_CANCELLED = "run_cancelled"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"


class FaultMode(StrEnum):
    TIMEOUT = "timeout"
    TRANSIENT_ERROR = "transient_error"
    PERMANENT_ERROR = "permanent_error"
    MALFORMED_OUTPUT = "malformed_output"
