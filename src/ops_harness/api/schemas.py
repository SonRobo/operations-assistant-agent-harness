"""HTTP request and response Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ops_harness.domain.enums import (
    ApprovalDecision,
    ApprovalStatus,
    IncidentStatus,
    JobType,
    RunStatus,
    Severity,
)
from ops_harness.domain.errors import ErrorDetail
from ops_harness.domain.models import (
    ApprovalRecord,
    FaultRule,
    PendingQuestion,
    RunConfig,
    RunRecord,
    RunUsage,
    TraceEvent,
    clean_optional_str,
)
from ops_harness.tools.incident_tool import CreateIncidentInput


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    storage_backend: str
    storage_connected: bool
    llm_provider: str


class RunConfigOverride(BaseModel):
    max_steps: int | None = Field(default=None, gt=0)
    max_duration_seconds: float | None = Field(default=None, gt=0)
    tool_timeout_seconds: float | None = Field(default=None, gt=0)


class CreateRunRequest(BaseModel):
    objective: str = Field(min_length=1)
    config: RunConfigOverride | None = None
    debug_faults: dict[str, FaultRule] = Field(default_factory=dict)

    @field_validator("objective")
    @classmethod
    def objective_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("objective must not be empty or whitespace")
        return stripped


class CreateRunResponse(BaseModel):
    run_id: str
    job_id: str
    thread_id: str
    status: RunStatus
    config: RunConfig
    created_at: datetime


class ApprovalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    approval_id: str
    run_id: str
    thread_id: str
    tool_call_id: str | None = None
    tool_name: str
    proposed_args: dict[str, Any]
    edited_args: dict[str, Any] | None = None
    final_args: dict[str, Any] | None = None
    idempotency_key: str
    reasoning: str | None = None
    status: ApprovalStatus
    reviewer: str | None = None
    decision_note: str | None = None
    created_at: datetime
    decided_at: datetime | None = None


class ApprovalListResponse(BaseModel):
    items: list[ApprovalResponse]
    count: int


class IncidentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    incident_id: str
    run_id: str
    approval_id: str
    idempotency_key: str
    title: str
    description: str
    severity: Severity
    status: IncidentStatus
    notes: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class UpdateIncidentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, min_length=1, max_length=4000)
    severity: Severity | None = None
    status: IncidentStatus | None = None
    notes: str | None = Field(default=None, max_length=4000)

    @field_validator("title", "description")
    @classmethod
    def text_field_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty or whitespace")
        return stripped

    @field_validator("notes")
    @classmethod
    def normalize_notes(cls, value: str | None) -> str | None:
        return clean_optional_str(value)

    @model_validator(mode="after")
    def validate_partial_update(self) -> UpdateIncidentRequest:
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided to update an incident")
        for non_nullable in ("title", "description", "severity", "status"):
            if non_nullable in self.model_fields_set and getattr(self, non_nullable) is None:
                raise ValueError(f"{non_nullable} must not be null")
        return self


class IncidentListResponse(BaseModel):
    items: list[IncidentResponse]
    count: int


class SubmitApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecision
    reviewer: str | None = Field(default=None, max_length=120)
    note: str | None = Field(default=None, max_length=2000)
    reason: str | None = Field(default=None, max_length=2000)
    edited_args: dict[str, Any] | None = None

    @field_validator("reviewer", "note", "reason")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        return clean_optional_str(value)

    @model_validator(mode="after")
    def validate_decision_payload(self) -> SubmitApprovalRequest:
        if self.note is None and self.reason is not None:
            self.note = self.reason

        if self.decision == ApprovalDecision.EDIT:
            if not self.edited_args:
                raise ValueError("edited_args must be a non-empty object when decision is 'edit'")
            allowed_fields = set(CreateIncidentInput.model_fields.keys())
            unknown_fields = sorted(set(self.edited_args.keys()) - allowed_fields)
            if unknown_fields:
                raise ValueError(f"Unexpected fields in edited_args: {unknown_fields}")
            probe: dict[str, Any] = {
                "title": "placeholder title",
                "description": "placeholder description",
                "severity": Severity.SEV3.value,
            }
            probe.update(self.edited_args)
            CreateIncidentInput.model_validate(probe)
        elif self.edited_args is not None:
            raise ValueError("edited_args is only permitted when decision is 'edit'")

        return self


class ApprovalDecisionResponse(BaseModel):
    run_id: str
    job_id: str
    approval_id: str
    decision: ApprovalDecision
    status: RunStatus
    final_args: dict[str, Any] | None = None


class RunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: str
    thread_id: str
    objective: str
    status: RunStatus
    config: RunConfig
    latest_reasoning: str | None = None
    final_response: str | None = None
    pending_approval_id: str | None = None
    pending_approval: ApprovalResponse | None = None
    pending_question: PendingQuestion | None = None
    step_count: int = 0
    usage: RunUsage
    error: ErrorDetail | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None

    @classmethod
    def from_record(
        cls,
        record: RunRecord,
        *,
        pending_approval: ApprovalRecord | None = None,
    ) -> RunResponse:
        response = cls.model_validate(record)
        if pending_approval is not None:
            response.pending_approval = ApprovalResponse.model_validate(pending_approval)
        return response


class RunListResponse(BaseModel):
    items: list[RunResponse]
    count: int


class TraceListResponse(BaseModel):
    run_id: str
    events: list[TraceEvent]
    count: int


class SubmitInputRequest(BaseModel):
    message: str = Field(min_length=1)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be empty or whitespace")
        return stripped


class SubmitInputResponse(BaseModel):
    run_id: str
    job_id: str
    thread_id: str
    job_type: JobType
    status: RunStatus
    created_at: datetime


class CancelRunRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("reason")
    @classmethod
    def normalize_reason(cls, value: str | None) -> str | None:
        return clean_optional_str(value)


class CancelRunResponse(BaseModel):
    run_id: str
    thread_id: str
    status: RunStatus
    previous_status: RunStatus
    cancelled_jobs: int
    cancelled_approvals: int
    error: ErrorDetail | None = None
    completed_at: datetime | None = None
