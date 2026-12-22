"""Side-effecting create_incident tool with strict validation, approval guard & idempotency."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ops_harness.domain.enums import ApprovalStatus, Severity
from ops_harness.domain.errors import ErrorCode, HarnessError
from ops_harness.domain.models import IncidentRecord
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.registry import (
    ToolCategory,
    ToolExecutionContext,
    ToolRegistry,
    ToolSpec,
)

CREATE_INCIDENT_TOOL_NAME = "create_incident"


class CreateIncidentInput(BaseModel):
    """Strict validated input schema for create_incident."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        min_length=1,
        max_length=200,
        description="Concise incident title describing the affected service and symptom.",
    )
    description: str = Field(
        min_length=1,
        max_length=4000,
        description=(
            "Detailed operational impact, root cause findings, telemetry evidence, "
            "and recommended mitigation steps."
        ),
    )
    severity: Severity = Field(
        description="Incident severity level: SEV1, SEV2, SEV3, or SEV4.",
    )

    @field_validator("title", "description")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty or whitespace")
        return stripped


class CreateIncidentOutput(BaseModel):
    """Strict validated output schema for create_incident."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    approval_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    severity: Severity
    status: str = Field(min_length=1)
    created_at: datetime
    deduplicated: bool = False


def build_incident_idempotency_key(
    *,
    run_id: str,
    thread_id: str,
    tool_call_id: str | None,
    proposed_args: dict[str, Any],
    step: int = 0,
    job_id: str | None = None,
) -> str:
    """Derive a deterministic approval-bound idempotency key for a create_incident invocation."""
    cleaned_call_id = (tool_call_id or "").strip()
    if cleaned_call_id:
        call_discriminator = cleaned_call_id
    else:
        canonical_args = json.dumps(proposed_args, sort_keys=True, separators=(",", ":"))
        call_discriminator = f"step:{step}:{canonical_args}"

    payload: dict[str, Any] = {
        "run_id": run_id,
        "thread_id": thread_id,
        "tool_name": CREATE_INCIDENT_TOOL_NAME,
        "call_id": call_discriminator,
    }
    cleaned_job_id = (job_id or "").strip()
    if cleaned_job_id:
        payload["job_id"] = cleaned_job_id

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"idem_inc_{digest}"


def _incident_to_output_dict(
    record: IncidentRecord,
    *,
    deduplicated: bool,
) -> dict[str, Any]:
    return {
        "incident_id": record.incident_id,
        "run_id": record.run_id,
        "approval_id": record.approval_id,
        "idempotency_key": record.idempotency_key,
        "title": record.title,
        "description": record.description,
        "severity": record.severity,
        "status": record.status.value,
        "created_at": record.created_at,
        "deduplicated": deduplicated,
    }


def register_incident_tool(registry: ToolRegistry, storage: StorageBundle) -> ToolRegistry:
    """Register the approval-gated, non-retryable create_incident tool."""

    async def _create_incident(
        args: CreateIncidentInput,
        context: ToolExecutionContext,
    ) -> dict[str, Any]:
        # Server-side defense-in-depth: never create an incident without a verified
        # APPROVED approval record bound to this exact run, tool, and payload.
        if not context.approval_id or not context.approval_id.strip():
            raise HarnessError(
                ErrorCode.APPROVAL_REQUIRED,
                "create_incident requires an approved human approval record",
                details={"run_id": context.run_id, "tool_name": CREATE_INCIDENT_TOOL_NAME},
            )

        approval = await storage.get_approval(context.approval_id)
        if approval is None:
            raise HarnessError(
                ErrorCode.APPROVAL_REQUIRED,
                f"Approval record '{context.approval_id}' was not found",
                details={"run_id": context.run_id, "approval_id": context.approval_id},
            )

        if approval.run_id != context.run_id or approval.tool_name != CREATE_INCIDENT_TOOL_NAME:
            raise HarnessError(
                ErrorCode.APPROVAL_REQUIRED,
                "Approval record does not match the current run or tool",
                details={
                    "run_id": context.run_id,
                    "approval_id": approval.approval_id,
                    "approval_run_id": approval.run_id,
                    "approval_tool_name": approval.tool_name,
                },
            )

        if approval.status != ApprovalStatus.APPROVED:
            raise HarnessError(
                ErrorCode.APPROVAL_REQUIRED,
                (
                    f"Approval '{approval.approval_id}' is '{approval.status.value}'; "
                    "expected 'APPROVED' before creating an incident"
                ),
                details={
                    "run_id": context.run_id,
                    "approval_id": approval.approval_id,
                    "approval_status": approval.status.value,
                },
            )

        approved_raw = (
            approval.final_args if approval.final_args is not None else approval.proposed_args
        )
        approved_input = CreateIncidentInput.model_validate(approved_raw)
        if approved_input.model_dump(mode="json") != args.model_dump(mode="json"):
            raise HarnessError(
                ErrorCode.APPROVAL_REQUIRED,
                "create_incident payload does not match the approved incident arguments",
                details={
                    "run_id": context.run_id,
                    "approval_id": approval.approval_id,
                },
            )

        # Idempotent write keyed by the approval's deterministic idempotency_key.
        existing = await storage.get_incident_by_idempotency_key(approval.idempotency_key)
        if existing is not None:
            return _incident_to_output_dict(existing, deduplicated=True)

        candidate = IncidentRecord(
            run_id=context.run_id,
            approval_id=approval.approval_id,
            idempotency_key=approval.idempotency_key,
            title=args.title,
            description=args.description,
            severity=args.severity,
        )
        persisted = await storage.create_incident(candidate)
        deduplicated = persisted.incident_id != candidate.incident_id
        return _incident_to_output_dict(persisted, deduplicated=deduplicated)

    registry.register(
        ToolSpec(
            name=CREATE_INCIDENT_TOOL_NAME,
            description=(
                "Propose and create an operational incident ticket with title, description, "
                "and severity (SEV1, SEV2, SEV3, or SEV4). Requires explicit human approval "
                "before execution."
            ),
            input_model=CreateIncidentInput,
            output_model=CreateIncidentOutput,
            handler=_create_incident,
            category=ToolCategory.SIDE_EFFECTING,
            retryable=False,
            requires_approval=True,
        )
    )
    return registry
