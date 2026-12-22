"""Human-in-the-loop approval submission endpoint for gated incident creation."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from ops_harness.api.deps import ContainerDep
from ops_harness.api.schemas import ApprovalDecisionResponse, SubmitApprovalRequest
from ops_harness.domain.enums import ApprovalDecision, ApprovalStatus, JobStatus, JobType, RunStatus
from ops_harness.domain.errors import InvalidStateTransitionError, NotFoundError
from ops_harness.domain.models import JobRecord
from ops_harness.observability.logging import bind_log_context
from ops_harness.tools.incident_tool import CreateIncidentInput

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/runs", tags=["approvals"])


@router.post(
    "/{run_id}/approval",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ApprovalDecisionResponse,
)
async def submit_approval(
    run_id: str,
    body: SubmitApprovalRequest,
    container: ContainerDep,
) -> ApprovalDecisionResponse:
    """Approve, reject, or edit a pending create_incident request and enqueue resume."""
    run = await container.storage.get_run(run_id)
    if run is None:
        raise NotFoundError("Run", run_id)

    if run.status != RunStatus.WAITING_APPROVAL or run.pending_approval_id is None:
        raise InvalidStateTransitionError(
            (
                f"Run '{run_id}' is in status '{run.status.value}' "
                "and is not awaiting approval"
            ),
            details={
                "run_id": run_id,
                "current_status": run.status.value,
                "expected_status": RunStatus.WAITING_APPROVAL.value,
            },
        )

    approval = await container.storage.get_approval(run.pending_approval_id)
    if approval is None:
        raise NotFoundError("Approval", run.pending_approval_id)

    if approval.status != ApprovalStatus.PENDING:
        raise InvalidStateTransitionError(
            (
                f"Approval '{approval.approval_id}' has already been decided "
                f"(status='{approval.status.value}')"
            ),
            details={
                "run_id": run_id,
                "approval_id": approval.approval_id,
                "approval_status": approval.status.value,
            },
        )

    # Validate final merged incident args BEFORE transitioning run state so invalid
    # 422 edit payloads leave the run intact in WAITING_APPROVAL for retry.
    final_args: dict[str, Any] | None = None
    edited_args_payload: dict[str, Any] | None = None
    if body.decision == ApprovalDecision.EDIT:
        merged_candidate = {**approval.proposed_args, **(body.edited_args or {})}
        try:
            validated_final = CreateIncidentInput.model_validate(merged_candidate)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
        final_args = validated_final.model_dump(mode="json")
        edited_args_payload = {
            key: final_args[key] for key in (body.edited_args or {}) if key in final_args
        }
    elif body.decision == ApprovalDecision.APPROVE:
        final_args = dict(approval.proposed_args)

    # Atomically claim the WAITING_APPROVAL -> QUEUED transition to block concurrent replays.
    updated_run = await container.storage.update_run_if_status(
        run_id,
        expected_statuses=[RunStatus.WAITING_APPROVAL],
        status=RunStatus.QUEUED,
    )
    if updated_run is None:
        latest_run = await container.storage.get_run(run_id)
        current_status = latest_run.status.value if latest_run is not None else "UNKNOWN"
        raise InvalidStateTransitionError(
            (
                f"Run '{run_id}' is no longer awaiting approval "
                f"(status='{current_status}')"
            ),
            details={
                "run_id": run_id,
                "current_status": current_status,
                "expected_status": RunStatus.WAITING_APPROVAL.value,
            },
        )

    job = JobRecord(
        run_id=run.run_id,
        job_type=JobType.RESUME_APPROVAL,
        status=JobStatus.QUEUED,
        payload={
            "thread_id": run.thread_id,
            "approval_id": approval.approval_id,
            "decision": body.decision.value,
            "reviewer": body.reviewer,
            "note": body.note,
            "edited_args": edited_args_payload,
        },
    )
    await container.storage.enqueue_job(job)

    with bind_log_context(
        component="api",
        run_id=run.run_id,
        job_id=job.job_id,
        thread_id=run.thread_id,
        step=run.step_count,
    ):
        logger.info(
            "Approval decision accepted and resume job queued",
            extra={
                "event": "approval_queued",
                "approval_id": approval.approval_id,
                "decision": body.decision.value,
            },
        )

    return ApprovalDecisionResponse(
        run_id=run.run_id,
        job_id=job.job_id,
        approval_id=approval.approval_id,
        decision=body.decision,
        status=updated_run.status,
        final_args=final_args,
    )
