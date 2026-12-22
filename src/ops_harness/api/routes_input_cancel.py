"""Operator input (clarification resume & follow-up turn) and run cancellation routes."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Body, status

from ops_harness.api.deps import ContainerDep
from ops_harness.api.schemas import (
    CancelRunRequest,
    CancelRunResponse,
    SubmitInputRequest,
    SubmitInputResponse,
)
from ops_harness.domain.enums import (
    ACTIVE_RUN_STATUSES,
    JobStatus,
    JobType,
    RunStatus,
    TraceEventType,
)
from ops_harness.domain.errors import (
    ErrorCode,
    ErrorDetail,
    InvalidStateTransitionError,
    NotFoundError,
)
from ops_harness.domain.models import JobRecord
from ops_harness.observability.logging import bind_log_context

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/runs", tags=["runs"])

CANCELLABLE_RUN_STATUSES: set[RunStatus] = set(ACTIVE_RUN_STATUSES)


@router.post(
    "/{run_id}/input",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=SubmitInputResponse,
)
async def submit_run_input(
    run_id: str,
    body: SubmitInputRequest,
    container: ContainerDep,
) -> SubmitInputResponse:
    """Resume a WAITING_INPUT run or enqueue a follow-up turn on a COMPLETED run."""
    run = await container.storage.get_run(run_id)
    if run is None:
        raise NotFoundError("Run", run_id)

    if run.status == RunStatus.WAITING_INPUT:
        expected_status = RunStatus.WAITING_INPUT
        job_type = JobType.RESUME_INPUT
        extra_updates: dict[str, object] = {}
    elif run.status == RunStatus.COMPLETED:
        expected_status = RunStatus.COMPLETED
        job_type = JobType.CONTINUE_RUN
        extra_updates = {"completed_at": None}
    else:
        raise InvalidStateTransitionError(
            f"Cannot submit input for run '{run_id}' while in status '{run.status.value}'",
            details={
                "run_id": run_id,
                "current_status": run.status.value,
                "allowed_statuses": [
                    RunStatus.WAITING_INPUT.value,
                    RunStatus.COMPLETED.value,
                ],
            },
        )

    updated_run = await container.storage.update_run_if_status(
        run.run_id,
        expected_statuses=(expected_status,),
        status=RunStatus.QUEUED,
        **extra_updates,
    )
    if updated_run is None:
        latest = await container.storage.get_run(run_id)
        current_state = latest.status.value if latest is not None else "UNKNOWN"
        raise InvalidStateTransitionError(
            f"Cannot submit input for run '{run_id}' while in status '{current_state}'",
            details={
                "run_id": run_id,
                "current_status": current_state,
                "allowed_statuses": [
                    RunStatus.WAITING_INPUT.value,
                    RunStatus.COMPLETED.value,
                ],
            },
        )

    job_payload: dict[str, object] = {"message": body.message, "thread_id": run.thread_id}
    if (
        job_type == JobType.RESUME_INPUT
        and run.pending_question is not None
        and run.pending_question.tool_call_id is not None
    ):
        job_payload["tool_call_id"] = run.pending_question.tool_call_id

    job = JobRecord(
        run_id=run.run_id,
        job_type=job_type,
        status=JobStatus.QUEUED,
        payload=job_payload,
    )
    await container.storage.enqueue_job(job)

    with bind_log_context(
        component="api",
        run_id=run.run_id,
        job_id=job.job_id,
        thread_id=run.thread_id,
        step=updated_run.step_count,
    ):
        logger.info(
            "Operator input accepted and job queued",
            extra={"event": "input_queued", "job_type": job_type.value},
        )

    return SubmitInputResponse(
        run_id=run.run_id,
        job_id=job.job_id,
        thread_id=run.thread_id,
        job_type=job_type,
        status=updated_run.status,
        created_at=job.created_at,
    )


@router.post(
    "/{run_id}/cancel",
    status_code=status.HTTP_200_OK,
    response_model=CancelRunResponse,
)
async def cancel_run(
    run_id: str,
    container: ContainerDep,
    body: Annotated[CancelRunRequest | None, Body()] = None,
) -> CancelRunResponse:
    """Cancel a queued, running, or paused run along with its pending jobs and approvals."""
    run = await container.storage.get_run(run_id)
    if run is None:
        raise NotFoundError("Run", run_id)

    if run.status not in CANCELLABLE_RUN_STATUSES:
        raise InvalidStateTransitionError(
            f"Cannot cancel run '{run_id}' while in status '{run.status.value}'",
            details={
                "run_id": run_id,
                "current_status": run.status.value,
                "allowed_statuses": sorted(s.value for s in CANCELLABLE_RUN_STATUSES),
            },
        )

    reason = body.reason if body is not None else None
    error_detail = ErrorDetail(
        code=ErrorCode.RUN_CANCELLED,
        message=reason or "Run cancelled by operator",
    )

    cancel_result = await container.storage.cancel_run(
        run.run_id,
        error=error_detail,
        allowed_statuses=CANCELLABLE_RUN_STATUSES,
    )
    if cancel_result is None:
        latest = await container.storage.get_run(run_id)
        current_state = latest.status.value if latest is not None else "UNKNOWN"
        raise InvalidStateTransitionError(
            f"Cannot cancel run '{run_id}' while in status '{current_state}'",
            details={
                "run_id": run_id,
                "current_status": current_state,
                "allowed_statuses": sorted(s.value for s in CANCELLABLE_RUN_STATUSES),
            },
        )
    cancelled_run, previous_status = cancel_result
    persisted_error = cancelled_run.error or error_detail

    cancelled_jobs = await container.storage.cancel_jobs_for_run(run.run_id)
    cancelled_approvals = await container.storage.cancel_pending_approvals_for_run(run.run_id)

    await container.trace_recorder.record(
        run_id=run.run_id,
        step=cancelled_run.step_count,
        event_type=TraceEventType.RUN_CANCELLED,
        input_payload={
            "previous_status": previous_status.value,
            "reason": reason,
        },
        output_payload={
            "cancelled_jobs": cancelled_jobs,
            "cancelled_approvals": cancelled_approvals,
        },
        error=persisted_error,
    )

    with bind_log_context(
        component="api",
        run_id=run.run_id,
        thread_id=run.thread_id,
        step=cancelled_run.step_count,
    ):
        logger.info(
            "Run cancelled by operator",
            extra={
                "event": "run_cancelled",
                "previous_status": previous_status.value,
                "cancelled_jobs": cancelled_jobs,
                "cancelled_approvals": cancelled_approvals,
            },
        )

    return CancelRunResponse(
        run_id=cancelled_run.run_id,
        thread_id=cancelled_run.thread_id,
        status=cancelled_run.status,
        previous_status=previous_status,
        cancelled_jobs=cancelled_jobs,
        cancelled_approvals=cancelled_approvals,
        error=cancelled_run.error,
        completed_at=cancelled_run.completed_at,
    )
