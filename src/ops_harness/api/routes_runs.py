"""Run submission, status polling, listing, trace retrieval, and SSE streaming routes."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Request, status
from fastapi.responses import StreamingResponse

from ops_harness.api.deps import ContainerDep
from ops_harness.api.schemas import (
    CreateRunRequest,
    CreateRunResponse,
    RunConfigOverride,
    RunListResponse,
    RunResponse,
    TraceListResponse,
)
from ops_harness.config import Settings
from ops_harness.domain.enums import (
    PAUSED_RUN_STATUSES,
    TERMINAL_RUN_STATUSES,
    JobStatus,
    JobType,
    RunStatus,
    TraceEventType,
)
from ops_harness.domain.errors import NotFoundError
from ops_harness.domain.models import JobRecord, RunConfig, RunRecord, TraceEvent
from ops_harness.observability.logging import bind_log_context

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/runs", tags=["runs"])

SSE_MIN_POLL_INTERVAL_MS = 25
SSE_MAX_POLL_INTERVAL_MS = 2000
SSE_MIN_MAX_SECONDS = 0.05
SSE_MAX_MAX_SECONDS = 600.0
SSE_KEEPALIVE_INTERVAL_SECONDS = 15.0

_CLOSING_TRACE_EVENTS: dict[RunStatus, frozenset[TraceEventType]] = {
    RunStatus.WAITING_APPROVAL: frozenset({TraceEventType.APPROVAL_REQUESTED}),
    RunStatus.WAITING_INPUT: frozenset({TraceEventType.INPUT_REQUESTED}),
    RunStatus.COMPLETED: frozenset({TraceEventType.RUN_COMPLETED}),
    RunStatus.FAILED: frozenset({TraceEventType.RUN_FAILED}),
    RunStatus.TIMED_OUT: frozenset({TraceEventType.RUN_FAILED}),
    RunStatus.MAX_STEPS_EXCEEDED: frozenset({TraceEventType.RUN_FAILED}),
    RunStatus.CANCELLED: frozenset({TraceEventType.RUN_CANCELLED}),
}


def _format_sse(
    event: str,
    data: dict[str, Any],
    *,
    event_id: int | str | None = None,
) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"


def _parse_last_event_id(raw: str | None) -> int:
    if raw is None:
        return 0
    stripped = raw.strip()
    if not stripped:
        return 0
    try:
        parsed = int(stripped)
    except ValueError:
        return 0
    return max(0, parsed)


def _format_trace_events(
    events: Sequence[TraceEvent],
    *,
    last_seq: int,
    last_event_type: TraceEventType | None,
) -> tuple[list[str], int, TraceEventType | None]:
    frames: list[str] = []
    for event in events:
        if event.seq > last_seq:
            frames.append(
                _format_sse(
                    "trace_event",
                    event.model_dump(mode="json"),
                    event_id=event.seq,
                )
            )
            last_seq = event.seq
            last_event_type = event.event_type
    return frames, last_seq, last_event_type


def _run_status_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": payload.get("status"),
        "step_count": payload.get("step_count"),
        "latest_reasoning": payload.get("latest_reasoning"),
        "pending_approval_id": payload.get("pending_approval_id"),
        "pending_approval": payload.get("pending_approval"),
        "pending_question": payload.get("pending_question"),
        "final_response": payload.get("final_response"),
        "error": payload.get("error"),
        "usage": payload.get("usage"),
    }


def _resolve_run_config(settings: Settings, override: RunConfigOverride | None) -> RunConfig:
    req_steps = override.max_steps if override and override.max_steps is not None else None
    req_duration = (
        override.max_duration_seconds
        if override and override.max_duration_seconds is not None
        else None
    )
    req_timeout = (
        override.tool_timeout_seconds
        if override and override.tool_timeout_seconds is not None
        else None
    )

    max_steps = min(
        req_steps if req_steps is not None else settings.default_max_steps,
        settings.hard_max_steps,
    )
    max_duration = min(
        req_duration if req_duration is not None else settings.default_max_duration_seconds,
        settings.hard_max_duration_seconds,
    )
    tool_timeout = min(
        req_timeout if req_timeout is not None else settings.default_tool_timeout_seconds,
        settings.hard_tool_timeout_seconds,
    )
    return RunConfig(
        max_steps=max_steps,
        max_duration_seconds=max_duration,
        tool_timeout_seconds=tool_timeout,
    )


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=CreateRunResponse,
)
async def create_run(body: CreateRunRequest, container: ContainerDep) -> CreateRunResponse:
    effective_config = _resolve_run_config(container.settings, body.config)
    run = RunRecord(
        objective=body.objective,
        status=RunStatus.QUEUED,
        config=effective_config,
        debug_faults=body.debug_faults,
    )
    job = JobRecord(
        run_id=run.run_id,
        job_type=JobType.START_RUN,
        status=JobStatus.QUEUED,
        payload={"objective": run.objective, "thread_id": run.thread_id},
    )
    await container.storage.create_run(run)
    await container.storage.enqueue_job(job)

    with bind_log_context(
        component="api",
        run_id=run.run_id,
        job_id=job.job_id,
        thread_id=run.thread_id,
        step=0,
    ):
        logger.info("Run accepted and job queued", extra={"event": "run_queued"})

    return CreateRunResponse(
        run_id=run.run_id,
        job_id=job.job_id,
        thread_id=run.thread_id,
        status=run.status,
        config=run.config,
        created_at=run.created_at,
    )


@router.get("", response_model=RunListResponse)
async def list_runs(
    container: ContainerDep,
    run_status: Annotated[RunStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RunListResponse:
    records = await container.storage.list_runs(status=run_status, limit=limit)
    approval_ids = [
        record.pending_approval_id
        for record in records
        if record.pending_approval_id is not None
    ]
    approvals_by_id = await container.storage.get_approvals_by_ids(approval_ids)
    items = [
        RunResponse.from_record(
            record,
            pending_approval=(
                approvals_by_id.get(record.pending_approval_id)
                if record.pending_approval_id is not None
                else None
            ),
        )
        for record in records
    ]
    return RunListResponse(items=items, count=len(items))


@router.get("/{run_id}", response_model=RunResponse)
async def get_run(run_id: str, container: ContainerDep) -> RunResponse:
    run = await container.storage.get_run(run_id)
    if run is None:
        raise NotFoundError("Run", run_id)
    pending_approval = (
        await container.storage.get_approval(run.pending_approval_id)
        if run.pending_approval_id is not None
        else None
    )
    return RunResponse.from_record(run, pending_approval=pending_approval)


@router.get("/{run_id}/trace", response_model=TraceListResponse)
async def get_run_trace(run_id: str, container: ContainerDep) -> TraceListResponse:
    run = await container.storage.get_run(run_id)
    if run is None:
        raise NotFoundError("Run", run_id)
    events = await container.storage.list_traces(run_id)
    return TraceListResponse(run_id=run_id, events=events, count=len(events))


@router.get("/{run_id}/stream")
async def stream_run(
    run_id: str,
    request: Request,
    container: ContainerDep,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    poll_interval_ms: Annotated[int, Query()] = 200,
    max_seconds: Annotated[float, Query()] = 300.0,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """Stream incremental run status and execution trace events over Server-Sent Events (SSE)."""
    initial_run = await container.storage.get_run(run_id)
    if initial_run is None:
        raise NotFoundError("Run", run_id)

    effective_last_seq = max(after_seq, _parse_last_event_id(last_event_id))
    clamped_poll_ms = max(SSE_MIN_POLL_INTERVAL_MS, min(SSE_MAX_POLL_INTERVAL_MS, poll_interval_ms))
    poll_interval_s = clamped_poll_ms / 1000.0
    clamped_max_seconds = max(SSE_MIN_MAX_SECONDS, min(SSE_MAX_MAX_SECONDS, max_seconds))

    async def _event_stream() -> AsyncIterator[str]:
        last_seq = effective_last_seq
        last_trace_event_type: TraceEventType | None = None
        last_status_snapshot: dict[str, Any] | None = None
        last_status_value = initial_run.status.value
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + clamped_max_seconds
        last_emit_at = started_at
        settle_deadline: float | None = None
        checked_full_traces_for_settle = False
        first_iteration = True

        while True:
            if not first_iteration and await request.is_disconnected():
                return

            current_run = await container.storage.get_run(run_id)
            if current_run is None:
                yield _format_sse(
                    "stream_end",
                    {
                        "run_id": run_id,
                        "status": last_status_value,
                        "reason": "terminal",
                        "last_seq": last_seq,
                    },
                )
                return

            last_status_value = current_run.status.value
            pending_approval = (
                await container.storage.get_approval(current_run.pending_approval_id)
                if current_run.pending_approval_id is not None
                else None
            )
            run_payload = RunResponse.from_record(
                current_run,
                pending_approval=pending_approval,
            ).model_dump(mode="json")
            status_snapshot = _run_status_snapshot(run_payload)
            new_traces = await container.storage.list_traces(run_id, after_seq=last_seq)
            trace_frames, last_seq, last_trace_event_type = _format_trace_events(
                new_traces,
                last_seq=last_seq,
                last_event_type=last_trace_event_type,
            )

            emitted = False
            if first_iteration:
                yield _format_sse("run_status", run_payload)
                last_status_snapshot = status_snapshot
                emitted = True
                for frame in trace_frames:
                    yield frame
                first_iteration = False
            else:
                for frame in trace_frames:
                    yield frame
                    emitted = True
                if status_snapshot != last_status_snapshot:
                    yield _format_sse("run_status", run_payload)
                    last_status_snapshot = status_snapshot
                    emitted = True

            now = loop.time()
            if emitted:
                last_emit_at = now

            stop_reason: str | None = None
            if current_run.status in PAUSED_RUN_STATUSES:
                stop_reason = "paused"
            elif current_run.status in TERMINAL_RUN_STATUSES:
                stop_reason = "terminal"

            if stop_reason is not None:
                expected_closing = _CLOSING_TRACE_EVENTS.get(current_run.status, frozenset())
                settled = last_trace_event_type in expected_closing
                if not settled and not checked_full_traces_for_settle:
                    checked_full_traces_for_settle = True
                    all_traces = await container.storage.list_traces(run_id)
                    missed_frames, last_seq, last_trace_event_type = _format_trace_events(
                        all_traces,
                        last_seq=last_seq,
                        last_event_type=last_trace_event_type,
                    )
                    for frame in missed_frames:
                        yield frame
                        last_emit_at = loop.time()
                    if all_traces:
                        last_trace_event_type = all_traces[-1].event_type
                        settled = last_trace_event_type in expected_closing

                if settled or (settle_deadline is not None and now >= settle_deadline):
                    yield _format_sse(
                        "stream_end",
                        {
                            "run_id": run_id,
                            "status": current_run.status.value,
                            "reason": stop_reason,
                            "last_seq": last_seq,
                        },
                    )
                    return

                if settle_deadline is None:
                    settle_deadline = min(deadline, now + max(poll_interval_s * 3, 0.25))
                sleep_for = min(poll_interval_s, 0.025, max(0.0, settle_deadline - now))
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                continue

            settle_deadline = None
            checked_full_traces_for_settle = False

            if now >= deadline:
                yield _format_sse(
                    "stream_end",
                    {
                        "run_id": run_id,
                        "status": current_run.status.value,
                        "reason": "timeout",
                        "last_seq": last_seq,
                    },
                )
                return

            if now - last_emit_at >= SSE_KEEPALIVE_INTERVAL_SECONDS:
                yield ": keepalive\n\n"
                last_emit_at = now

            sleep_for = min(poll_interval_s, max(0.0, deadline - now))
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
