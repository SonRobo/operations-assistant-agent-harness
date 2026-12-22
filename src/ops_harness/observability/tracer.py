"""Execution trace recorder persisting ordered (run_id, seq) audit events."""

from __future__ import annotations

from typing import Any

from ops_harness.domain.enums import TraceEventType
from ops_harness.domain.errors import ErrorDetail
from ops_harness.domain.models import TraceEvent
from ops_harness.storage.protocol import StorageBundle


class ExecutionTraceRecorder:
    """Appends monotonically ordered TraceEvent entries for a run."""

    def __init__(self, storage: StorageBundle) -> None:
        self._storage = storage

    async def record(
        self,
        *,
        run_id: str,
        event_type: TraceEventType,
        job_id: str | None = None,
        step: int = 0,
        duration_ms: float | None = None,
        reasoning: str | None = None,
        tool_name: str | None = None,
        input_payload: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
        attempt: int | None = None,
        usage: dict[str, int] | None = None,
        error: ErrorDetail | None = None,
    ) -> TraceEvent:
        seq = await self._storage.next_trace_seq(run_id)
        event = TraceEvent(
            run_id=run_id,
            job_id=job_id,
            seq=seq,
            step=step,
            event_type=event_type,
            duration_ms=duration_ms,
            reasoning=reasoning,
            tool_name=tool_name,
            input_payload=input_payload,
            output_payload=output_payload,
            attempt=attempt,
            usage=usage,
            error=error,
        )
        return await self._storage.append_trace(event)
