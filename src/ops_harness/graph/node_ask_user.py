"""LangGraph ask_user_gate interrupt node with idempotent pre-interrupt persistence."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from ops_harness.domain.enums import ACTIVE_RUN_STATUSES, RunStatus, TraceEventType
from ops_harness.domain.models import PendingQuestion, RunUsage, add_usage
from ops_harness.graph.state import AgentGraphState
from ops_harness.observability.logging import bind_log_context
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.ask_user_tool import (
    ASK_USER_TOOL_NAME,
    AskUserInput,
    AskUserOutput,
)

logger = logging.getLogger(__name__)


def _extract_resume_fields(
    resume_value: Any,
    *,
    default_job_id: str | None,
) -> tuple[str, str | None, str | None, str | None]:
    if isinstance(resume_value, dict):
        message = str(resume_value.get("message") or "").strip()
        resume_job_id = str(resume_value.get("job_id") or default_job_id or "") or None
        started_at = (
            str(resume_value["started_at"]) if resume_value.get("started_at") is not None else None
        )
        deadline_at = (
            str(resume_value["deadline_at"])
            if resume_value.get("deadline_at") is not None
            else None
        )
        return message, resume_job_id, started_at, deadline_at
    return str(resume_value).strip(), default_job_id, None, None


class AskUserGateNode:
    """Handles ask_user tool calls using native LangGraph interrupt() and Command(resume=...)."""

    def __init__(
        self,
        *,
        storage: StorageBundle,
        trace_recorder: ExecutionTraceRecorder,
    ) -> None:
        self._storage = storage
        self._trace_recorder = trace_recorder

    async def ask_user_gate(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Validate ask_user, persist pending_question idempotently, interrupt, and resume."""
        del config
        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        step = int(state.get("step_count", 0))

        pending = list(state.get("pending_tool_calls") or [])
        ask_index = next(
            (idx for idx, call in enumerate(pending) if call.get("name") == ASK_USER_TOOL_NAME),
            None,
        )
        if ask_index is None:
            return {"status": RunStatus.RUNNING.value}

        call = pending[ask_index]
        remaining_calls = pending[:ask_index] + pending[ask_index + 1 :]
        tool_call_id = str(call.get("id") or "")
        effective_call_id = tool_call_id or f"ask_step_{step}"
        raw_args = call.get("args", {})

        with bind_log_context(
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=step,
        ):
            existing_run = await self._storage.get_run(run_id)
            if existing_run is not None and existing_run.status == RunStatus.CANCELLED:
                return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

            validated_input = AskUserInput.model_validate(raw_args)
            pending_question = PendingQuestion(
                question=validated_input.question,
                context=validated_input.context,
                suggested_options=list(validated_input.suggested_options),
                tool_call_id=effective_call_id,
            )

            # Durable idempotent pre-interrupt persistence (safe across resume & crash replay)
            prior_traces = await self._storage.list_traces(run_id)
            already_persisted = any(
                ev.event_type == TraceEventType.INPUT_REQUESTED
                and ev.job_id == job_id
                and (ev.output_payload or {}).get("tool_call_id") == effective_call_id
                for ev in prior_traces
            ) or (
                existing_run is not None
                and existing_run.pending_question is not None
                and existing_run.pending_question.tool_call_id == effective_call_id
            )
            if not already_persisted:
                turn_reasoning = state.get("turn_reasoning")
                usage_model = RunUsage.model_validate(state.get("usage") or {})
                paused_run = await self._storage.update_run_if_status(
                    run_id,
                    expected_statuses=ACTIVE_RUN_STATUSES,
                    status=RunStatus.WAITING_INPUT,
                    pending_question=pending_question,
                    latest_reasoning=turn_reasoning or state.get("latest_reasoning"),
                    step_count=step,
                    usage=usage_model,
                )
                if paused_run is None:
                    return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}
                await self._trace_recorder.record(
                    run_id=run_id,
                    job_id=job_id,
                    step=step,
                    event_type=TraceEventType.INPUT_REQUESTED,
                    reasoning=turn_reasoning,
                    tool_name=ASK_USER_TOOL_NAME,
                    input_payload=validated_input.model_dump(mode="json"),
                    output_payload=pending_question.model_dump(mode="json"),
                )
                logger.info(
                    "Run paused waiting for operator clarification",
                    extra={
                        "event": "input_requested",
                        "tool_call_id": effective_call_id,
                    },
                )

            resume_value = interrupt(
                {
                    "type": "ask_user",
                    "run_id": run_id,
                    "tool_call_id": effective_call_id,
                    "question": validated_input.question,
                    "context": validated_input.context,
                    "suggested_options": list(validated_input.suggested_options),
                }
            )

        answer_text, resume_job_id, resume_started_at, resume_deadline_at = _extract_resume_fields(
            resume_value,
            default_job_id=job_id,
        )
        with bind_log_context(
            run_id=run_id,
            job_id=resume_job_id,
            thread_id=thread_id,
            step=step,
        ):
            latest_run = await self._storage.get_run(run_id)
            if latest_run is not None and latest_run.status == RunStatus.CANCELLED:
                return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

            output_dict = AskUserOutput.model_validate(
                {
                    "question": validated_input.question,
                    "answer": answer_text,
                    "context": validated_input.context,
                    "suggested_options": list(validated_input.suggested_options),
                }
            ).model_dump(mode="json")

            resumed_run = await self._storage.update_run_if_status(
                run_id,
                expected_statuses=ACTIVE_RUN_STATUSES,
                status=RunStatus.RUNNING,
                pending_question=None,
            )
            if resumed_run is None:
                return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

            post_traces = await self._storage.list_traces(run_id)
            already_received = any(
                ev.event_type == TraceEventType.INPUT_RECEIVED
                and ev.job_id == resume_job_id
                and (ev.input_payload or {}).get("tool_call_id") == effective_call_id
                for ev in post_traces
            )
            if not already_received:
                await self._trace_recorder.record(
                    run_id=run_id,
                    job_id=resume_job_id,
                    step=step,
                    event_type=TraceEventType.INPUT_RECEIVED,
                    tool_name=ASK_USER_TOOL_NAME,
                    input_payload={
                        "question": validated_input.question,
                        "tool_call_id": effective_call_id,
                    },
                    output_payload=output_dict,
                )
                logger.info(
                    "Received operator clarification and resumed run",
                    extra={
                        "event": "input_received",
                        "tool_call_id": effective_call_id,
                    },
                )

            update: dict[str, Any] = {
                "messages": [
                    ToolMessage(
                        content=json.dumps(output_dict, sort_keys=True),
                        tool_call_id=tool_call_id,
                        name=ASK_USER_TOOL_NAME,
                    )
                ],
                "pending_tool_calls": remaining_calls,
                "status": RunStatus.RUNNING.value,
                "usage": add_usage(state.get("usage"), tool_calls=1),
            }
            if resume_job_id is not None:
                update["job_id"] = resume_job_id
            if resume_started_at is not None:
                update["started_at"] = resume_started_at
            if resume_deadline_at is not None:
                update["deadline_at"] = resume_deadline_at
            return update
