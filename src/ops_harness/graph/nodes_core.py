"""Core LangGraph nodes for the Operations Assistant harness."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from ops_harness.config import Settings
from ops_harness.domain.enums import TERMINAL_RUN_STATUS_VALUES, RunStatus, TraceEventType
from ops_harness.domain.errors import ErrorCode, ErrorDetail, format_validation_errors
from ops_harness.domain.models import FaultRule, add_usage, utc_now
from ops_harness.graph.state import AgentGraphState
from ops_harness.llm.base import (
    ModelAdapter,
    ModelResponse,
    ToolCallSpec,
    extract_reasoning_and_answer,
    trim_messages_to_token_budget,
)
from ops_harness.observability.logging import bind_log_context
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.ask_user_tool import ASK_USER_TOOL_NAME
from ops_harness.tools.registry import (
    ToolCategory,
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Ops Assistant, a friendly, calm, and knowledgeable SRE teammate helping engineers "
    "check service health, look up internal runbooks and SEV1-SEV4 severity policies, triage "
    "unclear alerts, and prepare incident escalations via create_incident (which always requires "
    "human approval). "
    "Use get_service_status to inspect live service telemetry, search_knowledge_base to consult "
    "internal runbooks and policies, and ask_user when a request is ambiguous or missing a target "
    "service or key context before drawing conclusions. "
    "Tone and style for user-facing replies: "
    "- Speak naturally like a helpful teammate — warm, clear, concise, and easy to scan. "
    "- Always lead with a direct, plain-English bottom-line answer (for example, reassuring the "
    "user when everything is healthy or planned maintenance, or stating the root cause clearly "
    "during an outage) before sharing supporting metrics, recent deployments, or runbook steps. "
    "- Translate numbers into practical context (what changed, why it matters, and recommended "
    "next steps) instead of dumping raw telemetry. "
    "- Avoid exposing internal tool or schema names (like get_service_status, "
    "search_knowledge_base, ask_user, or create_incident) in casual chat prose unless the user "
    "specifically asks about tools; say 'I checked live status', 'our runbook recommends', or "
    "'I've drafted an incident ticket for your approval' instead. "
    "- When asking clarifying questions via ask_user, phrase them warmly and offer short, "
    "practical choices a human engineer would naturally pick. "
    "- Stay strictly grounded in observed tool results and never invent metrics, tickets, or "
    "completed actions. "
    "- If search_knowledge_base returns zero hits or lacks a requested procedure or policy, "
    "state clearly that the information is not in the internal knowledge base and never "
    "fabricate runbooks, policies, or incidents. "
    "Briefly note your concise operational rationale inside <analysis>...</analysis> tags before "
    "calling tools or writing your reply. "
    "Always include a brief <analysis> rationale when proposing create_incident explaining the "
    "observed evidence and severity justification. "
    "Only call create_incident when the user asks to escalate or open an incident, or when a "
    "confirmed SEV1/SEV2 outage clearly warrants escalation; if the user only asked for a status "
    "check or diagnostics on a healthy, degraded, or planned-maintenance service, summarize your "
    "findings clearly and offer to open a ticket if they want one. "
    "If a human reviewer rejects create_incident, acknowledge their decision naturally and do "
    "not re-invoke it unless explicitly instructed."
)


class CoreGraphNodes:
    """Implements guardrail, LLM reasoning, and read-only tool execution nodes for StateGraph."""

    def __init__(
        self,
        *,
        settings: Settings,
        model_adapter: ModelAdapter,
        trace_recorder: ExecutionTraceRecorder,
        tool_executor: ToolExecutor | None = None,
        tools: Sequence[Any] = (),
        storage: StorageBundle | None = None,
    ) -> None:
        self._settings = settings
        self._model_adapter = model_adapter
        self._trace_recorder = trace_recorder
        self._tool_executor = tool_executor
        self._tools = list(tools)
        self._storage = storage

    async def _check_run_cancelled(self, run_id: str) -> ErrorDetail | None:
        if self._storage is not None:
            persisted = await self._storage.get_run(run_id)
            if persisted is not None and persisted.status == RunStatus.CANCELLED:
                return persisted.error or ErrorDetail(
                    code=ErrorCode.RUN_CANCELLED,
                    message="Run was cancelled before the next step.",
                )
        return None

    async def _record_limit_reached(
        self,
        *,
        run_id: str,
        job_id: str | None,
        step: int,
        limit: str,
        status: RunStatus,
        error: ErrorDetail,
        log_message: str,
        tool_name: str | None = None,
        input_payload: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        extra_output: dict[str, Any] | None = None,
        extra_log: dict[str, Any] | None = None,
    ) -> None:
        output_payload: dict[str, Any] = {
            "limit": limit,
            "status": status.value,
        }
        if extra_output:
            output_payload.update(extra_output)
        await self._trace_recorder.record(
            run_id=run_id,
            job_id=job_id,
            step=step,
            event_type=TraceEventType.LIMIT_REACHED,
            tool_name=tool_name,
            input_payload=input_payload,
            output_payload=output_payload,
            duration_ms=duration_ms,
            error=error,
        )
        log_extra: dict[str, Any] = {"event": "limit_reached", "limit": limit}
        if tool_name is not None:
            log_extra["tool_name"] = tool_name
        if extra_log:
            log_extra.update(extra_log)
        logger.warning(log_message, extra=log_extra)

    def _check_doom_loop(
        self,
        *,
        tool_calls: Sequence[ToolCallSpec],
        prior_history: Sequence[str],
        registry: ToolRegistry | None,
    ) -> tuple[list[str], tuple[str, dict[str, Any], int, int] | None]:
        updated_history = list(prior_history)
        threshold = self._settings.doom_loop_threshold
        for tc in tool_calls:
            canonical_args, signature = _normalize_tool_call_signature(
                tc.name,
                tc.args,
                registry,
            )
            updated_history.append(signature)
            occurrences = updated_history.count(signature)
            if occurrences >= threshold:
                return updated_history, (tc.name, canonical_args, occurrences, threshold)
        return updated_history, None

    async def check_limits(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Enforce cancellation, wall-clock duration, and step limits before each LLM turn."""
        del config
        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        step_count = int(state.get("step_count", 0))
        max_steps = int(state.get("max_steps", self._settings.default_max_steps))

        with bind_log_context(
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=step_count,
        ):
            cancel_error = await self._check_run_cancelled(run_id)
            if cancel_error is not None:
                return {
                    "status": RunStatus.CANCELLED.value,
                    "error": cancel_error.model_dump(mode="json"),
                    "pending_tool_calls": [],
                }

            deadline_raw = state.get("deadline_at")
            if deadline_raw:
                deadline = datetime.fromisoformat(deadline_raw)
                now = utc_now()
                if now >= deadline:
                    started_raw = state.get("started_at")
                    elapsed_seconds = (
                        round((now - datetime.fromisoformat(started_raw)).total_seconds(), 3)
                        if started_raw
                        else None
                    )
                    timeout_error = ErrorDetail(
                        code=ErrorCode.TIMED_OUT,
                        message="Run exceeded maximum allowed wall-clock duration.",
                        details={
                            "limit": "max_duration_seconds",
                            "deadline_at": deadline_raw,
                            "elapsed_seconds": elapsed_seconds,
                            "step_count": step_count,
                        },
                    )
                    await self._record_limit_reached(
                        run_id=run_id,
                        job_id=job_id,
                        step=step_count,
                        limit="max_duration_seconds",
                        status=RunStatus.TIMED_OUT,
                        error=timeout_error,
                        log_message="Run exceeded wall-clock duration limit",
                    )
                    return {
                        "status": RunStatus.TIMED_OUT.value,
                        "error": timeout_error.model_dump(mode="json"),
                        "pending_tool_calls": [],
                    }

            if step_count >= max_steps:
                step_error = ErrorDetail(
                    code=ErrorCode.MAX_STEPS_EXCEEDED,
                    message=f"Run reached maximum allowed steps ({max_steps}).",
                    details={
                        "limit": "max_steps",
                        "step_count": step_count,
                        "max_steps": max_steps,
                    },
                )
                step_meta = {"step_count": step_count, "max_steps": max_steps}
                await self._record_limit_reached(
                    run_id=run_id,
                    job_id=job_id,
                    step=step_count,
                    limit="max_steps",
                    status=RunStatus.MAX_STEPS_EXCEEDED,
                    error=step_error,
                    log_message="Run reached max_steps limit",
                    extra_output=step_meta,
                    extra_log=step_meta,
                )
                return {
                    "status": RunStatus.MAX_STEPS_EXCEEDED.value,
                    "error": step_error.model_dump(mode="json"),
                    "pending_tool_calls": [],
                }

        return {"status": RunStatus.RUNNING.value}

    def route_after_limits(self, state: AgentGraphState) -> str:
        """Stop immediately when check_limits sets a terminal status; otherwise call the LLM."""
        if state.get("status") in TERMINAL_RUN_STATUS_VALUES:
            return "end"
        return "call_llm"

    async def call_llm(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Invoke the configured ModelAdapter, extract reasoning, and record trace metrics."""
        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        next_step = state.get("step_count", 0) + 1
        callbacks = _extract_callbacks(config)

        llm_timeout = self._settings.llm_timeout_seconds
        deadline_raw = state.get("deadline_at")
        raw_messages = list(state.get("messages", []))
        trim_result = trim_messages_to_token_budget(
            raw_messages,
            self._settings.max_context_tokens,
        )
        prompt_messages = trim_result.messages
        max_attempts = 1 + self._settings.llm_max_retries

        with bind_log_context(
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=next_step,
        ):
            if trim_result.trimmed:
                logger.info(
                    "Trimmed older conversation turns to fit MAX_CONTEXT_TOKENS budget",
                    extra={
                        "event": "context_window_trimmed",
                        "dropped_messages": trim_result.dropped_count,
                        "kept_messages": len(prompt_messages),
                        "estimated_context_tokens": trim_result.estimated_tokens,
                        "max_context_tokens": self._settings.max_context_tokens,
                    },
                )

            started = time.perf_counter()
            response: ModelResponse | None = None
            llm_attempts = 0
            for attempt in range(1, max_attempts + 1):
                llm_attempts = attempt
                if attempt > 1:
                    cancel_error = await self._check_run_cancelled(run_id)
                    if cancel_error is not None:
                        return {
                            "status": RunStatus.CANCELLED.value,
                            "error": cancel_error.model_dump(mode="json"),
                            "pending_tool_calls": [],
                        }

                effective_llm_timeout = llm_timeout
                timeout_limit_name = "llm_timeout_seconds"
                if deadline_raw:
                    remaining = (datetime.fromisoformat(deadline_raw) - utc_now()).total_seconds()
                    if remaining <= 0:
                        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                        timeout_error = ErrorDetail(
                            code=ErrorCode.TIMED_OUT,
                            message=(
                                "Run exceeded maximum allowed wall-clock duration "
                                "before LLM retry."
                            ),
                            details={
                                "limit": "max_duration_seconds",
                                "deadline_at": deadline_raw,
                                "duration_ms": duration_ms,
                                "attempt": attempt,
                            },
                        )
                        await self._record_limit_reached(
                            run_id=run_id,
                            job_id=job_id,
                            step=state.get("step_count", 0),
                            limit="max_duration_seconds",
                            status=RunStatus.TIMED_OUT,
                            error=timeout_error,
                            log_message="Run exceeded wall-clock duration limit during LLM retry",
                            duration_ms=duration_ms,
                        )
                        return {
                            "status": RunStatus.TIMED_OUT.value,
                            "error": timeout_error.model_dump(mode="json"),
                            "pending_tool_calls": [],
                        }
                    if remaining <= llm_timeout:
                        effective_llm_timeout = max(0.001, remaining)
                        timeout_limit_name = "max_duration_seconds"

                try:
                    response = await asyncio.wait_for(
                        self._model_adapter.ainvoke(
                            prompt_messages,
                            tools=self._tools,
                            callbacks=callbacks,
                            timeout_seconds=effective_llm_timeout,
                        ),
                        timeout=effective_llm_timeout,
                    )
                    break
                except TimeoutError:
                    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    timeout_message = (
                        f"LLM call timed out after {round(effective_llm_timeout, 3)}s "
                        "(llm_timeout_seconds exceeded)."
                        if timeout_limit_name == "llm_timeout_seconds"
                        else (
                            f"Run exceeded maximum allowed wall-clock duration during LLM turn "
                            f"({round(effective_llm_timeout, 3)}s remaining)."
                        )
                    )
                    timeout_error = ErrorDetail(
                        code=ErrorCode.TIMED_OUT,
                        message=timeout_message,
                        details={
                            "limit": timeout_limit_name,
                            "timeout_seconds": round(effective_llm_timeout, 3),
                            "duration_ms": duration_ms,
                        },
                    )
                    await self._record_limit_reached(
                        run_id=run_id,
                        job_id=job_id,
                        step=state.get("step_count", 0),
                        limit=timeout_limit_name,
                        status=RunStatus.TIMED_OUT,
                        error=timeout_error,
                        log_message="LLM invocation timed out",
                        duration_ms=duration_ms,
                    )
                    return {
                        "status": RunStatus.TIMED_OUT.value,
                        "error": timeout_error.model_dump(mode="json"),
                        "pending_tool_calls": [],
                    }
                except Exception as exc:
                    if not _is_transient_llm_error(exc):
                        raise
                    status_code = _extract_exception_status_code(exc)
                    if attempt < max_attempts:
                        backoff = self._settings.llm_retry_base_delay_seconds * (
                            2 ** (attempt - 1)
                        )
                        if deadline_raw:
                            remaining = (
                                datetime.fromisoformat(deadline_raw) - utc_now()
                            ).total_seconds()
                            if remaining <= backoff:
                                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                                timeout_error = ErrorDetail(
                                    code=ErrorCode.TIMED_OUT,
                                    message=(
                                        "Run exceeded maximum allowed wall-clock duration "
                                        "while backing off transient LLM error."
                                    ),
                                    details={
                                        "limit": "max_duration_seconds",
                                        "deadline_at": deadline_raw,
                                        "duration_ms": duration_ms,
                                        "attempt": attempt,
                                        "status_code": status_code,
                                    },
                                )
                                await self._record_limit_reached(
                                    run_id=run_id,
                                    job_id=job_id,
                                    step=state.get("step_count", 0),
                                    limit="max_duration_seconds",
                                    status=RunStatus.TIMED_OUT,
                                    error=timeout_error,
                                    log_message="Run timed out during transient LLM retry backoff",
                                    duration_ms=duration_ms,
                                )
                                return {
                                    "status": RunStatus.TIMED_OUT.value,
                                    "error": timeout_error.model_dump(mode="json"),
                                    "pending_tool_calls": [],
                                }
                        logger.warning(
                            "Transient LLM provider error; retrying with backoff",
                            extra={
                                "event": "llm_retry",
                                "attempt": attempt,
                                "max_attempts": max_attempts,
                                "backoff_seconds": round(backoff, 4),
                                "status_code": status_code,
                                "error_type": exc.__class__.__name__,
                            },
                        )
                        if backoff > 0:
                            await asyncio.sleep(backoff)
                        continue

                    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    llm_error = ErrorDetail(
                        code=ErrorCode.INTERNAL_ERROR,
                        message=(
                            f"Transient LLM provider error persisted after {attempt} "
                            f"attempt(s): {exc}"
                        ),
                        details={
                            "transient": True,
                            "attempts": attempt,
                            "status_code": status_code,
                            "exception_type": exc.__class__.__name__,
                            "duration_ms": duration_ms,
                        },
                    )
                    logger.error(
                        "LLM invocation failed after exhausting transient retries",
                        extra={
                            "event": "llm_error",
                            "attempts": attempt,
                            "status_code": status_code,
                            "error_type": exc.__class__.__name__,
                        },
                    )
                    return {
                        "status": RunStatus.FAILED.value,
                        "error": llm_error.model_dump(mode="json"),
                        "pending_tool_calls": [],
                    }

            assert response is not None
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

            reasoning = response.reasoning
            answer = response.content
            if reasoning is None and answer:
                extracted_reasoning, cleaned_answer = extract_reasoning_and_answer(answer)
                if extracted_reasoning is not None:
                    reasoning = extracted_reasoning
                    answer = cleaned_answer
                elif (
                    response.tool_calls
                    and answer.strip()
                    and not _is_truncated_tag_fragment(answer)
                    and not _has_unclosed_reasoning_tag(answer)
                ):
                    reasoning = answer.strip()

            updated_usage = add_usage(
                state.get("usage"),
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
                llm_calls=1,
                latency_ms=duration_ms,
            )

            serialized_tool_calls = [tc.model_dump(mode="json") for tc in response.tool_calls]
            llm_output_payload: dict[str, Any] = {
                "content": answer,
                "tool_calls": serialized_tool_calls,
                "model_name": response.model_name,
            }
            if response.stop_reason is not None:
                llm_output_payload["stop_reason"] = response.stop_reason
            if response.stop_details is not None:
                llm_output_payload["stop_details"] = response.stop_details
            if trim_result.trimmed:
                llm_output_payload["context_window"] = {
                    "trimmed": True,
                    "dropped_messages": trim_result.dropped_count,
                    "kept_messages": len(prompt_messages),
                    "estimated_tokens": trim_result.estimated_tokens,
                    "max_context_tokens": self._settings.max_context_tokens,
                }

            await self._trace_recorder.record(
                run_id=run_id,
                job_id=job_id,
                step=next_step,
                event_type=TraceEventType.LLM_CALL,
                duration_ms=duration_ms,
                reasoning=reasoning,
                attempt=llm_attempts,
                usage=response.usage.to_dict(),
                output_payload=llm_output_payload,
            )
            log_extra: dict[str, Any] = {
                "event": "llm_call",
                "duration_ms": duration_ms,
                "total_tokens": response.usage.total_tokens,
                "tool_call_count": len(serialized_tool_calls),
            }
            if response.stop_reason is not None:
                log_extra["stop_reason"] = response.stop_reason
            if response.stop_details is not None:
                log_extra["stop_details"] = response.stop_details
            logger.info("Completed LLM turn", extra=log_extra)

            registry = self._tool_executor.registry if self._tool_executor is not None else None
            malformed_info = _detect_malformed_response(
                response=response,
                answer=answer,
                registry=registry,
            )

            has_tool_calls = len(serialized_tool_calls) > 0
            if malformed_info is not None:
                malformed_messages: list[BaseMessage] = []
                if has_tool_calls:
                    malformed_messages.append(
                        AIMessage(
                            content=answer,
                            tool_calls=[
                                {
                                    "id": tc.id,
                                    "name": tc.name,
                                    "args": tc.args,
                                    "type": "tool_call",
                                }
                                for tc in response.tool_calls
                            ],
                        )
                    )
                return {
                    "messages": malformed_messages,
                    "step_count": next_step,
                    "pending_tool_calls": serialized_tool_calls if has_tool_calls else [],
                    "malformed_feedback": malformed_info,
                    "turn_reasoning": reasoning,
                    "latest_reasoning": reasoning or state.get("latest_reasoning"),
                    "status": RunStatus.RUNNING.value,
                    "usage": updated_usage,
                }

            updated_history = list(state.get("tool_call_history") or [])
            if has_tool_calls:
                updated_history, loop_hit = self._check_doom_loop(
                    tool_calls=response.tool_calls,
                    prior_history=updated_history,
                    registry=registry,
                )
                if loop_hit is not None:
                    loop_tool, canonical_args, occurrences, threshold = loop_hit
                    loop_error = ErrorDetail(
                        code=ErrorCode.LOOP_DETECTED,
                        message=(
                            f"Detected repeated identical tool call doom loop for "
                            f"'{loop_tool}' ({occurrences} occurrences reached threshold "
                            f"{threshold})."
                        ),
                        details={
                            "limit": "doom_loop",
                            "tool_name": loop_tool,
                            "args": canonical_args,
                            "occurrences": occurrences,
                            "threshold": threshold,
                        },
                    )
                    loop_meta = {"occurrences": occurrences, "threshold": threshold}
                    await self._record_limit_reached(
                        run_id=run_id,
                        job_id=job_id,
                        step=next_step,
                        limit="doom_loop",
                        status=RunStatus.FAILED,
                        error=loop_error,
                        log_message="Duplicate tool-call doom loop detected",
                        tool_name=loop_tool,
                        input_payload=canonical_args,
                        extra_output=loop_meta,
                        extra_log=loop_meta,
                    )
                    return {
                        "step_count": next_step,
                        "tool_call_history": updated_history,
                        "pending_tool_calls": [],
                        "malformed_retry_count": 0,
                        "malformed_feedback": None,
                        "turn_reasoning": reasoning,
                        "latest_reasoning": reasoning or state.get("latest_reasoning"),
                        "status": RunStatus.FAILED.value,
                        "error": loop_error.model_dump(mode="json"),
                        "usage": updated_usage,
                    }

            ai_message = AIMessage(
                content=answer,
                tool_calls=[
                    {"id": tc.id, "name": tc.name, "args": tc.args, "type": "tool_call"}
                    for tc in response.tool_calls
                ],
            )
            return {
                "messages": [ai_message],
                "step_count": next_step,
                "tool_call_history": updated_history,
                "pending_tool_calls": serialized_tool_calls,
                "malformed_retry_count": 0,
                "malformed_feedback": None,
                "turn_reasoning": reasoning,
                "latest_reasoning": reasoning or state.get("latest_reasoning"),
                "final_response": state.get("final_response") if has_tool_calls else answer,
                "status": (
                    RunStatus.RUNNING.value if has_tool_calls else RunStatus.COMPLETED.value
                ),
                "usage": updated_usage,
            }

    def is_ask_user_call(self, call: dict[str, Any]) -> bool:
        name = str(call.get("name") or "")
        if name == ASK_USER_TOOL_NAME:
            return True
        if self._tool_executor is None:
            return False
        spec = self._tool_executor.registry.get(name)
        return spec is not None and spec.category == ToolCategory.HUMAN_INPUT

    def is_approval_call(self, call: dict[str, Any]) -> bool:
        if self._tool_executor is None:
            return False
        spec = self._tool_executor.registry.get(str(call.get("name") or ""))
        return spec is not None and spec.requires_approval

    def is_read_call(self, call: dict[str, Any]) -> bool:
        if self.is_ask_user_call(call):
            return False
        if self._tool_executor is None:
            return False
        spec = self._tool_executor.registry.get(str(call.get("name") or ""))
        return spec is None or (
            not spec.requires_approval and spec.category == ToolCategory.READ_ONLY
        )

    def route_after_llm(self, state: AgentGraphState) -> str:
        """Route terminal state, malformed outputs, tool calls, ask/approval gates, or END."""
        if state.get("status") in TERMINAL_RUN_STATUS_VALUES:
            return "end"
        if state.get("malformed_feedback"):
            return "recover_malformed"
        pending = state.get("pending_tool_calls") or []
        if not pending:
            return "end"
        if self._tool_executor is not None and any(self.is_read_call(call) for call in pending):
            return "execute_read_tools"
        if any(self.is_ask_user_call(call) for call in pending):
            return "ask_user_gate"
        if any(self.is_approval_call(call) for call in pending):
            return "approval_and_incident_gate"
        return "end"

    def route_after_read_tools(self, state: AgentGraphState) -> str:
        """After read-only tools complete, honor termination or route deferred gated calls."""
        if state.get("status") in TERMINAL_RUN_STATUS_VALUES:
            return "end"
        pending = state.get("pending_tool_calls") or []
        if any(self.is_ask_user_call(call) for call in pending):
            return "ask_user_gate"
        if any(self.is_approval_call(call) for call in pending):
            return "approval_and_incident_gate"
        return "check_limits"

    async def recover_malformed(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Record llm_malformed trace, emit self-correction reprompt, or fail when exhausted."""
        del config
        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        step = int(state.get("step_count", 0))
        attempt = int(state.get("malformed_retry_count", 0)) + 1
        max_retries = int(
            state.get("max_malformed_retries", self._settings.max_malformed_retries)
        )
        feedback = dict(state.get("malformed_feedback") or {})
        reason = str(feedback.get("reason") or "LLM produced a malformed response")
        issues = list(feedback.get("issues") or [])

        tool_calls_delta = 0
        latency_delta_ms = 0.0
        tool_messages: list[BaseMessage] = []
        pending = list(state.get("pending_tool_calls") or [])

        with bind_log_context(
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=step,
        ):
            cancel_error = await self._check_run_cancelled(run_id)
            if cancel_error is not None:
                return {
                    "status": RunStatus.CANCELLED.value,
                    "error": cancel_error.model_dump(mode="json"),
                    "pending_tool_calls": [],
                    "malformed_feedback": None,
                }

            if pending and self._tool_executor is not None:
                invalid_call_ids = set(feedback.get("invalid_tool_call_ids") or [])
                tool_timeout = float(
                    state.get("tool_timeout_seconds", self._settings.default_tool_timeout_seconds)
                )
                for call in pending:
                    tool_call_id = str(call.get("id") or "")
                    tool_name = str(call.get("name") or "")
                    raw_args = call.get("args", {})
                    if tool_call_id in invalid_call_ids:
                        context = ToolExecutionContext(
                            run_id=run_id,
                            job_id=job_id,
                            thread_id=thread_id,
                            step=step,
                            tool_call_id=tool_call_id,
                            timeout_seconds=tool_timeout,
                        )
                        result = await self._tool_executor.execute(tool_name, raw_args, context)
                        tool_calls_delta += 1
                        latency_delta_ms += result.duration_ms
                        tool_messages.append(
                            ToolMessage(
                                content=result.to_observation_json(),
                                tool_call_id=tool_call_id,
                                name=tool_name,
                            )
                        )
                    else:
                        skipped_obs = json.dumps(
                            {
                                "ok": False,
                                "tool_name": tool_name,
                                "error": {
                                    "code": ErrorCode.TOOL_VALIDATION_ERROR.value,
                                    "message": (
                                        "Tool call was skipped because another tool call in the "
                                        "same turn was invalid; please resubmit valid calls."
                                    ),
                                },
                            },
                            sort_keys=True,
                        )
                        tool_messages.append(
                            ToolMessage(
                                content=skipped_obs,
                                tool_call_id=tool_call_id,
                                name=tool_name,
                            )
                        )

            will_retry = attempt <= max_retries
            error_detail = ErrorDetail(
                code=ErrorCode.MALFORMED_LLM_RESPONSE,
                message=reason,
                details={
                    "attempt": attempt,
                    "max_malformed_retries": max_retries,
                    "issues": issues,
                },
            )
            await self._trace_recorder.record(
                run_id=run_id,
                job_id=job_id,
                step=step,
                event_type=TraceEventType.LLM_MALFORMED,
                attempt=attempt,
                output_payload={
                    "issues": issues,
                    "will_retry": will_retry,
                },
                error=error_detail,
            )
            logger.warning(
                "Detected malformed LLM response",
                extra={
                    "event": "llm_malformed",
                    "attempt": attempt,
                    "max_malformed_retries": max_retries,
                    "will_retry": will_retry,
                },
            )

        updated_usage = add_usage(
            state.get("usage"),
            tool_calls=tool_calls_delta,
            latency_ms=latency_delta_ms,
        )

        if not will_retry:
            return {
                "messages": tool_messages,
                "malformed_retry_count": attempt,
                "malformed_feedback": None,
                "pending_tool_calls": [],
                "usage": updated_usage,
                "status": RunStatus.FAILED.value,
                "error": error_detail.model_dump(mode="json"),
            }

        available_tools = (
            self._tool_executor.registry.tool_names() if self._tool_executor is not None else []
        )
        reprompt_lines = [
            f"Your previous response was malformed ({reason}).",
            "Please correct your output and respond with either:",
            "1. Valid tool call(s) matching the registered tool schemas"
            + (f" ({', '.join(available_tools)})" if available_tools else "")
            + ", or",
            "2. A non-empty final operational response wrapped with "
            "<analysis>...</analysis> followed by your concise operational summary.",
        ]
        if issues:
            reprompt_lines.append(f"Validation issues: {json.dumps(issues, sort_keys=True)}")
        reprompt_msg = HumanMessage(content="\n".join(reprompt_lines))

        return {
            "messages": [*tool_messages, reprompt_msg],
            "malformed_retry_count": attempt,
            "malformed_feedback": None,
            "pending_tool_calls": [],
            "usage": updated_usage,
            "status": RunStatus.RUNNING.value,
        }

    def route_after_malformed(self, state: AgentGraphState) -> str:
        """Retry via check_limits when within budget, or end cleanly when exhausted."""
        if state.get("status") in TERMINAL_RUN_STATUS_VALUES:
            return "end"
        return "check_limits"

    async def execute_read_tools(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Execute pending read-only tool calls while deferring approval-gated calls intact."""
        del config
        if self._tool_executor is None:
            raise RuntimeError("ToolExecutor is not configured for execute_read_tools")

        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        step = int(state.get("step_count", 0))
        tool_timeout = float(
            state.get("tool_timeout_seconds", self._settings.default_tool_timeout_seconds)
        )
        deadline_raw = state.get("deadline_at")
        deadline = datetime.fromisoformat(deadline_raw) if deadline_raw else None
        raw_faults = state.get("debug_faults") or {}
        debug_faults = {
            name: FaultRule.model_validate(rule) for name, rule in raw_faults.items()
        }

        tool_calls_delta = 0
        latency_delta_ms = 0.0

        tool_messages: list[ToolMessage] = []
        pending = list(state.get("pending_tool_calls") or [])
        read_calls = [call for call in pending if self.is_read_call(call)]
        deferred_calls = [call for call in pending if not self.is_read_call(call)]
        cancelled = False
        timed_out_error: ErrorDetail | None = None

        with bind_log_context(
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=step,
        ):
            for call in read_calls:
                if await self._check_run_cancelled(run_id) is not None:
                    cancelled = True
                    break
                if deadline is not None and utc_now() >= deadline:
                    timed_out_error = ErrorDetail(
                        code=ErrorCode.TIMED_OUT,
                        message=(
                            "Run exceeded maximum allowed wall-clock duration "
                            "before next tool call."
                        ),
                        details={
                            "limit": "max_duration_seconds",
                            "deadline_at": deadline_raw,
                            "step_count": step,
                        },
                    )
                    await self._record_limit_reached(
                        run_id=run_id,
                        job_id=job_id,
                        step=step,
                        limit="max_duration_seconds",
                        status=RunStatus.TIMED_OUT,
                        error=timed_out_error,
                        log_message="Run exceeded wall-clock duration limit between tool calls",
                    )
                    break

                tool_call_id = str(call.get("id") or "")
                tool_name = str(call.get("name") or "")
                raw_args = call.get("args", {})

                context = ToolExecutionContext(
                    run_id=run_id,
                    job_id=job_id,
                    thread_id=thread_id,
                    step=step,
                    tool_call_id=tool_call_id,
                    timeout_seconds=tool_timeout,
                    deadline_at=deadline,
                    debug_faults=debug_faults,
                )
                result = await self._tool_executor.execute(tool_name, raw_args, context)
                tool_calls_delta += 1
                latency_delta_ms += result.duration_ms
                if result.error is not None and result.error.code == ErrorCode.TIMED_OUT:
                    timed_out_error = result.error
                    await self._record_limit_reached(
                        run_id=run_id,
                        job_id=job_id,
                        step=step,
                        limit="max_duration_seconds",
                        status=RunStatus.TIMED_OUT,
                        error=timed_out_error,
                        log_message="Run exceeded wall-clock duration limit during tool execution",
                        tool_name=tool_name,
                        duration_ms=result.duration_ms,
                    )
                    break
                tool_messages.append(
                    ToolMessage(
                        content=result.to_observation_json(),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )

        updated_usage = add_usage(
            state.get("usage"),
            tool_calls=tool_calls_delta,
            latency_ms=latency_delta_ms,
        )
        if timed_out_error is not None:
            return {
                "messages": tool_messages,
                "pending_tool_calls": [],
                "usage": updated_usage,
                "status": RunStatus.TIMED_OUT.value,
                "error": timed_out_error.model_dump(mode="json"),
            }
        return {
            "messages": tool_messages,
            "pending_tool_calls": [] if cancelled else deferred_calls,
            "usage": updated_usage,
            "status": RunStatus.CANCELLED.value if cancelled else RunStatus.RUNNING.value,
        }


_TRANSIENT_LLM_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 529})
_TRANSIENT_LLM_EXCEPTION_NAMES: frozenset[str] = frozenset(
    {
        "RateLimitError",
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
        "ServiceUnavailable",
        "TooManyRequests",
        "ResourceExhausted",
        "RemoteProtocolError",
        "ConnectError",
        "ReadError",
        "WriteError",
        "ReadTimeout",
        "ConnectTimeout",
    }
)


def _extract_exception_status_code(exc: Exception) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    nested = getattr(response, "status_code", None)
    if isinstance(nested, int):
        return nested
    return None


def _is_transient_llm_error(exc: Exception) -> bool:
    if isinstance(exc, ConnectionError):
        return True
    status_code = _extract_exception_status_code(exc)
    if status_code in _TRANSIENT_LLM_STATUS_CODES:
        return True
    return exc.__class__.__name__ in _TRANSIENT_LLM_EXCEPTION_NAMES


def _extract_callbacks(config: RunnableConfig | None) -> list[Any]:
    if not config:
        return []
    raw_callbacks = config.get("callbacks")
    if raw_callbacks is None:
        return []
    if isinstance(raw_callbacks, list):
        return raw_callbacks
    return [raw_callbacks]


_OPEN_TAG_RE = re.compile(r"<(?P<tag>analysis|reasoning|thought)>", flags=re.IGNORECASE)
_TRUNCATED_TAG_FRAGMENT_RE = re.compile(
    r"^</?(?:[a-z][a-z0-9_-]{0,30})?$",
    flags=re.IGNORECASE,
)


def _has_unclosed_reasoning_tag(text: str) -> bool:
    for match in _OPEN_TAG_RE.finditer(text):
        tag = match.group("tag")
        close_re = re.compile(rf"</{re.escape(tag)}>", flags=re.IGNORECASE)
        if close_re.search(text, pos=match.end()) is None:
            return True
    return False


def _is_truncated_tag_fragment(text: str) -> bool:
    stripped = text.strip()
    if not stripped or not stripped.startswith("<") or ">" in stripped:
        return False
    return _TRUNCATED_TAG_FRAGMENT_RE.fullmatch(stripped) is not None


_JSON_FENCE_OPEN_RE = re.compile(r"^```json\b", flags=re.IGNORECASE)
_JSON_FENCE_CLOSE_LINE_RE = re.compile(r"\r?\n[ \t]*```(?:[ \t]*(?:\r?\n|$))")


def _is_broken_json_response(text: str) -> bool:
    stripped = text.strip()
    open_match = _JSON_FENCE_OPEN_RE.match(stripped)
    if open_match is not None:
        after_open = stripped[open_match.end() :]
        close_line = _JSON_FENCE_CLOSE_LINE_RE.search(after_open)
        if close_line is not None:
            candidate = after_open[: close_line.start()].strip()
        else:
            close_idx = after_open.find("```")
            if close_idx == -1:
                return True
            candidate = after_open[:close_idx].strip()
        try:
            json.loads(candidate)
        except json.JSONDecodeError:
            return True
        return False

    if stripped.startswith("{"):
        try:
            json.loads(stripped)
        except json.JSONDecodeError:
            return True
    return False


def _normalize_tool_call_signature(
    tool_name: str,
    raw_args: dict[str, Any],
    registry: ToolRegistry | None,
) -> tuple[dict[str, Any], str]:
    canonical_args: dict[str, Any] = dict(raw_args)
    if registry is not None:
        spec = registry.get(tool_name)
        if spec is not None:
            try:
                validated = spec.input_model.model_validate(raw_args)
                canonical_args = validated.model_dump(mode="json")
            except ValidationError:
                canonical_args = dict(raw_args)
    signature = json.dumps(
        {"tool": tool_name, "args": canonical_args},
        sort_keys=True,
        separators=(",", ":"),
    )
    return canonical_args, signature


def _detect_malformed_response(
    *,
    response: ModelResponse,
    answer: str,
    registry: ToolRegistry | None,
) -> dict[str, Any] | None:
    issues: list[dict[str, Any]] = []

    if response.malformed or response.malformed_reason:
        reason = response.malformed_reason or "LLM response explicitly flagged as malformed"
        issues.append({"kind": "explicit_malformed", "message": reason})
        return {"reason": reason, "issues": issues}

    if response.stop_reason == "max_tokens":
        reason = (
            "LLM output was truncated because max_tokens was reached before completing the response"
        )
        issues.append({"kind": "truncated_max_tokens", "message": reason})
        return {"reason": reason, "issues": issues}

    if response.tool_calls:
        invalid_tool_call_ids: list[str] = []
        if registry is not None:
            available = registry.tool_names()
            for tc in response.tool_calls:
                spec = registry.get(tc.name)
                if spec is None:
                    invalid_tool_call_ids.append(tc.id)
                    issues.append(
                        {
                            "kind": "unknown_tool",
                            "tool_name": tc.name,
                            "available_tools": available,
                            "message": f"Unknown tool '{tc.name}'",
                        }
                    )
                    continue
                if not isinstance(tc.args, dict):
                    invalid_tool_call_ids.append(tc.id)
                    issues.append(
                        {
                            "kind": "invalid_tool_args",
                            "tool_name": tc.name,
                            "message": f"Arguments for tool '{tc.name}' must be a JSON object",
                        }
                    )
                    continue
                try:
                    spec.input_model.model_validate(tc.args)
                except ValidationError as exc:
                    invalid_tool_call_ids.append(tc.id)
                    issues.append(
                        {
                            "kind": "invalid_tool_args",
                            "tool_name": tc.name,
                            "message": f"Invalid arguments for tool '{tc.name}'",
                            "validation_errors": format_validation_errors(exc),
                        }
                    )
        if issues:
            return {
                "reason": "; ".join(str(item["message"]) for item in issues),
                "issues": issues,
                "invalid_tool_call_ids": invalid_tool_call_ids,
            }
        return None

    raw_text = response.raw_content if response.raw_content is not None else response.content
    if raw_text and _has_unclosed_reasoning_tag(raw_text):
        reason = "Unclosed <analysis>/<reasoning>/<thought> tag in LLM response"
        return {"reason": reason, "issues": [{"kind": "unclosed_tag", "message": reason}]}

    if (raw_text and _is_truncated_tag_fragment(raw_text)) or _is_truncated_tag_fragment(answer):
        reason = "LLM returned a truncated/incomplete XML tag fragment with no answer"
        return {
            "reason": reason,
            "issues": [{"kind": "truncated_tag_fragment", "message": reason}],
        }

    if not answer.strip():
        reason = "LLM returned empty content with no tool calls"
        return {"reason": reason, "issues": [{"kind": "empty_response", "message": reason}]}

    if _is_broken_json_response(answer):
        reason = "LLM returned unparseable JSON response"
        return {"reason": reason, "issues": [{"kind": "unparseable_json", "message": reason}]}

    return None
