"""Tool Registry and strict Pydantic v2 input/output validating ToolExecutor."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

from ops_harness.domain.enums import TraceEventType
from ops_harness.domain.errors import (
    ErrorCode,
    ErrorDetail,
    HarnessError,
    format_validation_errors,
)
from ops_harness.domain.models import FaultRule, utc_now
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.tools.faults import TransientToolError, invoke_with_faults

logger = logging.getLogger(__name__)


class ToolCategory(StrEnum):
    """Execution policy classification for registered tools."""

    READ_ONLY = "read_only"
    SIDE_EFFECTING = "side_effecting"
    HUMAN_INPUT = "human_input"


@dataclass(frozen=True)
class ToolExecutionContext:
    """Per-invocation context threaded into every tool execution."""

    run_id: str
    job_id: str | None = None
    thread_id: str | None = None
    step: int = 0
    tool_call_id: str | None = None
    timeout_seconds: float | None = None
    deadline_at: datetime | None = None
    debug_faults: dict[str, FaultRule] = field(default_factory=dict)
    approval_id: str | None = None


class ToolExecutionResult(BaseModel):
    """Structured outcome of executing a tool through ToolExecutor."""

    ok: bool
    tool_name: str
    validated_input: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    error: ErrorDetail | None = None
    duration_ms: float = 0.0
    attempts: int = 1

    def to_observation_json(self) -> str:
        """Serialize either the validated output or structured error for ToolMessage content."""
        if self.ok and self.output is not None:
            return json.dumps(self.output, sort_keys=True)
        payload = {
            "ok": False,
            "tool_name": self.tool_name,
            "error": self.error.model_dump(mode="json") if self.error is not None else None,
        }
        return json.dumps(payload, sort_keys=True)


ToolHandler = Callable[[Any, ToolExecutionContext], Awaitable[Any]]


def _unexecuted_tool_stub(**_kwargs: Any) -> Any:
    raise RuntimeError("Registered tools must be executed via ToolExecutor, not invoked directly.")


@dataclass(frozen=True)
class ToolSpec:
    """Complete typed definition for a single operational or harness tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: ToolHandler
    category: ToolCategory = ToolCategory.READ_ONLY
    retryable: bool = True
    requires_approval: bool = False

    def to_langchain_tool(self) -> StructuredTool:
        """Expose a LangChain StructuredTool schema suitable for model.bind_tools()."""
        return StructuredTool.from_function(
            func=_unexecuted_tool_stub,
            name=self.name,
            description=self.description,
            args_schema=self.input_model,
        )


class ToolRegistry:
    """Central registry holding all tool specs bound to the agent harness."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec, *, replace: bool = False) -> None:
        if spec.name in self._specs and not replace:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def has(self, name: str) -> bool:
        return name in self._specs

    def tool_names(self) -> list[str]:
        return list(self._specs.keys())

    def langchain_tools(self) -> list[StructuredTool]:
        return [spec.to_langchain_tool() for spec in self._specs.values()]


def _safe_serialize_raw(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (dict, list, str, int, float, bool)) or value is None:
        return value
    return repr(value)


class ToolExecutor:
    """Executes registered tools with strict Pydantic v2 input AND output validation."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        trace_recorder: ExecutionTraceRecorder | None = None,
        default_timeout_seconds: float = 10.0,
        max_retries: int = 0,
        retry_base_delay_seconds: float = 0.25,
    ) -> None:
        self.registry = registry
        self._trace_recorder = trace_recorder
        self.default_timeout_seconds = default_timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay_seconds = retry_base_delay_seconds

    async def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        context: ToolExecutionContext,
    ) -> ToolExecutionResult:
        """Validate inputs, run the tool handler, validate outputs, and record traces."""
        started = time.perf_counter()
        spec = self.registry.get(tool_name)
        if spec is None:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            error = ErrorDetail(
                code=ErrorCode.TOOL_VALIDATION_ERROR,
                message=f"Unknown tool '{tool_name}'",
                details={
                    "stage": "lookup",
                    "tool_name": tool_name,
                    "available_tools": self.registry.tool_names(),
                },
            )
            await self._record_error(
                context=context,
                tool_name=tool_name,
                input_payload=raw_args if isinstance(raw_args, dict) else {"raw": raw_args},
                output_payload=None,
                duration_ms=duration_ms,
                attempt=1,
                error=error,
            )
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=error,
                duration_ms=duration_ms,
                attempts=1,
            )

        # 1. Strict Pydantic v2 input validation
        try:
            if not isinstance(raw_args, dict):
                raise TypeError(f"Tool arguments must be a mapping, got {type(raw_args).__name__}")
            validated_input_model = spec.input_model.model_validate(raw_args)
        except (ValidationError, TypeError) as exc:
            details: dict[str, Any] = {"stage": "input", "tool_name": tool_name}
            if isinstance(exc, ValidationError):
                details["validation_errors"] = format_validation_errors(exc)
            else:
                details["type_error"] = str(exc)
            error = ErrorDetail(
                code=ErrorCode.TOOL_VALIDATION_ERROR,
                message=f"Invalid input arguments for tool '{tool_name}'",
                details=details,
            )
            return await self._fail_result(
                context=context,
                tool_name=tool_name,
                validated_input=None,
                input_payload=raw_args if isinstance(raw_args, dict) else {"raw": repr(raw_args)},
                output_payload=None,
                started=started,
                attempt=1,
                error=error,
            )

        validated_input_dict = validated_input_model.model_dump(mode="json")

        # 2. Invoke tool handler with per-call timeout clamped to run deadline and read retries
        base_timeout = (
            context.timeout_seconds
            if context.timeout_seconds is not None
            else self.default_timeout_seconds
        )
        can_retry = spec.category == ToolCategory.READ_ONLY and spec.retryable
        max_attempts = 1 + (self.max_retries if can_retry else 0)

        raw_output: Any = None
        final_attempt = 1
        for attempt in range(1, max_attempts + 1):
            final_attempt = attempt
            attempt_timeout = base_timeout
            clamped_by_deadline = False
            if context.deadline_at is not None:
                remaining = (context.deadline_at - utc_now()).total_seconds()
                if remaining <= 0:
                    return self._deadline_exhausted_result(
                        context=context,
                        tool_name=tool_name,
                        validated_input=validated_input_dict,
                        started=started,
                        attempt=attempt,
                    )
                if remaining < base_timeout:
                    attempt_timeout = remaining
                    clamped_by_deadline = True

            attempt_started = time.perf_counter()
            retryable_error: ErrorDetail | None = None
            try:
                raw_output = await asyncio.wait_for(
                    invoke_with_faults(
                        spec,
                        validated_input_model,
                        context,
                        attempt,
                    ),
                    timeout=attempt_timeout,
                )
                break
            except TimeoutError:
                if clamped_by_deadline or (
                    context.deadline_at is not None and utc_now() >= context.deadline_at
                ):
                    return self._deadline_exhausted_result(
                        context=context,
                        tool_name=tool_name,
                        validated_input=validated_input_dict,
                        started=started,
                        attempt=attempt,
                    )
                retryable_error = ErrorDetail(
                    code=ErrorCode.TOOL_EXECUTION_ERROR,
                    message=f"Tool '{tool_name}' timed out after {base_timeout}s",
                    details={
                        "stage": "execution",
                        "tool_name": tool_name,
                        "timeout_seconds": base_timeout,
                        "attempt": attempt,
                        "transient": True,
                    },
                )
            except (TransientToolError, ConnectionError) as exc:
                if isinstance(exc, TransientToolError):
                    retryable_error = exc.to_detail()
                else:
                    retryable_error = ErrorDetail(
                        code=ErrorCode.TOOL_EXECUTION_ERROR,
                        message=str(exc) or exc.__class__.__name__,
                        details={
                            "stage": "execution",
                            "exception_type": exc.__class__.__name__,
                            "transient": True,
                            "attempt": attempt,
                        },
                    )
            except HarnessError as exc:
                return await self._fail_result(
                    context=context,
                    tool_name=tool_name,
                    validated_input=validated_input_dict,
                    input_payload=validated_input_dict,
                    output_payload=None,
                    started=started,
                    attempt=attempt,
                    error=exc.to_detail(),
                )
            except Exception as exc:
                return await self._fail_result(
                    context=context,
                    tool_name=tool_name,
                    validated_input=validated_input_dict,
                    input_payload=validated_input_dict,
                    output_payload=None,
                    started=started,
                    attempt=attempt,
                    error=ErrorDetail(
                        code=ErrorCode.TOOL_EXECUTION_ERROR,
                        message=str(exc) or exc.__class__.__name__,
                        details={"stage": "execution", "exception_type": exc.__class__.__name__},
                    ),
                )

            assert retryable_error is not None
            attempt_duration_ms = round((time.perf_counter() - attempt_started) * 1000.0, 2)
            terminal_result = await self._handle_retryable_failure(
                context=context,
                tool_name=tool_name,
                validated_input=validated_input_dict,
                started=started,
                attempt=attempt,
                max_attempts=max_attempts,
                attempt_duration_ms=attempt_duration_ms,
                error=retryable_error,
            )
            if terminal_result is not None:
                return terminal_result

        # 3. Strict Pydantic v2 output validation
        try:
            candidate_output = (
                raw_output.model_dump(mode="python")
                if isinstance(raw_output, BaseModel)
                else raw_output
            )
            validated_output_model = spec.output_model.model_validate(candidate_output)
        except ValidationError as exc:
            error = ErrorDetail(
                code=ErrorCode.TOOL_VALIDATION_ERROR,
                message=f"Malformed output returned by tool '{tool_name}'",
                details={
                    "stage": "output",
                    "tool_name": tool_name,
                    "validation_errors": format_validation_errors(exc),
                },
            )
            return await self._fail_result(
                context=context,
                tool_name=tool_name,
                validated_input=validated_input_dict,
                input_payload=validated_input_dict,
                output_payload={"raw_output": _safe_serialize_raw(raw_output)},
                started=started,
                attempt=final_attempt,
                error=error,
            )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        validated_output_dict = validated_output_model.model_dump(mode="json")

        if self._trace_recorder is not None:
            await self._trace_recorder.record(
                run_id=context.run_id,
                job_id=context.job_id,
                step=context.step,
                event_type=TraceEventType.TOOL_CALL,
                tool_name=tool_name,
                input_payload=validated_input_dict,
                output_payload=validated_output_dict,
                duration_ms=duration_ms,
                attempt=final_attempt,
            )

        logger.info(
            "Executed tool successfully",
            extra={
                "event": "tool_call",
                "tool_name": tool_name,
                "duration_ms": duration_ms,
                "attempt": final_attempt,
            },
        )
        return ToolExecutionResult(
            ok=True,
            tool_name=tool_name,
            validated_input=validated_input_dict,
            output=validated_output_dict,
            duration_ms=duration_ms,
            attempts=final_attempt,
        )

    async def _fail_result(
        self,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        validated_input: dict[str, Any] | None,
        input_payload: dict[str, Any] | None,
        output_payload: dict[str, Any] | None,
        started: float,
        attempt: int,
        error: ErrorDetail,
    ) -> ToolExecutionResult:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        await self._record_error(
            context=context,
            tool_name=tool_name,
            input_payload=input_payload,
            output_payload=output_payload,
            duration_ms=duration_ms,
            attempt=attempt,
            error=error,
        )
        return ToolExecutionResult(
            ok=False,
            tool_name=tool_name,
            validated_input=validated_input,
            error=error,
            duration_ms=duration_ms,
            attempts=attempt,
        )

    @staticmethod
    def _deadline_exhausted_result(
        *,
        context: ToolExecutionContext,
        tool_name: str,
        validated_input: dict[str, Any] | None,
        started: float,
        attempt: int,
    ) -> ToolExecutionResult:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        error = ErrorDetail(
            code=ErrorCode.TIMED_OUT,
            message=(
                f"Run exceeded maximum allowed wall-clock duration while executing "
                f"tool '{tool_name}'."
            ),
            details={
                "limit": "max_duration_seconds",
                "stage": "execution",
                "tool_name": tool_name,
                "deadline_at": (
                    context.deadline_at.isoformat() if context.deadline_at is not None else None
                ),
                "attempt": attempt,
            },
        )
        return ToolExecutionResult(
            ok=False,
            tool_name=tool_name,
            validated_input=validated_input,
            error=error,
            duration_ms=duration_ms,
            attempts=attempt,
        )

    async def _handle_retryable_failure(
        self,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        validated_input: dict[str, Any],
        started: float,
        attempt: int,
        max_attempts: int,
        attempt_duration_ms: float,
        error: ErrorDetail,
    ) -> ToolExecutionResult | None:
        if attempt < max_attempts:
            backoff_seconds = round(self.retry_base_delay_seconds * (2 ** (attempt - 1)), 6)
            if context.deadline_at is not None:
                remaining = (context.deadline_at - utc_now()).total_seconds()
                if remaining <= 0 or backoff_seconds >= remaining:
                    return self._deadline_exhausted_result(
                        context=context,
                        tool_name=tool_name,
                        validated_input=validated_input,
                        started=started,
                        attempt=attempt,
                    )
            await self._record_retry(
                context=context,
                tool_name=tool_name,
                input_payload=validated_input,
                duration_ms=attempt_duration_ms,
                attempt=attempt,
                next_attempt=attempt + 1,
                backoff_seconds=backoff_seconds,
                error=error,
            )
            if backoff_seconds > 0:
                await asyncio.sleep(backoff_seconds)
            return None

        return await self._fail_result(
            context=context,
            tool_name=tool_name,
            validated_input=validated_input,
            input_payload=validated_input,
            output_payload=None,
            started=started,
            attempt=attempt,
            error=error,
        )

    async def _record_retry(
        self,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        input_payload: dict[str, Any] | None,
        duration_ms: float,
        attempt: int,
        next_attempt: int,
        backoff_seconds: float,
        error: ErrorDetail,
    ) -> None:
        if self._trace_recorder is not None:
            await self._trace_recorder.record(
                run_id=context.run_id,
                job_id=context.job_id,
                step=context.step,
                event_type=TraceEventType.TOOL_RETRY,
                tool_name=tool_name,
                input_payload=input_payload,
                output_payload={
                    "next_attempt": next_attempt,
                    "backoff_seconds": backoff_seconds,
                },
                duration_ms=duration_ms,
                attempt=attempt,
                error=error,
            )
        logger.warning(
            "Retrying read-only tool after transient failure",
            extra={
                "event": "tool_retry",
                "tool_name": tool_name,
                "attempt": attempt,
                "next_attempt": next_attempt,
                "backoff_seconds": backoff_seconds,
                "error_code": error.code.value,
                "duration_ms": duration_ms,
            },
        )

    async def _record_error(
        self,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        input_payload: dict[str, Any] | None,
        output_payload: dict[str, Any] | None,
        duration_ms: float,
        attempt: int,
        error: ErrorDetail,
    ) -> None:
        if self._trace_recorder is not None:
            await self._trace_recorder.record(
                run_id=context.run_id,
                job_id=context.job_id,
                step=context.step,
                event_type=TraceEventType.TOOL_ERROR,
                tool_name=tool_name,
                input_payload=input_payload,
                output_payload=output_payload,
                duration_ms=duration_ms,
                attempt=attempt,
                error=error,
            )
        logger.warning(
            "Tool execution failed",
            extra={
                "event": "tool_error",
                "tool_name": tool_name,
                "error_code": error.code.value,
                "duration_ms": duration_ms,
            },
        )
