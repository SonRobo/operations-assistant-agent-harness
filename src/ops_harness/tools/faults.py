"""Deterministic per-run fault injection invoked by ToolExecutor."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ops_harness.domain.enums import FaultMode
from ops_harness.domain.errors import ErrorCode, HarnessError

if TYPE_CHECKING:
    from ops_harness.tools.registry import ToolExecutionContext, ToolSpec


class TransientToolError(HarnessError):
    """Retryable downstream tool failure eligible for read-only exponential backoff."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        merged_details = {"stage": "execution", "transient": True}
        if details:
            merged_details.update(details)
        super().__init__(ErrorCode.TOOL_EXECUTION_ERROR, message, details=merged_details)


class PermanentToolError(HarnessError):
    """Non-retryable downstream tool failure that must fail fast without retries."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        merged_details = {"stage": "execution", "transient": False}
        if details:
            merged_details.update(details)
        super().__init__(ErrorCode.TOOL_EXECUTION_ERROR, message, details=merged_details)


async def invoke_with_faults(
    spec: ToolSpec,
    validated_input: BaseModel,
    context: ToolExecutionContext,
    attempt: int,
) -> Any:
    """Invoke a tool handler, applying any per-run debug_faults rule deterministically."""
    rule = context.debug_faults.get(spec.name)
    if rule is None:
        return await spec.handler(validated_input, context)

    if rule.mode == FaultMode.TRANSIENT_ERROR:
        fail_limit = rule.fail_times if rule.fail_times is not None else 1
        if attempt <= fail_limit:
            if rule.delay_seconds is not None and rule.delay_seconds > 0:
                await asyncio.sleep(rule.delay_seconds)
            message = rule.error_message or (
                f"Injected transient error for tool '{spec.name}' on attempt {attempt}"
            )
            raise TransientToolError(
                message,
                details={
                    "fault_mode": FaultMode.TRANSIENT_ERROR.value,
                    "tool_name": spec.name,
                    "attempt": attempt,
                    "fail_times": fail_limit,
                },
            )
        return await spec.handler(validated_input, context)

    if rule.mode == FaultMode.TIMEOUT:
        should_fail = rule.fail_times is None or attempt <= rule.fail_times
        if should_fail:
            sleep_seconds = (
                rule.delay_seconds
                if rule.delay_seconds is not None
                else (context.timeout_seconds or 10.0) + 1.0
            )
            if sleep_seconds > 0:
                await asyncio.sleep(sleep_seconds)
            raise TimeoutError(
                rule.error_message
                or f"Injected timeout for tool '{spec.name}' on attempt {attempt}"
            )
        return await spec.handler(validated_input, context)

    if rule.mode == FaultMode.PERMANENT_ERROR:
        if rule.delay_seconds is not None and rule.delay_seconds > 0:
            await asyncio.sleep(rule.delay_seconds)
        message = rule.error_message or f"Injected permanent error for tool '{spec.name}'"
        raise PermanentToolError(
            message,
            details={
                "fault_mode": FaultMode.PERMANENT_ERROR.value,
                "tool_name": spec.name,
                "attempt": attempt,
            },
        )

    if rule.mode == FaultMode.MALFORMED_OUTPUT:
        return {
            "corrupted": True,
            "fault_mode": FaultMode.MALFORMED_OUTPUT.value,
            "message": rule.error_message or "Injected malformed downstream payload",
        }

    return await spec.handler(validated_input, context)
