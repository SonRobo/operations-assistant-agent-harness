"""Canonical error codes, structured error details, and domain exceptions."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class ErrorCode(StrEnum):
    MALFORMED_LLM_RESPONSE = "MALFORMED_LLM_RESPONSE"
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"
    TIMED_OUT = "TIMED_OUT"
    LOOP_DETECTED = "LOOP_DETECTED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    INVALID_STATE_TRANSITION = "INVALID_STATE_TRANSITION"
    TOOL_VALIDATION_ERROR = "TOOL_VALIDATION_ERROR"
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"
    RUN_CANCELLED = "RUN_CANCELLED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorDetail(BaseModel):
    """Structured machine-readable error payload persisted on runs, jobs, and traces."""

    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HarnessError(Exception):
    """Base exception carrying a stable ErrorCode."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_detail(self) -> ErrorDetail:
        return ErrorDetail(code=self.code, message=self.message, details=self.details)


class NotFoundError(HarnessError):
    """Raised when a requested resource does not exist."""

    def __init__(self, resource: str, identifier: str) -> None:
        super().__init__(
            ErrorCode.INTERNAL_ERROR,
            f"{resource} '{identifier}' not found",
            details={"resource": resource, "id": identifier},
        )


class InvalidStateTransitionError(HarnessError):
    """Raised when an operation is illegal for the current resource state."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.INVALID_STATE_TRANSITION, message, details=details)


class ConfigurationError(HarnessError):
    """Raised when runtime configuration is missing or invalid."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.INTERNAL_ERROR, message, details=details)


def format_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Convert Pydantic ValidationError details into a clean JSON-serializable list."""
    return [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": str(err.get("msg", "")),
            "type": str(err.get("type", "")),
        }
        for err in exc.errors(include_url=False)
    ]
