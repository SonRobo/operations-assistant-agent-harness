"""Structured JSON logging with correlation contextvars."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

_component_var: ContextVar[str] = ContextVar("component", default="ops_harness")
_run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)
_job_id_var: ContextVar[str | None] = ContextVar("job_id", default=None)
_thread_id_var: ContextVar[str | None] = ContextVar("thread_id", default=None)
_step_var: ContextVar[int | None] = ContextVar("step", default=None)

_STANDARD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def get_log_context() -> dict[str, Any]:
    """Return current correlation context fields."""
    return {
        "component": _component_var.get(),
        "run_id": _run_id_var.get(),
        "job_id": _job_id_var.get(),
        "thread_id": _thread_id_var.get(),
        "step": _step_var.get(),
    }


@contextmanager
def bind_log_context(
    *,
    component: str | None = None,
    run_id: str | None = None,
    job_id: str | None = None,
    thread_id: str | None = None,
    step: int | None = None,
) -> Iterator[None]:
    """Temporarily bind correlation identifiers into structured JSON logs."""
    tokens: list[tuple[ContextVar[Any], Token[Any]]] = []
    if component is not None:
        tokens.append((_component_var, _component_var.set(component)))
    if run_id is not None:
        tokens.append((_run_id_var, _run_id_var.set(run_id)))
    if job_id is not None:
        tokens.append((_job_id_var, _job_id_var.set(job_id)))
    if thread_id is not None:
        tokens.append((_thread_id_var, _thread_id_var.set(thread_id)))
    if step is not None:
        tokens.append((_step_var, _step_var.set(step)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Emit one JSON object per log record with correlation fields."""

    def format(self, record: logging.LogRecord) -> str:
        ctx = get_log_context()
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "component": getattr(record, "component", None) or ctx["component"],
            "run_id": getattr(record, "run_id", None) or ctx["run_id"],
            "job_id": getattr(record, "job_id", None) or ctx["job_id"],
            "thread_id": getattr(record, "thread_id", None) or ctx["thread_id"],
            "step": (
                getattr(record, "step", None)
                if getattr(record, "step", None) is not None
                else ctx["step"]
            ),
        }

        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and key not in payload and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(*, level: str = "INFO", component: str = "api") -> None:
    """Configure structured JSON logging on stdout for API or worker process."""
    _component_var.set(component)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
