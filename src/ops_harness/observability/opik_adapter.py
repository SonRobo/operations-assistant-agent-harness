"""Optional Comet Opik observability callback factory with safe no-op fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ops_harness.config import Settings
from ops_harness.domain.models import clean_optional_str

logger = logging.getLogger(__name__)

_DEFAULT_FLUSH_TIMEOUT_SECONDS = 5


def _resolve_drawable_graph(graph: Any | None) -> Any | None:
    if graph is None:
        return None
    get_graph = getattr(graph, "get_graph", None)
    if callable(get_graph):
        return get_graph(xray=True)
    return graph


def _merge_tags(extra_tags: Sequence[str] | None) -> list[str]:
    merged: list[str] = ["ops-harness"]
    seen = set(merged)
    if extra_tags:
        for tag in extra_tags:
            clean = tag.strip()
            if clean and clean not in seen:
                merged.append(clean)
                seen.add(clean)
    return merged


class OpikCallbackFactory:
    """Produces LangChain/LangGraph callbacks for Opik tracing when enabled."""

    def __init__(
        self,
        settings: Settings,
        *,
        tracer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._tracer_factory = tracer_factory
        self._active_tracers: weakref.WeakSet[Any] = weakref.WeakSet()
        self._used_real_opik = False

    @property
    def enabled(self) -> bool:
        return self._settings.opik_enabled

    def __repr__(self) -> str:
        return (
            "OpikCallbackFactory("
            f"enabled={self.enabled}, "
            f"project_name={self._settings.opik_project_name!r}, "
            f"url_override={clean_optional_str(self._settings.opik_url_override)!r}, "
            f"api_key_configured={clean_optional_str(self._settings.opik_api_key) is not None})"
        )

    def _apply_opik_config(self) -> None:
        import opik.config

        url_override = clean_optional_str(self._settings.opik_url_override)
        api_key = clean_optional_str(self._settings.opik_api_key)
        workspace = clean_optional_str(self._settings.opik_workspace)
        project_name = clean_optional_str(self._settings.opik_project_name)

        opik.config.update_session_config(
            "url_override",
            url_override if url_override is not None else opik.config.OPIK_URL_CLOUD,
        )
        opik.config.update_session_config("api_key", api_key)
        opik.config.update_session_config(
            "workspace",
            workspace if workspace is not None else opik.config.OPIK_WORKSPACE_DEFAULT_NAME,
        )
        opik.config.update_session_config(
            "project_name",
            project_name if project_name is not None else opik.config.OPIK_PROJECT_DEFAULT_NAME,
        )
        opik.config.update_session_config("default_flush_timeout", _DEFAULT_FLUSH_TIMEOUT_SECONDS)

    def build_callbacks(
        self,
        *,
        run_id: str,
        thread_id: str,
        graph: Any | None = None,
        job_id: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return LangGraph callbacks for Opik tracing, or [] when disabled/unavailable."""
        if not self.enabled:
            return []

        merged_metadata: dict[str, Any] = {
            "run_id": run_id,
            "thread_id": thread_id,
        }
        if job_id is not None:
            merged_metadata["job_id"] = job_id
        if metadata:
            for key, value in metadata.items():
                merged_metadata[str(key)] = value

        merged_tags = _merge_tags(tags)
        project_name = clean_optional_str(self._settings.opik_project_name)

        try:
            drawable_graph = _resolve_drawable_graph(graph)
            if self._tracer_factory is not None:
                tracer = self._tracer_factory(
                    project_name=project_name,
                    thread_id=thread_id,
                    tags=merged_tags,
                    metadata=merged_metadata,
                    graph=drawable_graph,
                )
            else:
                self._apply_opik_config()
                from opik.integrations.langchain import OpikTracer

                tracer = OpikTracer(
                    project_name=project_name,
                    thread_id=thread_id,
                    tags=merged_tags,
                    metadata=merged_metadata,
                    graph=drawable_graph,
                )
                self._used_real_opik = True
        except Exception as exc:
            logger.warning(
                "Opik tracer initialization failed; falling back to no-op callbacks",
                extra={
                    "event": "opik_init_failed",
                    "error_type": exc.__class__.__name__,
                },
            )
            return []

        with contextlib.suppress(TypeError):
            self._active_tracers.add(tracer)
        return [tracer]

    def flush(self, callbacks: Sequence[Any] | None = None) -> None:
        """Safely flush Opik tracers without ever raising into caller execution."""
        if not self.enabled:
            return

        targets: list[Any] = (
            list(callbacks) if callbacks is not None else list(self._active_tracers)
        )
        for callback in targets:
            flush_fn = getattr(callback, "flush", None)
            if callable(flush_fn):
                try:
                    flush_fn()
                except Exception as exc:
                    logger.warning(
                        "Opik callback flush failed non-fatally",
                        extra={
                            "event": "opik_flush_failed",
                            "error_type": exc.__class__.__name__,
                        },
                    )

        if callbacks is None and self._used_real_opik and not targets:
            try:
                from opik.api_objects import opik_client

                client = opik_client.get_current_client_raw()
                if client is not None:
                    client.flush(timeout=_DEFAULT_FLUSH_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.warning(
                    "Opik global client flush failed non-fatally",
                    extra={
                        "event": "opik_flush_failed",
                        "error_type": exc.__class__.__name__,
                    },
                )

    async def aflush(self, callbacks: Sequence[Any] | None = None) -> None:
        """Flush Opik tracers off the asyncio event loop so heartbeats never block."""
        if not self.enabled:
            return
        await asyncio.to_thread(self.flush, callbacks)
