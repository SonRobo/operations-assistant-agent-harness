"""Production LLM adapter backed by ChatAnthropicVertex (Vertex AI Claude)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from langchain_core.callbacks import BaseCallbackManager
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_vertexai.model_garden import ChatAnthropicVertex

from ops_harness.config import Settings
from ops_harness.domain.errors import ConfigurationError
from ops_harness.domain.models import clean_optional_str
from ops_harness.llm.base import (
    ModelResponse,
    TokenUsage,
    ToolCallSpec,
    extract_reasoning_and_answer,
)


def _validate_vertex_config(
    *,
    model_name: str | None,
    project: str | None,
    location: str | None,
    api_endpoint: str | None,
) -> tuple[str, str, str, str | None]:
    clean_model = clean_optional_str(model_name)
    clean_project = clean_optional_str(project)
    clean_location = clean_optional_str(location)
    clean_endpoint = clean_optional_str(api_endpoint)

    missing: list[str] = []
    if clean_model is None:
        missing.append("ANTHROPIC_MODEL")
    if clean_project is None:
        missing.append("ANTHROPIC_VERTEX_PROJECT_ID")
    if clean_location is None:
        missing.append("CLOUD_ML_REGION")

    if missing:
        joined = ", ".join(missing)
        raise ConfigurationError(
            f"Missing required configuration for LLM_PROVIDER=anthropic_vertex: {joined}",
            details={"provider": "anthropic_vertex", "missing_env_vars": missing},
        )

    if clean_endpoint is not None:
        parsed = urlparse(clean_endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigurationError(
                "Invalid ANTHROPIC_VERTEX_BASE_URL: expected an http(s) URL",
                details={"provider": "anthropic_vertex", "env_var": "ANTHROPIC_VERTEX_BASE_URL"},
            )

    assert clean_model is not None
    assert clean_project is not None
    assert clean_location is not None
    return clean_model, clean_project, clean_location, clean_endpoint


class VertexAnthropicModelAdapter:
    """ModelAdapter wrapping ChatAnthropicVertex with explicit harness-controlled retries."""

    def __init__(
        self,
        *,
        model_name: str | None,
        project: str | None,
        location: str | None,
        api_endpoint: str | None = None,
        access_token: str | None = None,
        timeout_seconds: float | None = None,
        async_http_client: Any | None = None,
    ) -> None:
        clean_model, clean_project, clean_location, clean_endpoint = _validate_vertex_config(
            model_name=model_name,
            project=project,
            location=location,
            api_endpoint=api_endpoint,
        )
        self._model_name = clean_model
        self._project = clean_project
        self._location = clean_location
        self._api_endpoint = clean_endpoint
        self._timeout_seconds = timeout_seconds

        clean_token = clean_optional_str(access_token)
        self._has_access_token = clean_token is not None

        init_kwargs: dict[str, Any] = {
            "model_name": clean_model,
            "project": clean_project,
            "location": clean_location,
            "api_endpoint": clean_endpoint,
            "access_token": clean_token,
            "max_retries": 0,
            "timeout": timeout_seconds,
        }
        if async_http_client is not None:
            init_kwargs["async_http_client"] = async_http_client

        self._chat_model = ChatAnthropicVertex(**init_kwargs)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        async_http_client: Any | None = None,
    ) -> VertexAnthropicModelAdapter:
        """Construct a VertexAnthropicModelAdapter from application Settings."""
        return cls(
            model_name=settings.anthropic_model,
            project=settings.anthropic_vertex_project_id,
            location=settings.cloud_ml_region,
            api_endpoint=settings.anthropic_vertex_base_url,
            access_token=settings.anthropic_auth_token,
            timeout_seconds=settings.llm_timeout_seconds,
            async_http_client=async_http_client,
        )

    @property
    def provider_name(self) -> str:
        return "anthropic_vertex"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def chat_model(self) -> ChatAnthropicVertex:
        """Return the underlying ChatAnthropicVertex instance."""
        return self._chat_model

    def __repr__(self) -> str:
        return (
            "VertexAnthropicModelAdapter("
            f"model_name={self._model_name!r}, "
            f"project={self._project!r}, "
            f"location={self._location!r}, "
            f"api_endpoint={self._api_endpoint!r}, "
            f"auth_token_configured={self._has_access_token}, "
            "max_retries=0)"
        )

    async def ainvoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[Any] = (),
        callbacks: Sequence[Any] = (),
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        runnable: Any = (
            self._chat_model.bind_tools(list(tools)) if tools else self._chat_model
        )
        config = _build_runnable_config(callbacks)
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )
        coro = runnable.ainvoke(list(messages), config=config)
        ai_message: AIMessage = (
            await asyncio.wait_for(coro, timeout=effective_timeout)
            if effective_timeout is not None
            else await coro
        )
        return _parse_ai_message(ai_message, default_model_name=self._model_name)

    async def aclose(self) -> None:
        """Close underlying async and sync Vertex Anthropic HTTP clients cleanly."""
        chat_dict = getattr(self._chat_model, "__dict__", {})
        async_client = chat_dict.get("async_client")
        if async_client is not None:
            close_async = getattr(async_client, "close", None)
            if callable(close_async):
                result = close_async()
                if inspect.isawaitable(result):
                    await result
        sync_client = chat_dict.get("client")
        if sync_client is not None:
            close_sync = getattr(sync_client, "close", None)
            if callable(close_sync):
                close_sync()


def _build_runnable_config(callbacks: Sequence[Any] | Any) -> RunnableConfig | None:
    if not callbacks:
        return None
    if isinstance(callbacks, BaseCallbackManager):
        return {"callbacks": callbacks}
    cb_list = list(callbacks)
    if not cb_list:
        return None
    if len(cb_list) == 1 and isinstance(cb_list[0], BaseCallbackManager):
        return {"callbacks": cb_list[0]}
    return {"callbacks": cb_list}


def _extract_token_usage(message: AIMessage) -> TokenUsage:
    raw_usage: Mapping[str, Any] | None = getattr(message, "usage_metadata", None)
    if not isinstance(raw_usage, Mapping):
        response_meta = getattr(message, "response_metadata", None)
        if isinstance(response_meta, Mapping) and isinstance(response_meta.get("usage"), Mapping):
            raw_usage = response_meta["usage"]

    if not isinstance(raw_usage, Mapping):
        return TokenUsage()

    input_tokens = int(raw_usage.get("input_tokens") or 0)
    output_tokens = int(raw_usage.get("output_tokens") or 0)
    total_raw = raw_usage.get("total_tokens")
    total_tokens = int(total_raw) if total_raw is not None else input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _extract_model_name(message: AIMessage, *, default_model_name: str) -> str:
    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, Mapping):
        for key in ("model_name", "model"):
            val = response_meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return default_model_name


def _extract_content_parts(raw_content: Any) -> tuple[list[str], str]:
    """Split AIMessage.content into thinking fragments and combined text."""
    if isinstance(raw_content, str):
        return [], raw_content
    if not isinstance(raw_content, list):
        return [], str(raw_content) if raw_content is not None else ""

    thinking_parts: list[str] = []
    text_parts: list[str] = []
    for block in raw_content:
        if isinstance(block, str):
            if block.strip():
                text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "thinking":
            thinking = block.get("thinking")
            if isinstance(thinking, str) and thinking.strip():
                thinking_parts.append(thinking.strip())
        elif block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                text_parts.append(text)
    return thinking_parts, "\n".join(text_parts)


def _extract_invalid_tool_call_reasons(message: AIMessage) -> list[str]:
    reasons: list[str] = []
    raw_invalid = getattr(message, "invalid_tool_calls", None) or []
    for item in raw_invalid:
        if isinstance(item, Mapping):
            name = str(item.get("name") or "<unknown>").strip() or "<unknown>"
            err = str(item.get("error") or "invalid tool call arguments").strip()
            reasons.append(f"Invalid tool call '{name}': {err}")
        else:
            reasons.append(f"Invalid tool call entry: {item!r}")
    return reasons


def _extract_tool_calls(message: AIMessage) -> tuple[list[ToolCallSpec], list[str]]:
    specs: list[ToolCallSpec] = []
    errors: list[str] = []
    raw_tool_calls = getattr(message, "tool_calls", None) or []
    for idx, call in enumerate(raw_tool_calls):
        if not isinstance(call, Mapping):
            errors.append(f"Tool call at index {idx} is not a mapping")
            continue
        name = str(call.get("name") or "").strip()
        if not name:
            errors.append(f"Tool call at index {idx} is missing a tool name")
            continue
        call_id = str(call.get("id") or f"call_{idx + 1}")
        raw_args = call.get("args")
        if not isinstance(raw_args, Mapping):
            errors.append(
                f"Tool call '{name}' arguments must be a mapping, got {type(raw_args).__name__}"
            )
            continue
        specs.append(ToolCallSpec(id=call_id, name=name, args=dict(raw_args)))

    if specs or errors or not isinstance(message.content, list):
        return specs, errors

    for idx, block in enumerate(message.content):
        if isinstance(block, Mapping) and block.get("type") == "tool_use":
            name = str(block.get("name") or "").strip()
            if not name:
                errors.append(f"Tool use block at index {idx} is missing a tool name")
                continue
            call_id = str(block.get("id") or f"call_{idx + 1}")
            raw_input = block.get("input")
            if not isinstance(raw_input, Mapping):
                errors.append(
                    f"Tool use block '{name}' input must be a mapping, "
                    f"got {type(raw_input).__name__}"
                )
                continue
            specs.append(ToolCallSpec(id=call_id, name=name, args=dict(raw_input)))
    return specs, errors


def _extract_stop_info(message: AIMessage) -> tuple[str | None, dict[str, Any] | None]:
    response_meta = getattr(message, "response_metadata", None)
    if not isinstance(response_meta, Mapping):
        return None, None
    raw_reason = response_meta.get("stop_reason")
    stop_reason = (
        raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    )
    raw_details = response_meta.get("stop_details")
    stop_details = dict(raw_details) if isinstance(raw_details, Mapping) else None
    return stop_reason, stop_details


def _format_refusal_reason(stop_details: Mapping[str, Any] | None) -> str:
    if not stop_details:
        return "Anthropic model refused to respond (stop_reason=refusal)"
    category = str(stop_details.get("category") or "").strip()
    explanation = str(stop_details.get("explanation") or "").strip()
    header = (
        f"Anthropic model refused to respond (stop_reason=refusal, category={category})"
        if category
        else "Anthropic model refused to respond (stop_reason=refusal)"
    )
    return f"{header}: {explanation}" if explanation else header


def _parse_ai_message(message: AIMessage, *, default_model_name: str) -> ModelResponse:
    thinking_parts, combined_text = _extract_content_parts(message.content)
    tag_reasoning, answer = extract_reasoning_and_answer(combined_text)

    stop_reason, stop_details = _extract_stop_info(message)
    invalid_reasons = _extract_invalid_tool_call_reasons(message)
    tool_calls, extraction_errors = _extract_tool_calls(message)

    malformed_reasons: list[str] = []
    if stop_reason == "refusal":
        malformed_reasons.append(_format_refusal_reason(stop_details))
    if stop_reason == "max_tokens":
        malformed_reasons.append(
            "LLM output was truncated because max_tokens was reached before completing the response"
        )
    malformed_reasons.extend(invalid_reasons)
    malformed_reasons.extend(extraction_errors)

    reasoning_parts = list(thinking_parts)
    if tag_reasoning:
        reasoning_parts.append(tag_reasoning)
    elif not malformed_reasons and tool_calls and answer.strip():
        reasoning_parts.append(answer.strip())
    reasoning = "\n".join(reasoning_parts).strip() or None

    usage = _extract_token_usage(message)
    model_name = _extract_model_name(message, default_model_name=default_model_name)
    raw_combined = "\n".join([*thinking_parts, combined_text]).strip() or None
    if malformed_reasons:
        return ModelResponse(
            content=answer,
            reasoning=reasoning,
            tool_calls=[],
            usage=usage,
            raw_content=raw_combined,
            model_name=model_name,
            stop_reason=stop_reason,
            stop_details=stop_details,
            malformed=True,
            malformed_reason="; ".join(malformed_reasons),
        )
    return ModelResponse(
        content=answer,
        reasoning=reasoning,
        tool_calls=tool_calls,
        usage=usage,
        raw_content=raw_combined,
        model_name=model_name,
        stop_reason=stop_reason,
        stop_details=stop_details,
    )
