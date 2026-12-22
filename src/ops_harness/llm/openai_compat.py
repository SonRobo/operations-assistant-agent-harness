"""Production LLM adapter backed by ChatOpenAI (OpenAI & OpenAI-compatible endpoints)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from langchain_core.callbacks import BaseCallbackManager
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, ValidationError

from ops_harness.config import Settings
from ops_harness.domain.errors import ConfigurationError
from ops_harness.domain.models import clean_optional_str
from ops_harness.llm.base import (
    ModelResponse,
    TokenUsage,
    ToolCallSpec,
    extract_reasoning_and_answer,
)

_LOCAL_NO_KEY_PLACEHOLDER = "local-no-key"
_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _redact_base_url(url: str | None) -> str | None:
    if url is None:
        return None
    parsed = urlparse(url)
    if parsed.username is None and parsed.password is None:
        return url
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    port = f":{parsed.port}" if parsed.port is not None else ""
    return parsed._replace(netloc=f"***@{hostname}{port}").geturl()


def _validate_openai_config(
    *,
    model_name: str | None,
    api_key: str | None,
    base_url: str | None,
) -> tuple[str, str, str | None, bool]:
    """Validate OpenAI / OpenAI-compatible settings and return normalized parameters."""
    clean_model = clean_optional_str(model_name)
    clean_api_key = clean_optional_str(api_key)
    clean_base_url = clean_optional_str(base_url)

    if clean_base_url is not None:
        parsed = urlparse(clean_base_url)
        if (
            any(ch.isspace() for ch in clean_base_url)
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or not parsed.hostname
        ):
            raise ConfigurationError(
                "Invalid OPENAI_BASE_URL: expected an http(s) URL",
                details={"provider": "openai", "env_var": "OPENAI_BASE_URL"},
            )

    missing: list[str] = []
    if clean_model is None:
        missing.append("OPENAI_MODEL")
    if clean_api_key is None and clean_base_url is None:
        missing.append("OPENAI_API_KEY")

    if missing:
        joined = ", ".join(missing)
        raise ConfigurationError(
            f"Missing required configuration for LLM_PROVIDER=openai: {joined}",
            details={"provider": "openai", "missing_env_vars": missing},
        )

    assert clean_model is not None
    has_api_key = clean_api_key is not None
    effective_api_key = clean_api_key if clean_api_key is not None else _LOCAL_NO_KEY_PLACEHOLDER
    return clean_model, effective_api_key, clean_base_url, has_api_key


class OpenAIModelAdapter:
    """ModelAdapter wrapping ChatOpenAI with explicit harness-controlled retries."""

    def __init__(
        self,
        *,
        model_name: str | None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        http_async_client: Any | None = None,
    ) -> None:
        clean_model, effective_api_key, clean_base_url, has_api_key = _validate_openai_config(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
        )
        self._model_name = clean_model
        self._base_url = clean_base_url
        self._timeout_seconds = timeout_seconds
        self._has_api_key = has_api_key

        init_kwargs: dict[str, Any] = {
            "model": clean_model,
            "api_key": SecretStr(effective_api_key),
            "base_url": clean_base_url or _DEFAULT_OPENAI_BASE_URL,
            "max_retries": 0,
            "timeout": timeout_seconds,
        }
        if http_async_client is not None:
            init_kwargs["http_async_client"] = http_async_client

        self._chat_model = ChatOpenAI(**init_kwargs)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_async_client: Any | None = None,
    ) -> OpenAIModelAdapter:
        """Construct an OpenAIModelAdapter from application Settings."""
        return cls(
            model_name=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            http_async_client=http_async_client,
        )

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def chat_model(self) -> ChatOpenAI:
        """Return the underlying ChatOpenAI instance."""
        return self._chat_model

    def __repr__(self) -> str:
        return (
            "OpenAIModelAdapter("
            f"model_name={self._model_name!r}, "
            f"base_url={_redact_base_url(self._base_url)!r}, "
            f"api_key_configured={self._has_api_key}, "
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
        try:
            coro = runnable.ainvoke(list(messages), config=config)
            ai_message: AIMessage = (
                await asyncio.wait_for(coro, timeout=effective_timeout)
                if effective_timeout is not None
                else await coro
            )
        except ValidationError as exc:
            return ModelResponse(
                content="",
                tool_calls=[],
                model_name=self._model_name,
                malformed=True,
                malformed_reason=(
                    f"Invalid tool call payload from OpenAI-compatible model: {exc}"
                ),
            )
        return _parse_ai_message(ai_message, default_model_name=self._model_name)

    async def aclose(self) -> None:
        """Close underlying async and sync OpenAI HTTP clients cleanly."""
        chat_dict = getattr(self._chat_model, "__dict__", {})
        seen_ids: set[int] = set()

        async def _close_attrs(attr_names: tuple[str, ...]) -> BaseException | None:
            first_error: BaseException | None = None
            for attr_name in attr_names:
                client_obj = chat_dict.get(attr_name)
                if client_obj is None or id(client_obj) in seen_ids:
                    continue
                seen_ids.add(id(client_obj))
                close_fn = getattr(client_obj, "close", None) or getattr(
                    client_obj, "aclose", None
                )
                if not callable(close_fn):
                    continue
                try:
                    result = close_fn()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            return first_error

        async_err: BaseException | None = None
        sync_err: BaseException | None = None
        try:
            async_err = await _close_attrs(("root_async_client", "async_client"))
        finally:
            sync_err = await _close_attrs(("root_client", "client"))
        if async_err is not None:
            raise async_err
        if sync_err is not None:
            raise sync_err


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
    if not isinstance(raw_usage, Mapping) or not raw_usage:
        response_meta = getattr(message, "response_metadata", None)
        if isinstance(response_meta, Mapping):
            token_usage = response_meta.get("token_usage") or response_meta.get("usage")
            if isinstance(token_usage, Mapping) and token_usage:
                raw_usage = token_usage

    if not isinstance(raw_usage, Mapping) or not raw_usage:
        return TokenUsage()

    raw_input = raw_usage.get("input_tokens")
    if raw_input is None:
        raw_input = raw_usage.get("prompt_tokens")
    raw_output = raw_usage.get("output_tokens")
    if raw_output is None:
        raw_output = raw_usage.get("completion_tokens")

    input_tokens = int(raw_input or 0)
    output_tokens = int(raw_output or 0)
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


def _extract_content_parts(message: AIMessage) -> tuple[list[str], str]:
    """Split AIMessage content and optional reasoning_content into reasoning fragments and text."""
    reasoning_parts: list[str] = []
    additional_kwargs = getattr(message, "additional_kwargs", None)
    if isinstance(additional_kwargs, Mapping):
        extra_reasoning = additional_kwargs.get("reasoning_content")
        if isinstance(extra_reasoning, str) and extra_reasoning.strip():
            reasoning_parts.append(extra_reasoning.strip())

    raw_content = message.content
    if isinstance(raw_content, str):
        return reasoning_parts, raw_content
    if not isinstance(raw_content, list):
        return reasoning_parts, str(raw_content) if raw_content is not None else ""

    text_parts: list[str] = []
    for block in raw_content:
        if isinstance(block, str):
            if block.strip():
                text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type in {"reasoning", "thinking", "summary_text"}:
            body = (
                block.get("reasoning")
                or block.get("thinking")
                or block.get("summary_text")
                or block.get("text")
            )
            if isinstance(body, str) and body.strip():
                reasoning_parts.append(body.strip())
            summary = block.get("summary")
            if isinstance(summary, list):
                for item in summary:
                    if isinstance(item, Mapping):
                        summary_text = item.get("summary_text") or item.get("text")
                        if isinstance(summary_text, str) and summary_text.strip():
                            reasoning_parts.append(summary_text.strip())
                    elif isinstance(item, str) and item.strip():
                        reasoning_parts.append(item.strip())
        elif block_type in {"text", "output_text"}:
            text = block.get("text")
            if isinstance(text, str) and text:
                text_parts.append(text)
    return reasoning_parts, "\n".join(text_parts)


def _extract_refusals(message: AIMessage) -> list[str]:
    refusals: list[str] = []
    additional_kwargs = getattr(message, "additional_kwargs", None)
    if isinstance(additional_kwargs, Mapping):
        raw_refusal = additional_kwargs.get("refusal")
        if isinstance(raw_refusal, str) and raw_refusal.strip():
            refusals.append(raw_refusal.strip())

    raw_content = message.content
    if isinstance(raw_content, list):
        for block in raw_content:
            if isinstance(block, Mapping) and block.get("type") == "refusal":
                detail = block.get("refusal") or block.get("text") or block.get("message")
                if isinstance(detail, str) and detail.strip():
                    refusals.append(detail.strip())
                else:
                    refusals.append("OpenAI-compatible model returned a refusal content block")
    return refusals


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
    return specs, errors


def _extract_finish_reason(message: AIMessage) -> tuple[str | None, str | None]:
    response_meta = getattr(message, "response_metadata", None)
    if not isinstance(response_meta, Mapping):
        return None, None
    raw_reason = response_meta.get("finish_reason")
    finish_reason = (
        raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    )
    raw_norm = response_meta.get("normalized_finish_reason")
    normalized_reason = (
        raw_norm.strip() if isinstance(raw_norm, str) and raw_norm.strip() else None
    )
    return finish_reason, normalized_reason


def _parse_ai_message(message: AIMessage, *, default_model_name: str) -> ModelResponse:
    extra_reasoning_parts, combined_text = _extract_content_parts(message)
    tag_reasoning, answer = extract_reasoning_and_answer(combined_text)

    finish_reason, normalized_finish_reason = _extract_finish_reason(message)
    stop_reason: str | None = finish_reason
    invalid_reasons = _extract_invalid_tool_call_reasons(message)
    tool_calls, extraction_errors = _extract_tool_calls(message)
    refusal_details = _extract_refusals(message)

    malformed_reasons: list[str] = []
    if finish_reason == "length":
        stop_reason = "max_tokens"
        malformed_reasons.append(
            "LLM output was truncated because max_tokens was reached before completing the "
            "response (finish_reason=length)"
        )
    elif (
        finish_reason in {"content_filter", "refusal"}
        or normalized_finish_reason == "refusal"
        or refusal_details
    ):
        stop_reason = "refusal"
        if refusal_details:
            joined_refusal = "; ".join(dict.fromkeys(refusal_details))
            suffix = (
                f" (finish_reason={finish_reason})" if finish_reason == "content_filter" else ""
            )
            malformed_reasons.append(
                f"OpenAI-compatible model refused response{suffix}: {joined_refusal}"
            )
        elif finish_reason == "content_filter":
            malformed_reasons.append(
                "OpenAI-compatible model filtered/refused response (finish_reason=content_filter)"
            )
        else:
            malformed_reasons.append(
                "OpenAI-compatible model refused response (stop_reason=refusal)"
            )
    malformed_reasons.extend(invalid_reasons)
    malformed_reasons.extend(extraction_errors)

    reasoning_parts = list(extra_reasoning_parts)
    if tag_reasoning:
        reasoning_parts.append(tag_reasoning)
    elif not malformed_reasons and tool_calls and answer.strip():
        reasoning_parts.append(answer.strip())
    reasoning = "\n".join(reasoning_parts).strip() or None

    usage = _extract_token_usage(message)
    model_name = _extract_model_name(message, default_model_name=default_model_name)
    raw_combined = "\n".join([*extra_reasoning_parts, combined_text]).strip() or None

    if malformed_reasons:
        return ModelResponse(
            content=answer,
            reasoning=reasoning,
            tool_calls=[],
            usage=usage,
            raw_content=raw_combined,
            model_name=model_name,
            stop_reason=stop_reason,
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
    )
