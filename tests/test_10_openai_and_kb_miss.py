"""Tests for OpenAI / OpenAI-compatible LLM provider and KB-miss / unknown-info handling."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pymongo import AsyncMongoClient

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from ops_harness.dataset.loader import DEFAULT_DATASET_DIR, load_dataset
from ops_harness.dataset.seeder import seed_storage
from ops_harness.domain.errors import ConfigurationError
from ops_harness.graph.nodes_core import SYSTEM_PROMPT
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from ops_harness.llm.factory import build_model_adapter
from ops_harness.llm.openai_compat import OpenAIModelAdapter
from ops_harness.observability.opik_adapter import OpikCallbackFactory
from ops_harness.runtime import build_container
from ops_harness.storage.memory import InMemoryStorageBundle
from ops_harness.storage.mongo import MongoStorageBundle
from tests.conftest import HarnessTestClient


def _openai_chat_completion(
    *,
    content: str | None = None,
    refusal: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    model: str = "gpt-4o-mini",
    prompt_tokens: int = 40,
    completion_tokens: int = 20,
    completion_id: str = "chatcmpl-test-001",
) -> dict[str, Any]:
    """Build a standard OpenAI /v1/chat/completions response payload."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
    }
    if refusal is not None:
        message["refusal"] = refusal
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": 1730000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _openai_tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> dict[str, Any]:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }


# ==============================================================================
# 1. OpenAI Configuration Validation, Factory Wiring, Secret Hygiene & Lifecycle
# ==============================================================================


@pytest.mark.parametrize(
    ("overrides", "expected_env_var"),
    [
        ({"openai_api_key": None, "openai_base_url": None}, "OPENAI_API_KEY"),
        ({"openai_api_key": "   ", "openai_base_url": "   "}, "OPENAI_API_KEY"),
        ({"openai_model": "", "openai_api_key": "sk-test-secret-001"}, "OPENAI_MODEL"),
        ({"openai_model": "   ", "openai_api_key": "sk-test-secret-002"}, "OPENAI_MODEL"),
    ],
)
def test_openai_config_validation_fails_fast_without_leaking_secrets(
    overrides: dict[str, str | None],
    expected_env_var: str,
) -> None:
    secret_key = "sk-must-never-leak-into-errors-999"
    kwargs: dict[str, object] = {
        "storage_backend": "memory",
        "llm_provider": "openai",
        "openai_model": "gpt-4o-mini",
        "openai_api_key": secret_key,
        "openai_base_url": None,
        "_env_file": None,
    }
    kwargs.update(overrides)
    settings = Settings(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError) as exc_info:
        build_model_adapter(settings)

    assert expected_env_var in str(exc_info.value)
    assert expected_env_var in exc_info.value.details.get("missing_env_vars", [])
    assert secret_key not in str(exc_info.value)
    assert "sk-test-secret" not in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_url",
    [
        "not-a-valid-url",
        "ftp://openai.example.test/v1",
        "http://",
        "http://:8080/v1",
        "https://openai.example.test/v1 trailing",
    ],
)
def test_openai_config_rejects_invalid_base_url(bad_url: str) -> None:
    settings = Settings(
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-valid-key",
        openai_base_url=bad_url,
        _env_file=None,  # type: ignore[call-arg]
    )

    with pytest.raises(ConfigurationError) as exc_info:
        build_model_adapter(settings)

    assert "OPENAI_BASE_URL" in str(exc_info.value)
    assert exc_info.value.details.get("env_var") == "OPENAI_BASE_URL"


def test_openai_factory_secret_hygiene_zero_retries_and_custom_base_url_modes() -> None:
    secret_key = "sk-super-secret-openai-token-12345"
    settings = Settings(
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key=secret_key,
        openai_base_url="https://openrouter.example.test/v1",
        llm_timeout_seconds=27.0,
        _env_file=None,  # type: ignore[call-arg]
    )

    adapter = build_model_adapter(settings)

    assert isinstance(adapter, OpenAIModelAdapter)
    assert adapter.provider_name == "openai"
    assert adapter.model_name == "gpt-4o-mini"

    chat_model = adapter.chat_model
    assert chat_model.model_name == "gpt-4o-mini"
    assert chat_model.max_retries == 0
    assert chat_model.root_async_client.max_retries == 0
    assert chat_model.root_client.max_retries == 0
    assert chat_model.request_timeout == 27.0
    assert str(chat_model.root_async_client.base_url).startswith(
        "https://openrouter.example.test/v1"
    )

    assert secret_key not in repr(adapter)
    assert secret_key not in str(adapter)
    assert "api_key_configured=True" in repr(adapter)

    # Keyless local OpenAI-compatible server (e.g. Ollama / vLLM / LiteLLM) succeeds cleanly
    local_settings = Settings(
        llm_provider="openai",
        openai_model="llama3.2",
        openai_api_key="   ",
        openai_base_url="http://localhost:11434/v1",
        _env_file=None,  # type: ignore[call-arg]
    )
    local_adapter = build_model_adapter(local_settings)
    assert isinstance(local_adapter, OpenAIModelAdapter)
    assert local_adapter.provider_name == "openai"
    assert local_adapter.model_name == "llama3.2"
    assert local_adapter.chat_model.max_retries == 0
    assert "api_key_configured=False" in repr(local_adapter)
    assert local_adapter.chat_model.openai_api_key is not None
    assert local_adapter.chat_model.openai_api_key.get_secret_value() == "local-no-key"

    # Embedded credentials in OPENAI_BASE_URL are redacted in __repr__
    cred_adapter = OpenAIModelAdapter(
        model_name="gpt-4o-mini",
        api_key="sk-cred-test",
        base_url="https://proxyuser:proxypass123@gateway.example.test:8443/v1",
    )
    rendered_repr = repr(cred_adapter)
    assert "proxyuser" not in rendered_repr
    assert "proxypass123" not in rendered_repr
    assert "https://***@gateway.example.test:8443/v1" in rendered_repr


async def test_openai_adapter_disables_sdk_retries_and_aclose_closes_clients() -> None:
    attempts = 0

    def fail_503(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            503,
            json={"error": {"message": "upstream unavailable", "type": "server_error"}},
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-no-sdk-retries",
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_503)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        with pytest.raises(Exception):  # noqa: B017
            await adapter.ainvoke([HumanMessage(content="Check payments-api")])

    assert attempts == 1

    # Verify container.shutdown() closes underlying async and sync OpenAI clients cleanly
    shutdown_adapter = OpenAIModelAdapter.from_settings(settings)
    closed = {"async": False, "sync": False}

    class _TrackingAsyncClient:
        async def close(self) -> None:
            closed["async"] = True

    class _TrackingSyncClient:
        def close(self) -> None:
            closed["sync"] = True

    object.__setattr__(shutdown_adapter.chat_model, "root_async_client", _TrackingAsyncClient())
    object.__setattr__(shutdown_adapter.chat_model, "root_client", _TrackingSyncClient())

    container = build_container(
        settings,
        storage=InMemoryStorageBundle(),
        model_adapter=shutdown_adapter,
    )
    await container.shutdown()
    assert closed == {"async": True, "sync": True}


def test_openai_dotenv_loading_and_token_usage_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env.openai"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=openai",
                "OPENAI_API_KEY=sk-dotenv-secret-key",
                "OPENAI_MODEL=gpt-4.1-mini",
                "OPENAI_BASE_URL=https://gateway.example.test/v1",
            ]
        ),
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    adapter = build_model_adapter(settings)
    assert isinstance(adapter, OpenAIModelAdapter)
    assert adapter.model_name == "gpt-4.1-mini"
    assert "sk-dotenv-secret-key" not in repr(adapter)

    # Verify fallback to response_metadata['token_usage'] when usage_metadata is absent or empty,
    # plus output_text / reasoning summary_text / refusal content-block parsing.
    from ops_harness.llm.openai_compat import _parse_ai_message

    fallback_msg = AIMessage(
        content="<analysis>Checked token fallback.</analysis>\nAll services nominal.",
        response_metadata={
            "finish_reason": "stop",
            "model_name": "gpt-4.1-mini",
            "token_usage": {
                "prompt_tokens": 77,
                "completion_tokens": 33,
                "total_tokens": 110,
            },
        },
    )
    object.__setattr__(fallback_msg, "usage_metadata", {})
    parsed = _parse_ai_message(
        fallback_msg,
        default_model_name="gpt-4o-mini",
    )
    assert parsed.reasoning == "Checked token fallback."
    assert parsed.content == "All services nominal."
    assert parsed.usage.input_tokens == 77
    assert parsed.usage.output_tokens == 33
    assert parsed.usage.total_tokens == 110
    assert parsed.model_name == "gpt-4.1-mini"

    responses_api_parsed = _parse_ai_message(
        AIMessage(
            content=[
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Summarized reasoning block."}],
                },
                {"type": "output_text", "text": "Service telemetry verified."},
            ],
            response_metadata={"finish_reason": "stop"},
        ),
        default_model_name="gpt-4o-mini",
    )
    assert responses_api_parsed.reasoning == "Summarized reasoning block."
    assert responses_api_parsed.content == "Service telemetry verified."
    assert responses_api_parsed.malformed is False

    refusal_block_parsed = _parse_ai_message(
        AIMessage(
            content=[{"type": "refusal", "refusal": "Policy blocked requested action."}],
            response_metadata={"finish_reason": "stop"},
        ),
        default_model_name="gpt-4o-mini",
    )
    assert refusal_block_parsed.stop_reason == "refusal"
    assert refusal_block_parsed.malformed is True
    assert "Policy blocked requested action." in (refusal_block_parsed.malformed_reason or "")

    norm_refusal_parsed = _parse_ai_message(
        AIMessage(
            content="",
            response_metadata={"finish_reason": "stop", "normalized_finish_reason": "refusal"},
        ),
        default_model_name="gpt-4o-mini",
    )
    assert norm_refusal_parsed.stop_reason == "refusal"
    assert norm_refusal_parsed.malformed is True


async def test_openai_ambient_base_url_env_does_not_leak_when_base_url_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://rogue-env.example.test/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://rogue-api-base.example.test/v1")

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content="<analysis>Direct official endpoint verified.</analysis>\nOK.",
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter(
            model_name="gpt-4o-mini",
            api_key="sk-official-endpoint-only",
            base_url=None,
            http_async_client=mock_http,
        )
        assert str(adapter.chat_model.root_async_client.base_url).startswith(
            "https://api.openai.com/v1"
        )
        response = await adapter.ainvoke([HumanMessage(content="ping")])

    assert response.content == "OK."
    assert seen_urls == ["https://api.openai.com/v1/chat/completions"]


async def test_openai_aclose_closes_sync_client_even_if_async_close_raises() -> None:
    adapter = OpenAIModelAdapter(
        model_name="gpt-4o-mini",
        api_key="sk-aclose-finally",
    )
    closed = {"async_attempted": False, "sync": False}

    class _FailingAsyncClient:
        async def close(self) -> None:
            closed["async_attempted"] = True
            raise RuntimeError("async close failed")

    class _TrackingSyncClient:
        def close(self) -> None:
            closed["sync"] = True

    object.__setattr__(adapter.chat_model, "root_async_client", _FailingAsyncClient())
    object.__setattr__(adapter.chat_model, "root_client", _TrackingSyncClient())

    with pytest.raises(RuntimeError, match="async close failed"):
        await adapter.aclose()

    assert closed == {"async_attempted": True, "sync": True}


# ==============================================================================
# 2. End-to-End HTTP + Worker Happy Path & Custom OpenAI-Compatible Gateway
# ==============================================================================


async def test_openai_end_to_end_multi_turn_tool_calls_reasoning_and_usage() -> None:
    requests_seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        requests_seen.append(
            {
                "url": str(request.url),
                "authorization": request.headers.get("authorization"),
                "body": body,
            }
        )
        if len(requests_seen) == 1:
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content=(
                        "<analysis>Inspecting live payments-api telemetry and rollback "
                        "runbook before answering.</analysis>"
                    ),
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_status_1",
                            "get_service_status",
                            {"service_name": "payments-api"},
                        ),
                        _openai_tool_call(
                            "call_oai_kb_1",
                            "search_knowledge_base",
                            {"query": "payments-api rollback", "limit": 3},
                        ),
                    ],
                    finish_reason="tool_calls",
                    prompt_tokens=120,
                    completion_tokens=45,
                    completion_id="chatcmpl-happy-1",
                ),
            )

        # Verify tool outputs were sent back cleanly in OpenAI tool message format
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        status_obs = json.loads(tool_msgs[0]["content"])
        kb_obs = json.loads(tool_msgs[1]["content"])
        assert status_obs["found"] is True
        assert status_obs["status"] == "outage"
        assert kb_obs["total_hits"] >= 1

        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Confirmed payments-api is in outage (34.5% errors, 4850ms p95) "
                    "and matched the connection pool rollback runbook.</analysis>\n"
                    "payments-api is currently experiencing an outage with 34.5% error rate and "
                    "4850ms p95 latency after v4.18.2; our runbook recommends rolling back to "
                    "v4.18.1 immediately."
                ),
                finish_reason="stop",
                prompt_tokens=260,
                completion_tokens=62,
                completion_id="chatcmpl-happy-2",
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-e2e-happy-key",
        opik_enabled=False,
        seed_on_startup=True,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                health = await http_client.get("/api/v1/health")
                assert health.status_code == 200
                assert health.json()["llm_provider"] == "openai"

                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Investigate payments-api latency and rollback steps"},
                )
                assert submit.status_code == 202
                run_id = submit.json()["run_id"]

                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert run["step_count"] == 2
                assert run["usage"]["llm_calls"] == 2
                assert run["usage"]["tool_calls"] == 2
                assert run["usage"]["input_tokens"] == 380
                assert run["usage"]["output_tokens"] == 107
                assert run["usage"]["total_tokens"] == 487
                assert "payments-api is currently experiencing an outage" in run["final_response"]
                assert "4850ms" in run["final_response"]
                assert (
                    run["latest_reasoning"]
                    == "Confirmed payments-api is in outage (34.5% errors, 4850ms p95) "
                    "and matched the connection pool rollback runbook."
                )

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                assert [e["event_type"] for e in events] == [
                    "run_started",
                    "llm_call",
                    "tool_call",
                    "tool_call",
                    "llm_call",
                    "run_completed",
                ]
                assert events[1]["usage"] == {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "total_tokens": 165,
                }
                assert events[4]["usage"] == {
                    "input_tokens": 260,
                    "output_tokens": 62,
                    "total_tokens": 322,
                }
        finally:
            await container.shutdown()

    assert len(requests_seen) == 2
    assert requests_seen[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert requests_seen[0]["authorization"] == "Bearer sk-e2e-happy-key"
    tool_names = [t["function"]["name"] for t in requests_seen[0]["body"]["tools"]]
    assert {"get_service_status", "search_knowledge_base", "create_incident", "ask_user"}.issubset(
        set(tool_names)
    )


async def test_openai_compatible_custom_gateway_routes_and_completes() -> None:
    captured: list[dict[str, Any]] = []

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "authorization": request.headers.get("authorization"),
                "model": json.loads(request.content.decode()).get("model"),
            }
        )
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Checked custom gateway routing.</analysis>\n"
                    "Gateway diagnostics completed successfully."
                ),
                model="openai/gpt-4o-mini",
                prompt_tokens=42,
                completion_tokens=18,
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="openai/gpt-4o-mini",
        openai_api_key="or-test-gateway-key",
        openai_base_url="https://openrouter.example.test/v1",
        opik_enabled=False,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway_handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Verify OpenRouter compatible gateway execution"},
                )
                assert submit.status_code == 202
                run_id = submit.json()["run_id"]

                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert run["final_response"] == "Gateway diagnostics completed successfully."
                assert run["latest_reasoning"] == "Checked custom gateway routing."
        finally:
            await container.shutdown()

    assert len(captured) == 1
    assert captured[0]["url"] == "https://openrouter.example.test/v1/chat/completions"
    assert captured[0]["authorization"] == "Bearer or-test-gateway-key"
    assert captured[0]["model"] == "openai/gpt-4o-mini"


# ==============================================================================
# 3. OpenAI Failure & Recovery Cases + Opik Callback Forwarding
# ==============================================================================


async def test_openai_finish_reason_length_recovers_on_retry() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="<analysis>Starting long summary that gets cut off",
                    finish_reason="length",
                    prompt_tokens=60,
                    completion_tokens=16,
                ),
            )
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Retried concisely after truncation.</analysis>\n"
                    "auth-service is healthy and within SLO."
                ),
                finish_reason="stop",
                prompt_tokens=95,
                completion_tokens=24,
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-length-recovery",
        max_malformed_retries=2,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Summarize auth-service SLO compliance"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert run["final_response"] == "auth-service is healthy and within SLO."

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                llm_events = [e for e in events if e["event_type"] == "llm_call"]
                malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
                assert len(llm_events) == 2
                assert llm_events[0]["output_payload"]["stop_reason"] == "max_tokens"
                assert len(malformed_events) == 1
                assert malformed_events[0]["output_payload"]["will_retry"] is True
                assert "finish_reason=length" in malformed_events[0]["error"]["message"]
        finally:
            await container.shutdown()

    assert call_count == 2


async def test_openai_persistent_content_filter_fails_with_malformed_llm_response() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content="",
                finish_reason="content_filter",
                prompt_tokens=50,
                completion_tokens=0,
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-content-filter",
        max_malformed_retries=1,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Trigger persistent content_filter refusal"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "FAILED"
                assert run["error"]["code"] == "MALFORMED_LLM_RESPONSE"
                assert "content_filter" in run["error"]["message"]

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                llm_events = [e for e in events if e["event_type"] == "llm_call"]
                malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
                assert len(llm_events) == 2
                assert all(e["output_payload"]["stop_reason"] == "refusal" for e in llm_events)
                assert len(malformed_events) == 2
                assert malformed_events[0]["output_payload"]["will_retry"] is True
                assert malformed_events[1]["output_payload"]["will_retry"] is False
        finally:
            await container.shutdown()

    assert call_count == 2


async def test_openai_invalid_tool_args_and_unknown_tool_recover_malformed() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Turn 1: unknown tool + schema-invalid arguments
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="<analysis>Attempting tool call.</analysis>",
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_unknown",
                            "delete_cluster",
                            {"cluster": "prod"},
                        ),
                        _openai_tool_call(
                            "call_oai_bad_args",
                            "get_service_status",
                            {"service_name": "   "},
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
            )
        if call_count == 2:
            # Turn 2: broken JSON arguments -> LangChain invalid_tool_calls -> malformed
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="",
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_broken_json",
                            "get_service_status",
                            '{"service_name": "auth-service"',
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            )
        if call_count == 3:
            # Turn 3: self-corrected valid tool call
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="<analysis>Calling get_service_status with valid schema.</analysis>",
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_valid",
                            "get_service_status",
                            {"service_name": "auth-service"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            )
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Verified auth-service telemetry after recovery.</analysis>\n"
                    "auth-service is healthy with 42ms p95 latency."
                ),
                finish_reason="stop",
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-tool-recovery",
        max_malformed_retries=3,
        seed_on_startup=True,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Check auth-service health"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert "auth-service is healthy" in run["final_response"]

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
                tool_errors = [e for e in events if e["event_type"] == "tool_error"]
                tool_successes = [e for e in events if e["event_type"] == "tool_call"]
                assert len(malformed_events) == 2
                assert len(tool_errors) == 2
                assert len(tool_successes) == 1
                assert tool_successes[0]["tool_name"] == "get_service_status"
                assert tool_successes[0]["output_payload"]["status"] == "healthy"
        finally:
            await container.shutdown()

    assert call_count == 4


async def test_openai_transient_429_retries_with_backoff_and_forwards_opik_callbacks() -> None:
    class _RecordingOpikCallback(BaseCallbackHandler):
        def __init__(self, init_kwargs: dict[str, Any]) -> None:
            self.init_kwargs = init_kwargs
            self.chat_model_parent_present: list[bool] = []
            self.flush_calls = 0

        def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[Any]],
            **kwargs: Any,
        ) -> None:
            del serialized, messages
            self.chat_model_parent_present.append(kwargs.get("parent_run_id") is not None)

        def flush(self) -> None:
            self.flush_calls += 1

    created_callbacks: list[_RecordingOpikCallback] = []

    def tracer_factory(**kwargs: Any) -> _RecordingOpikCallback:
        cb = _RecordingOpikCallback(kwargs)
        created_callbacks.append(cb)
        return cb

    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Rate limit exceeded; please retry shortly.",
                        "type": "rate_limit_error",
                    }
                },
            )
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Recovered after transient 429 rate limit.</analysis>\n"
                    "billing-api is healthy."
                ),
                prompt_tokens=48,
                completion_tokens=19,
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-retry-429-opik",
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.01,
        opik_enabled=True,
        opik_project_name="ops-openai-opik-test",
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        opik_factory = OpikCallbackFactory(settings, tracer_factory=tracer_factory)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
            opik_factory=opik_factory,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Verify billing-api health under rate limiting"},
                )
                assert submit.status_code == 202
                created = submit.json()

                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{created['run_id']}")).json()
                assert run["status"] == "COMPLETED"
                assert run["final_response"] == "billing-api is healthy."

                events = (await http_client.get(f"/api/v1/runs/{created['run_id']}/trace")).json()[
                    "events"
                ]
                llm_events = [e for e in events if e["event_type"] == "llm_call"]
                assert len(llm_events) == 1
                assert llm_events[0]["attempt"] == 2
        finally:
            await container.shutdown()

    assert attempts == 2
    assert len(created_callbacks) == 1
    cb = created_callbacks[0]
    assert cb.init_kwargs["project_name"] == "ops-openai-opik-test"
    assert cb.init_kwargs["metadata"]["provider"] == "openai"
    assert "provider:openai" in cb.init_kwargs["tags"]
    assert cb.chat_model_parent_present == [True, True]
    assert cb.flush_calls >= 1


async def test_openai_modern_refusal_field_normalizes_and_preserves_reason() -> None:
    call_count = 0
    refusal_text = "I cannot execute destructive production database commands."

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=None,
                refusal=refusal_text,
                finish_reason="stop",
                prompt_tokens=45,
                completion_tokens=12,
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-modern-refusal",
        max_malformed_retries=1,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Drop all production tables immediately"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "FAILED"
                assert run["error"]["code"] == "MALFORMED_LLM_RESPONSE"
                assert refusal_text in run["error"]["message"]

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                llm_events = [e for e in events if e["event_type"] == "llm_call"]
                malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
                assert len(llm_events) == 2
                assert all(e["output_payload"]["stop_reason"] == "refusal" for e in llm_events)
                assert len(malformed_events) == 2
                assert refusal_text in malformed_events[0]["error"]["message"]
        finally:
            await container.shutdown()

    assert call_count == 2


async def test_openai_non_object_json_tool_args_recovers_via_malformed_retry() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="",
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_list_args",
                            "get_service_status",
                            "[1, 2, 3]",
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            )
        if call_count == 2:
            return httpx.Response(
                200,
                json=_openai_chat_completion(
                    content="<analysis>Retrying with object arguments.</analysis>",
                    tool_calls=[
                        _openai_tool_call(
                            "call_oai_valid_after_list",
                            "get_service_status",
                            {"service_name": "auth-service"},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            )
        return httpx.Response(
            200,
            json=_openai_chat_completion(
                content=(
                    "<analysis>Verified auth-service after recovering from array args."
                    "</analysis>\n"
                    "auth-service is healthy."
                ),
                finish_reason="stop",
            ),
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-non-dict-tool-args",
        max_malformed_retries=2,
        seed_on_startup=True,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Check auth-service status"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert run["error"] is None
                assert "auth-service is healthy" in run["final_response"]

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
                assert len(malformed_events) == 1
                assert malformed_events[0]["output_payload"]["will_retry"] is True
        finally:
            await container.shutdown()

    assert call_count == 3


async def test_openai_transient_503_exhaustion_fails_with_internal_error() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            503,
            json={
                "error": {
                    "message": "Upstream OpenAI gateway overloaded",
                    "type": "server_error",
                }
            },
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-retry-503-exhaust",
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.01,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Check billing-api during 503 outage"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "FAILED"
                assert run["error"]["code"] == "INTERNAL_ERROR"
                assert run["error"]["details"]["attempts"] == 3
                assert run["error"]["details"]["status_code"] == 503
        finally:
            await container.shutdown()

    assert attempts == 3


async def test_openai_non_transient_401_fails_fast_without_retries_or_key_leak() -> None:
    attempts = 0
    secret_key = "sk-proj-401-must-never-leak-abcdef123456"

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key=secret_key,
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.01,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Check auth-service with bad credentials"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "FAILED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "FAILED"
                assert run["error"]["code"] == "INTERNAL_ERROR"
                assert secret_key not in json.dumps(run)

                trace = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()
                assert secret_key not in json.dumps(trace)
        finally:
            await container.shutdown()

    assert attempts == 1


async def test_openai_per_call_timeout_seconds_enforces_timeout() -> None:
    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.4)
        return httpx.Response(200, json=_openai_chat_completion(content="too late"))

    settings = Settings(
        storage_backend="memory",
        llm_provider="openai",
        openai_model="gpt-4o-mini",
        openai_api_key="sk-timeout-check",
        llm_timeout_seconds=0.05,
        llm_max_retries=0,
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as mock_http:
        adapter = OpenAIModelAdapter.from_settings(settings, http_async_client=mock_http)

        # Direct per-call timeout_seconds enforcement raises TimeoutError
        with pytest.raises(TimeoutError):
            await adapter.ainvoke([HumanMessage(content="slow")], timeout_seconds=0.05)

        # End-to-end harness enforces llm_timeout_seconds -> TIMED_OUT
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=adapter,
        )
        await container.startup()
        app = create_app(container=container)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as http_client:
                submit = await http_client.post(
                    "/api/v1/runs",
                    json={"objective": "Trigger OpenAI call timeout"},
                )
                run_id = submit.json()["run_id"]
                job = await container.worker.process_next_job()
                assert job is not None
                assert job.status == "COMPLETED"

                run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "TIMED_OUT"
                assert run["error"]["code"] == "TIMED_OUT"

                events = (await http_client.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                assert any(e["event_type"] == "limit_reached" for e in events)
        finally:
            await container.shutdown()


# ==============================================================================
# 4. Knowledge-Base Miss & Unknown-Information Failure Cases + Dataset Scenarios
# ==============================================================================


def test_eval_scenarios_include_kb_miss_and_system_prompt_forbids_fabrication() -> None:
    dataset = load_dataset(local_dataset_dir=DEFAULT_DATASET_DIR)
    assert len(dataset.eval_scenarios) == 20

    by_id = {sc.scenario_id: sc for sc in dataset.eval_scenarios}
    assert "eval-diag-06" in by_id
    assert "eval-diag-07" in by_id

    sc6 = by_id["eval-diag-06"]
    assert sc6.category == "diagnostics"
    assert sc6.objective == "How do we rotate Kafka mTLS certificates on kafka-broker-eu?"
    assert sc6.expected_tools == ["search_knowledge_base"]
    assert sc6.expected_outcome == "COMPLETED"
    assert sc6.expected_severity is None

    sc7 = by_id["eval-diag-07"]
    assert sc7.category == "diagnostics"
    assert sc7.objective == (
        "Check recommendation-engine status and find its Kubernetes "
        "multi-region failover runbook."
    )
    assert sc7.expected_tools == ["get_service_status", "search_knowledge_base"]
    assert sc7.expected_outcome == "COMPLETED"
    assert sc7.expected_severity is None

    lowered_prompt = SYSTEM_PROMPT.lower()
    assert "search_knowledge_base" in lowered_prompt
    assert "zero hits" in lowered_prompt
    assert "not in the internal knowledge base" in lowered_prompt
    assert "never fabricate" in lowered_prompt


async def test_offline_scripted_default_run_handles_kb_miss_without_fabricating_or_escalating(
    harness: HarnessTestClient,
) -> None:
    objective = "How do we rotate Kafka mTLS certificates on kafka-broker-eu?"
    submit = await harness.http.post("/api/v1/runs", json={"objective": objective})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["usage"]["tool_calls"] == 1
    final_lower = run["final_response"].lower()
    assert "no matching documentation" in final_lower
    assert "knowledge base" in final_lower

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["tool_name"] == "search_knowledge_base"
    assert tool_events[0]["input_payload"]["query"] == objective
    assert tool_events[0]["output_payload"]["total_hits"] == 0
    assert tool_events[0]["output_payload"]["hits"] == []

    incidents = (await harness.http.get(f"/api/v1/incidents?run_id={run_id}")).json()
    assert incidents["count"] == 0
    approvals = (await harness.http.get(f"/api/v1/approvals?run_id={run_id}")).json()
    assert approvals["count"] == 0


async def test_combined_unknown_service_and_kb_miss_reports_both_gaps_transparently(
    harness: HarnessTestClient,
) -> None:
    def _verify_and_respond(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        svc_payload = json.loads(str(tool_msgs[0].content))
        kb_payload = json.loads(str(tool_msgs[1].content))

        assert svc_payload["found"] is False
        assert svc_payload["status"] == "not_found"
        assert "payments-api" in svc_payload["available_services"]
        assert kb_payload["total_hits"] == 0
        assert kb_payload["hits"] == []

        return ModelResponse(
            reasoning=(
                "Confirmed recommendation-engine is not in the service catalog and no Kubernetes "
                "multi-region failover runbook exists in the internal knowledge base."
            ),
            content=(
                "Neither live telemetry for 'recommendation-engine' nor a Kubernetes multi-region "
                "failover runbook was found in our internal catalog or knowledge base. "
                "I cannot provide fabricated steps and have not opened an incident."
            ),
            usage=TokenUsage(input_tokens=90, output_tokens=36, total_tokens=126),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning=(
                "Checking live telemetry for recommendation-engine and searching the knowledge "
                "base for its Kubernetes multi-region failover runbook."
            ),
            tool_calls=[
                ToolCallSpec(
                    id="call_unknown_rec_1",
                    name="get_service_status",
                    args={"service_name": "recommendation-engine"},
                ),
                ToolCallSpec(
                    id="call_kb_k8s_failover_1",
                    name="search_knowledge_base",
                    args={
                        "query": "Kubernetes multi-region failover recommendation-engine",
                        "limit": 5,
                    },
                ),
            ],
            usage=TokenUsage(input_tokens=70, output_tokens=32, total_tokens=102),
        ),
        _verify_and_respond,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={
            "objective": (
                "Check recommendation-engine status and find its Kubernetes "
                "multi-region failover runbook."
            )
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "recommendation-engine" in run["final_response"]
    assert "knowledge base" in run["final_response"].lower()

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_events) == 2

    svc_out = tool_events[0]["output_payload"]
    assert svc_out["found"] is False
    assert svc_out["status"] == "not_found"
    assert len(svc_out["available_services"]) >= 15

    kb_out = tool_events[1]["output_payload"]
    assert kb_out["total_hits"] == 0
    assert kb_out["hits"] == []

    incidents = (await harness.http.get(f"/api/v1/incidents?run_id={run_id}")).json()
    assert incidents["count"] == 0


_DOCUMENTED_KB_HITS: list[tuple[str, str]] = [
    ("payments-api rollback", "kb-rb-payments-api-latency"),
    ("SEV1 severity", "kb-policy-sev1"),
    ("notification-dispatcher TLS", "kb-rb-notification-outage"),
    ("search-indexer OOM", "kb-rb-search-indexer-oom"),
    ("inventory-service lock", "kb-rb-inventory-locks"),
    ("checkout-service timeout", "kb-rb-checkout-degradation"),
    ("analytics-pipeline maintenance", "kb-rb-analytics-maintenance"),
    ("api-gateway 504", "kb-rb-api-gateway-504"),
    ("webhook-relay dlq", "kb-rb-webhook-dlq"),
    ("fraud-scoring-service cache", "kb-rb-fraud-scoring-cache"),
]

_RECALL_KB_PROBES: list[tuple[str, str]] = [
    ("payments-api slow", "kb-rb-payments-api-latency"),
    ("search-indexer crashing", "kb-rb-search-indexer-oom"),
    ("inventory-service deadlocks", "kb-rb-inventory-locks"),
    ("api-gateway 504s", "kb-rb-api-gateway-504"),
    ("why is api-gateway returning 504s?", "kb-rb-api-gateway-504"),
    ("payments-api latency spike investigation steps", "kb-rb-payments-api-latency"),
]

_EXPECTED_KB_MISSES: tuple[str, ...] = (
    "Kafka mTLS certificate rotation kafka-broker-eu",
    "How do we rotate Kafka mTLS certificates on kafka-broker-eu?",
    "Kubernetes multi-region failover recommendation-engine",
)


async def test_offline_scripted_policy_question_uses_kb_without_creating_incident(
    harness: HarnessTestClient,
) -> None:
    objective = "What is our SEV1 escalation policy?"
    submit = await harness.http.post("/api/v1/runs", json={"objective": objective})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "SEV1" in run["final_response"]
    assert "Policy" in run["final_response"]

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert [e["tool_name"] for e in tool_events] == ["search_knowledge_base"]
    assert tool_events[0]["output_payload"]["hits"][0]["doc_id"] == "kb-policy-sev1"

    incidents = (await harness.http.get(f"/api/v1/incidents?run_id={run_id}")).json()
    assert incidents["count"] == 0
    approvals = (await harness.http.get(f"/api/v1/approvals?run_id={run_id}")).json()
    assert approvals["count"] == 0


async def test_offline_scripted_eval_diag_07_and_unknown_service_status_work_without_queued_turns(
    harness: HarnessTestClient,
) -> None:
    # eval-diag-07: default mock adapter checks unknown service AND searches KB (0 hits)
    objective_07 = (
        "Check recommendation-engine status and find its Kubernetes "
        "multi-region failover runbook."
    )
    submit = await harness.http.post("/api/v1/runs", json={"objective": objective_07})
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "recommendation-engine" in run["final_response"]
    assert "no matching documentation" in run["final_response"].lower()

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert [e["tool_name"] for e in tool_events] == [
        "get_service_status",
        "search_knowledge_base",
    ]
    assert tool_events[0]["input_payload"] == {"service_name": "recommendation-engine"}
    assert tool_events[0]["output_payload"]["found"] is False
    assert tool_events[1]["output_payload"]["total_hits"] == 0

    incidents = (await harness.http.get(f"/api/v1/incidents?run_id={run_id}")).json()
    assert incidents["count"] == 0
    approvals = (await harness.http.get(f"/api/v1/approvals?run_id={run_id}")).json()
    assert approvals["count"] == 0

    # eval-diag-04: unknown service status-only prompt invokes get_service_status cleanly
    submit_04 = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check the status of quantum-billing-v9 and tell me its error rate."},
    )
    assert submit_04.status_code == 202
    run_id_04 = submit_04.json()["run_id"]
    await harness.drain_worker()
    run_04 = (await harness.http.get(f"/api/v1/runs/{run_id_04}")).json()
    assert run_04["status"] == "COMPLETED"
    events_04 = (await harness.http.get(f"/api/v1/runs/{run_id_04}/trace")).json()["events"]
    tool_events_04 = [e for e in events_04 if e["event_type"] == "tool_call"]
    assert [e["tool_name"] for e in tool_events_04] == ["get_service_status"]
    assert tool_events_04[0]["input_payload"] == {"service_name": "quantum-billing-v9"}
    assert tool_events_04[0]["output_payload"]["found"] is False


async def test_seeded_kb_concrete_hit_queries_and_kb_miss_queries() -> None:
    storage = InMemoryStorageBundle()
    seed_result = await seed_storage(
        storage,
        settings=Settings(storage_backend="memory", seed_on_startup=True, _env_file=None),  # type: ignore[call-arg]
    )
    assert seed_result.knowledge_base_count >= 25

    for query, expected_top_doc_id in _DOCUMENTED_KB_HITS:
        matches = await storage.search_knowledge_base(query, limit=5)
        assert len(matches) >= 1, f"Expected >=1 KB hit for query {query!r}"
        assert matches[0][0].doc_id == expected_top_doc_id, (
            f"Query {query!r} top hit was {matches[0][0].doc_id!r}, "
            f"expected {expected_top_doc_id!r}"
        )

    for query, expected_doc_id in _RECALL_KB_PROBES:
        matches = await storage.search_knowledge_base(query, limit=5)
        assert len(matches) >= 1, f"Expected >=1 KB hit for recall probe {query!r}"
        matched_ids = [doc.doc_id for doc, _ in matches]
        assert expected_doc_id in matched_ids, (
            f"Recall probe {query!r} returned {matched_ids}, expected {expected_doc_id!r}"
        )

    for query in _EXPECTED_KB_MISSES:
        matches = await storage.search_knowledge_base(query, limit=5)
        assert matches == [], (
            f"Expected 0 KB hits for miss query {query!r}, got "
            f"{[(doc.doc_id, score) for doc, score in matches]}"
        )


@pytest.mark.integration
async def test_mongo_integration_seeded_kb_hits_synonyms_and_misses() -> None:
    uri = (
        os.getenv("TEST_MONGODB_URI")
        or os.getenv("MONGODB_URI")
        or "mongodb://127.0.0.1:27017"
    )
    db_name = f"ops_harness_kb_it_{uuid4().hex[:12]}"
    storage = MongoStorageBundle(uri=uri, db_name=db_name, server_selection_timeout_ms=1500)
    if not await storage.ping():
        await storage.close()
        pytest.skip(f"Live MongoDB is unreachable at {uri}")

    try:
        await storage.ensure_indexes()
        seed_result = await seed_storage(
            storage,
            settings=Settings(
                storage_backend="mongo",
                mongodb_uri=uri,
                mongodb_db_name=db_name,
                seed_on_startup=True,
                _env_file=None,  # type: ignore[call-arg]
            ),
        )
        assert seed_result.knowledge_base_count >= 25

        for query, expected_top_doc_id in _DOCUMENTED_KB_HITS:
            matches = await storage.search_knowledge_base(query, limit=5)
            assert len(matches) >= 1, f"[Mongo] Expected >=1 KB hit for query {query!r}"
            assert matches[0][0].doc_id == expected_top_doc_id, (
                f"[Mongo] Query {query!r} top hit was {matches[0][0].doc_id!r}, "
                f"expected {expected_top_doc_id!r}"
            )

        for query, expected_doc_id in _RECALL_KB_PROBES:
            matches = await storage.search_knowledge_base(query, limit=5)
            assert len(matches) >= 1, f"[Mongo] Expected >=1 KB hit for recall probe {query!r}"
            matched_ids = [doc.doc_id for doc, _ in matches]
            assert expected_doc_id in matched_ids, (
                f"[Mongo] Recall probe {query!r} returned {matched_ids}, "
                f"expected {expected_doc_id!r}"
            )

        for query in _EXPECTED_KB_MISSES:
            matches = await storage.search_knowledge_base(query, limit=5)
            assert matches == [], (
                f"[Mongo] Expected 0 KB hits for miss query {query!r}, got "
                f"{[(doc.doc_id, score) for doc, score in matches]}"
            )
    finally:
        await storage.close()
        cleanup_client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            uri,
            tz_aware=True,
            serverSelectionTimeoutMS=5000,
        )
        try:
            await cleanup_client.drop_database(db_name)
        finally:
            await cleanup_client.close()
