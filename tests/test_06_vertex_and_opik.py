"""Behavioral tests for ChatAnthropicVertex adapter and optional Opik observability."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import httpx2
import opik.config
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from opik.integrations.langchain import OpikTracer
from pydantic import BaseModel

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from ops_harness.domain.errors import ConfigurationError
from ops_harness.llm.factory import build_model_adapter
from ops_harness.llm.scripted import ScriptedModelAdapter
from ops_harness.llm.vertex import VertexAnthropicModelAdapter
from ops_harness.observability.opik_adapter import OpikCallbackFactory
from ops_harness.runtime import build_container
from ops_harness.storage.memory import InMemoryStorageBundle


@pytest.fixture(autouse=True)
def _isolate_opik_session_config() -> Iterator[None]:
    """Snapshot and restore Opik session config around tests."""
    cache = getattr(opik.config, "_SESSION_CACHE_DICT", None)
    snapshot = dict(cache) if isinstance(cache, dict) else None
    try:
        yield
    finally:
        if isinstance(cache, dict) and snapshot is not None:
            cache.clear()
            cache.update(snapshot)


def test_model_factory_selects_mock_adapter_by_default() -> None:
    settings = Settings(llm_provider="mock", _env_file=None)  # type: ignore[call-arg]

    adapter = build_model_adapter(settings)

    assert isinstance(adapter, ScriptedModelAdapter)
    assert adapter.provider_name == "mock"


def test_model_factory_builds_vertex_adapter_with_env_params_zero_retries_and_safe_repr() -> None:
    secret_token = "ya29.super-secret-gateway-token-999"
    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token=secret_token,
        llm_timeout_seconds=33.0,
        _env_file=None,  # type: ignore[call-arg]
    )

    adapter = build_model_adapter(settings)

    assert isinstance(adapter, VertexAnthropicModelAdapter)
    assert adapter.provider_name == "anthropic_vertex"
    assert adapter.model_name == "claude-sonnet-4-5@20250929"

    chat_model = adapter.chat_model
    assert chat_model.model_name == "claude-sonnet-4-5@20250929"
    assert chat_model.project == "ops-prod-project"
    assert chat_model.location == "global"
    assert chat_model.api_endpoint == "https://vertex-proxy.example.test/v1"
    assert chat_model.max_retries == 0
    assert chat_model.client.max_retries == 0
    assert chat_model.async_client.max_retries == 0
    assert chat_model.timeout == 33.0
    assert str(chat_model.async_client.base_url).startswith("https://vertex-proxy.example.test/v1")

    assert secret_token not in repr(adapter)
    assert secret_token not in str(adapter)


@pytest.mark.parametrize(
    ("overrides", "expected_env_var"),
    [
        ({"anthropic_vertex_project_id": None}, "ANTHROPIC_VERTEX_PROJECT_ID"),
        ({"anthropic_vertex_project_id": "   "}, "ANTHROPIC_VERTEX_PROJECT_ID"),
        ({"anthropic_model": ""}, "ANTHROPIC_MODEL"),
        ({"cloud_ml_region": "  "}, "CLOUD_ML_REGION"),
    ],
)
def test_vertex_provider_fails_fast_with_configuration_error_when_required_env_missing(
    overrides: dict[str, str | None],
    expected_env_var: str,
) -> None:
    secret_token = "tok_must_never_leak"
    base_kwargs: dict[str, object] = {
        "storage_backend": "memory",
        "llm_provider": "anthropic_vertex",
        "anthropic_model": "claude-sonnet-4-5@20250929",
        "anthropic_vertex_project_id": "ops-prod-project",
        "cloud_ml_region": "global",
        "anthropic_auth_token": secret_token,
        "_env_file": None,
    }
    base_kwargs.update(overrides)
    settings = Settings(**base_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ConfigurationError) as exc_info:
        build_container(settings)

    assert expected_env_var in str(exc_info.value)
    assert secret_token not in str(exc_info.value)
    assert expected_env_var in exc_info.value.details.get("missing_env_vars", [])


def test_vertex_provider_rejects_malformed_base_url_with_configuration_error() -> None:
    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="not-a-valid-url",
        _env_file=None,  # type: ignore[call-arg]
    )

    with pytest.raises(ConfigurationError) as exc_info:
        build_model_adapter(settings)

    assert "ANTHROPIC_VERTEX_BASE_URL" in str(exc_info.value)


def test_vertex_adapter_without_endpoint_or_token_uses_standard_vertex_url() -> None:
    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-gcp-project",
        cloud_ml_region="us-central1",
        anthropic_vertex_base_url="   ",
        anthropic_auth_token="",
        _env_file=None,  # type: ignore[call-arg]
    )

    adapter = build_model_adapter(settings)

    assert isinstance(adapter, VertexAnthropicModelAdapter)
    assert adapter.chat_model.api_endpoint is None
    assert adapter.chat_model.access_token is None
    assert (
        str(adapter.chat_model.async_client.base_url)
        == "https://us-central1-aiplatform.googleapis.com/v1/"
    )


async def test_vertex_adapter_ainvoke_extracts_reasoning_answer_and_usage() -> None:
    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "authorization": request.headers.get("authorization"),
                "body": json.loads(request.content.decode()),
            }
        )
        return httpx2.Response(
            200,
            json={
                "id": "msg_vertex_001",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5@20250929",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<reasoning>Reviewed alert metrics and confirmed latency is nominal."
                            "</reasoning>\nAll checkout-api checks are green."
                        ),
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 85, "output_tokens": 31},
            },
        )

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_gateway_abc",
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        response = await adapter.ainvoke(
            [
                SystemMessage(content="You are an operations assistant."),
                HumanMessage(content="Check checkout-api status"),
            ]
        )

    assert len(captured_requests) == 1
    assert captured_requests[0]["url"] == (
        "https://vertex-proxy.example.test/v1/projects/ops-prod-project/"
        "locations/global/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict"
    )
    assert captured_requests[0]["authorization"] == "Bearer tok_gateway_abc"

    assert response.reasoning == "Reviewed alert metrics and confirmed latency is nominal."
    assert response.content == "All checkout-api checks are green."
    assert response.tool_calls == []
    assert response.usage.input_tokens == 85
    assert response.usage.output_tokens == 31
    assert response.usage.total_tokens == 116
    assert response.model_name == "claude-sonnet-4-5@20250929"


async def test_vertex_adapter_binds_tools_and_extracts_reasoning_and_tool_calls() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_bodies.append(json.loads(request.content.decode()))
        return httpx2.Response(
            200,
            json={
                "id": "msg_vertex_002",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5@20250929",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Latency spike reported; inspect live service telemetry first.",
                        "signature": "sig_test",
                    },
                    {
                        "type": "text",
                        "text": (
                            "<reasoning>Checking payments-api live health before escalating."
                            "</reasoning>"
                        ),
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_payments_01",
                        "name": "get_service_status",
                        "input": {"service_name": "payments-api"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 140, "output_tokens": 60},
            },
        )

    class _ServiceStatusArgs(BaseModel):
        service_name: str

    status_tool = StructuredTool.from_function(
        func=lambda service_name: service_name,
        name="get_service_status",
        description="Inspect live health metrics for a named service.",
        args_schema=_ServiceStatusArgs,
    )

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_gateway_tools",
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        response = await adapter.ainvoke(
            [HumanMessage(content="Is payments-api healthy?")],
            tools=[status_tool],
        )

    assert len(captured_bodies) == 1
    sent_tools = captured_bodies[0].get("tools")
    assert isinstance(sent_tools, list)
    assert len(sent_tools) == 1
    assert sent_tools[0]["name"] == "get_service_status"
    assert sent_tools[0]["input_schema"]["required"] == ["service_name"]

    assert response.reasoning is not None
    assert "Latency spike reported" in response.reasoning
    assert "Checking payments-api live health before escalating." in response.reasoning
    assert response.content == ""
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].id == "toolu_payments_01"
    assert response.tool_calls[0].name == "get_service_status"
    assert response.tool_calls[0].args == {"service_name": "payments-api"}
    assert response.usage.total_tokens == 200


async def test_vertex_adapter_disables_sdk_retries_on_transient_503() -> None:
    attempts = 0

    def fail_once_handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(
            503,
            json={"error": {"type": "overloaded_error", "message": "gateway overloaded"}},
        )

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_no_retries",
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(fail_once_handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        with pytest.raises(Exception):  # noqa: B017
            await adapter.ainvoke([HumanMessage(content="Trigger 503")])

    assert attempts == 1


async def test_vertex_adapter_enforces_per_call_timeout_seconds() -> None:
    async def slow_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.5)
        return httpx2.Response(200, json={})

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-prod-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_timeout",
        llm_timeout_seconds=10.0,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(slow_handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        with pytest.raises(TimeoutError):
            await adapter.ainvoke(
                [HumanMessage(content="Slow request")],
                timeout_seconds=0.05,
            )


def test_opik_adapter_is_noop_when_disabled() -> None:
    secret_key = "opik_secret_api_key_disabled"
    settings = Settings(
        opik_enabled=False,
        opik_api_key=secret_key,
        opik_workspace="ops-ws",
        opik_project_name="ops-assistant-harness",
        _env_file=None,  # type: ignore[call-arg]
    )
    factory = OpikCallbackFactory(settings)

    assert factory.enabled is False
    assert factory.build_callbacks(run_id="run_1", thread_id="thr_1", graph=None) == []
    assert factory.flush() is None
    assert secret_key not in repr(factory)


def test_opik_adapter_wires_cloud_opik_tracer_with_graph_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_PROJECT_NAME", "OPIK_URL_OVERRIDE"):
        monkeypatch.delenv(var, raising=False)

    secret_key = "opik_cloud_secret_key_456"
    settings = Settings(
        storage_backend="memory",
        llm_provider="mock",
        opik_enabled=True,
        opik_api_key=secret_key,
        opik_workspace="ops-team-workspace",
        opik_project_name="ops-assistant-prod",
        opik_url_override=None,
        _env_file=None,  # type: ignore[call-arg]
    )
    container = build_container(settings)

    callbacks = container.opik_factory.build_callbacks(
        run_id="run_cloud_1",
        thread_id="thr_cloud_1",
        graph=container.orchestrator.graph,
        job_id="job_cloud_1",
        tags=["provider:mock"],
        metadata={"job_type": "START_RUN"},
    )

    assert container.opik_factory.enabled is True
    assert len(callbacks) == 1
    tracer = callbacks[0]
    assert isinstance(tracer, OpikTracer)
    assert tracer._project_name == "ops-assistant-prod"
    assert tracer._thread_id == "thr_cloud_1"
    assert tracer._trace_default_tags is not None
    assert "ops-harness" in tracer._trace_default_tags
    assert "provider:mock" in tracer._trace_default_tags
    assert tracer._trace_default_metadata["run_id"] == "run_cloud_1"
    assert tracer._trace_default_metadata["thread_id"] == "thr_cloud_1"
    assert tracer._trace_default_metadata["job_id"] == "job_cloud_1"
    assert tracer._trace_default_metadata["job_type"] == "START_RUN"
    assert "_opik_graph_definition" in tracer._trace_default_metadata
    assert tracer._trace_default_metadata["_opik_graph_definition"]["format"] == "mermaid"
    graph_data = tracer._trace_default_metadata["_opik_graph_definition"]["data"]
    assert isinstance(graph_data, str) and graph_data.strip()
    assert "-->" in graph_data

    resolved = opik.config.OpikConfig()
    assert resolved.api_key == secret_key
    assert resolved.workspace == "ops-team-workspace"
    assert resolved.project_name == "ops-assistant-prod"
    assert resolved.url_override == opik.config.OPIK_URL_CLOUD

    assert secret_key not in json.dumps(tracer._trace_default_metadata, default=str)
    assert secret_key not in repr(container.opik_factory)


def test_opik_adapter_wires_self_hosted_opik_tracer_with_url_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("OPIK_API_KEY", "OPIK_WORKSPACE", "OPIK_PROJECT_NAME", "OPIK_URL_OVERRIDE"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(
        storage_backend="memory",
        llm_provider="mock",
        opik_enabled=True,
        opik_api_key=None,
        opik_workspace=None,
        opik_project_name="ops-self-hosted",
        opik_url_override="http://localhost:5173/api",
        _env_file=None,  # type: ignore[call-arg]
    )
    factory = OpikCallbackFactory(settings)

    callbacks = factory.build_callbacks(run_id="run_oss_1", thread_id="thr_oss_1")

    assert len(callbacks) == 1
    assert isinstance(callbacks[0], OpikTracer)
    assert callbacks[0]._project_name == "ops-self-hosted"
    assert callbacks[0]._thread_id == "thr_oss_1"

    resolved = opik.config.OpikConfig()
    assert resolved.url_override == "http://localhost:5173/api"
    assert resolved.project_name == "ops-self-hosted"
    assert resolved.workspace == opik.config.OPIK_WORKSPACE_DEFAULT_NAME
    assert resolved.api_key is None


def test_opik_adapter_degrades_gracefully_on_init_and_flush_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "opik_secret_never_logged"
    settings = Settings(
        opik_enabled=True,
        opik_api_key=secret_key,
        opik_project_name="ops-assistant-harness",
        _env_file=None,  # type: ignore[call-arg]
    )

    def broken_factory(**_kwargs: Any) -> Any:
        raise RuntimeError("opik backend unreachable")

    failing_init = OpikCallbackFactory(settings, tracer_factory=broken_factory)
    with caplog.at_level(logging.WARNING, logger="ops_harness.observability.opik_adapter"):
        assert failing_init.build_callbacks(run_id="run_fail", thread_id="thr_fail") == []

    assert any("falling back to no-op" in rec.message for rec in caplog.records)
    assert secret_key not in caplog.text

    class _ExplodingFlushCallback:
        def flush(self) -> None:
            raise RuntimeError("flush timed out")

    failing_flush = OpikCallbackFactory(
        settings,
        tracer_factory=lambda **_kwargs: _ExplodingFlushCallback(),
    )
    callbacks = failing_flush.build_callbacks(run_id="run_flush", thread_id="thr_flush")
    assert len(callbacks) == 1

    with caplog.at_level(logging.WARNING, logger="ops_harness.observability.opik_adapter"):
        failing_flush.flush(callbacks)
        failing_flush.flush()

    assert any("flush failed non-fatally" in rec.message for rec in caplog.records)
    assert secret_key not in caplog.text


async def test_http_and_worker_end_to_end_with_vertex_adapter_and_opik_callbacks() -> None:
    class _RecordingOpikCallback(BaseCallbackHandler):
        def __init__(self, init_kwargs: dict[str, Any]) -> None:
            self.init_kwargs = init_kwargs
            self.chain_names: list[str] = []
            self.chat_model_parent_present: list[bool] = []
            self.flush_calls = 0

        def on_chain_start(
            self,
            serialized: dict[str, Any],
            inputs: dict[str, Any],
            **kwargs: Any,
        ) -> None:
            del serialized, inputs
            name = kwargs.get("name")
            if isinstance(name, str):
                self.chain_names.append(name)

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

    def vertex_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "msg_e2e_001",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5@20250929",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<reasoning>Evaluated auth-service telemetry via Vertex Claude."
                            "</reasoning>\nAuth-service latency is within SLO."
                        ),
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 55, "output_tokens": 22},
            },
        )

    settings = Settings(
        storage_backend="memory",
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-e2e-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_e2e_secret",
        opik_enabled=True,
        opik_project_name="ops-e2e-project",
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(vertex_handler)) as mock_http:
        vertex_adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        opik_factory = OpikCallbackFactory(settings, tracer_factory=tracer_factory)
        container = build_container(
            settings,
            storage=InMemoryStorageBundle(),
            model_adapter=vertex_adapter,
            opik_factory=opik_factory,
        )
        await container.startup()
        app = create_app(container=container)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as http_client:
            health = await http_client.get("/api/v1/health")
            assert health.status_code == 200
            assert health.json()["llm_provider"] == "anthropic_vertex"

            submit = await http_client.post(
                "/api/v1/runs",
                json={"objective": "Check auth-service SLO compliance"},
            )
            assert submit.status_code == 202
            created = submit.json()

            processed_job = await container.worker.process_next_job()
            assert processed_job is not None
            assert processed_job.status == "COMPLETED"
            assert len(created_callbacks) == 1
            assert created_callbacks[0].flush_calls == 1

            run_resp = await http_client.get(f"/api/v1/runs/{created['run_id']}")
            assert run_resp.status_code == 200
            run = run_resp.json()
            assert run["status"] == "COMPLETED"
            assert run["latest_reasoning"] == "Evaluated auth-service telemetry via Vertex Claude."
            assert run["final_response"] == "Auth-service latency is within SLO."
            assert run["usage"]["input_tokens"] == 55
            assert run["usage"]["output_tokens"] == 22
            assert run["usage"]["total_tokens"] == 77

        await container.shutdown()

    assert len(created_callbacks) == 1
    cb = created_callbacks[0]
    assert cb.init_kwargs["project_name"] == "ops-e2e-project"
    assert cb.init_kwargs["thread_id"] == created["thread_id"]
    assert cb.init_kwargs["metadata"]["run_id"] == created["run_id"]
    assert cb.init_kwargs["metadata"]["job_id"] == created["job_id"]
    assert cb.init_kwargs["metadata"]["provider"] == "anthropic_vertex"
    assert "provider:anthropic_vertex" in cb.init_kwargs["tags"]
    assert hasattr(cb.init_kwargs["graph"], "draw_mermaid")
    assert "LangGraph" in cb.chain_names
    assert len(cb.chain_names) >= 2
    assert cb.chat_model_parent_present == [True]
    assert cb.flush_calls >= 1


async def test_run_still_completes_when_opik_initialization_raises_inside_orchestrator() -> None:
    settings = Settings(
        storage_backend="memory",
        llm_provider="mock",
        opik_enabled=True,
        opik_project_name="ops-degraded-telemetry",
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )

    def broken_tracer(**_kwargs: Any) -> Any:
        raise RuntimeError("simulated opik outage")

    container = build_container(
        settings,
        storage=InMemoryStorageBundle(),
        model_adapter=ScriptedModelAdapter(),
        opik_factory=OpikCallbackFactory(settings, tracer_factory=broken_tracer),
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
                json={"objective": "Verify resilient execution when Opik fails"},
            )
            assert submit.status_code == 202
            run_id = submit.json()["run_id"]

            job = await container.worker.process_next_job()
            assert job is not None
            assert job.status == "COMPLETED"

            run = (await http_client.get(f"/api/v1/runs/{run_id}")).json()
            assert run["status"] == "COMPLETED"
            assert run["final_response"] is not None
    finally:
        await container.shutdown()


def test_dotenv_file_configures_vertex_and_opik_without_mutating_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "LLM_PROVIDER",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "CLOUD_ML_REGION",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "OPIK_ENABLED",
        "OPIK_API_KEY",
        "OPIK_WORKSPACE",
        "OPIK_PROJECT_NAME",
        "OPIK_URL_OVERRIDE",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=anthropic_vertex",
                "ANTHROPIC_MODEL=claude-sonnet-4-5@20250929",
                "ANTHROPIC_VERTEX_PROJECT_ID=dotenv-project",
                "CLOUD_ML_REGION=global",
                "ANTHROPIC_VERTEX_BASE_URL=https://dotenv-gateway.example.test/v1",
                "ANTHROPIC_AUTH_TOKEN=dotenv_secret_token",
                "OPIK_ENABLED=true",
                "OPIK_URL_OVERRIDE=http://localhost:5173/api",
                "OPIK_PROJECT_NAME=dotenv-opik-project",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    adapter = build_model_adapter(settings)
    assert isinstance(adapter, VertexAnthropicModelAdapter)
    assert adapter.chat_model.project == "dotenv-project"
    assert adapter.chat_model.location == "global"
    assert adapter.chat_model.api_endpoint == "https://dotenv-gateway.example.test/v1"
    assert adapter.chat_model.max_retries == 0
    assert "dotenv_secret_token" not in repr(adapter)

    opik_factory = OpikCallbackFactory(settings)
    callbacks = opik_factory.build_callbacks(run_id="run_env", thread_id="thr_env")
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], OpikTracer)
    assert callbacks[0]._project_name == "dotenv-opik-project"
    assert opik.config.OpikConfig().url_override == "http://localhost:5173/api"


async def test_vertex_adapter_flags_invalid_tool_calls_and_non_mapping_args_as_malformed() -> None:
    from langchain_core.messages import AIMessage

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-malformed-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_malformed",
        _env_file=None,  # type: ignore[call-arg]
    )

    class _StubRunnable:
        def __init__(self, msg: AIMessage) -> None:
            self._msg = msg

        def bind_tools(self, _tools: Any) -> _StubRunnable:
            return self

        async def ainvoke(self, _messages: Any, config: Any = None) -> AIMessage:
            del config
            return self._msg

    # 1. AIMessage with LangChain invalid_tool_calls must be flagged malformed=True
    adapter1 = VertexAnthropicModelAdapter.from_settings(settings)
    adapter1._chat_model = _StubRunnable(  # type: ignore[assignment]
        AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "get_service_status",
                    "args": '{"service_name":',
                    "id": "toolu_bad_json_1",
                    "error": "Unterminated JSON object",
                }
            ],
        )
    )
    resp1 = await adapter1.ainvoke([HumanMessage(content="Check payments-api")])
    assert resp1.malformed is True
    assert resp1.malformed_reason is not None
    assert "get_service_status" in resp1.malformed_reason

    # 2. tool_use content block with non-mapping `input` must be flagged malformed=True (not {})
    adapter2 = VertexAnthropicModelAdapter.from_settings(settings)
    adapter2._chat_model = _StubRunnable(  # type: ignore[assignment]
        AIMessage(
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_bad_input_2",
                    "name": "get_service_status",
                    "input": ["payments-api"],
                }
            ],
        )
    )
    resp2 = await adapter2.ainvoke([HumanMessage(content="Check payments-api")])
    assert resp2.malformed is True
    assert resp2.malformed_reason is not None
    assert "get_service_status" in resp2.malformed_reason
    assert resp2.tool_calls == []

    # 3. tool_calls entry with non-mapping `args` must be flagged malformed=True (not {})
    bad_args_msg = AIMessage(content="")
    object.__setattr__(
        bad_args_msg,
        "tool_calls",
        [{"id": "toolu_bad_args_3", "name": "search_knowledge_base", "args": "not-a-dict"}],
    )
    adapter3 = VertexAnthropicModelAdapter.from_settings(settings)
    adapter3._chat_model = _StubRunnable(bad_args_msg)  # type: ignore[assignment]
    resp3 = await adapter3.ainvoke([HumanMessage(content="Search runbooks")])
    assert resp3.malformed is True
    assert resp3.malformed_reason is not None
    assert "search_knowledge_base" in resp3.malformed_reason
    assert resp3.tool_calls == []


async def test_opik_aflush_is_non_blocking_and_container_shutdown_closes_vertex_clients() -> None:
    import time

    ticks = 0
    stop_ticking = asyncio.Event()

    async def _ticker() -> None:
        nonlocal ticks
        while not stop_ticking.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    class _BlockingFlushCallback:
        def __init__(self) -> None:
            self.flushed = 0

        def flush(self) -> None:
            time.sleep(0.08)
            self.flushed += 1

    blocking_cb = _BlockingFlushCallback()
    settings = Settings(
        storage_backend="memory",
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-shutdown-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_shutdown_test",
        opik_enabled=True,
        opik_project_name="ops-nonblocking-flush",
        seed_on_startup=False,
        _env_file=None,  # type: ignore[call-arg]
    )
    opik_factory = OpikCallbackFactory(settings, tracer_factory=lambda **_kwargs: blocking_cb)
    callbacks = opik_factory.build_callbacks(run_id="run_nb", thread_id="thr_nb")

    ticker_task = asyncio.create_task(_ticker())
    try:
        await opik_factory.aflush(callbacks)
    finally:
        stop_ticking.set()
        await ticker_task

    assert blocking_cb.flushed == 1
    assert ticks >= 3, f"Event loop was blocked during Opik flush (ticks={ticks})"

    # AppContainer.shutdown() must invoke VertexAnthropicModelAdapter.aclose()
    adapter = VertexAnthropicModelAdapter.from_settings(settings)
    closed_flags = {"async": False, "sync": False}

    class _TrackingAsyncClient:
        async def close(self) -> None:
            closed_flags["async"] = True

    class _TrackingSyncClient:
        def close(self) -> None:
            closed_flags["sync"] = True

    object.__setattr__(adapter.chat_model, "async_client", _TrackingAsyncClient())
    object.__setattr__(adapter.chat_model, "client", _TrackingSyncClient())

    container = build_container(
        settings,
        storage=InMemoryStorageBundle(),
        model_adapter=adapter,
        opik_factory=opik_factory,
    )
    await container.shutdown()

    assert closed_flags == {"async": True, "sync": True}
    assert blocking_cb.flushed == 2


async def test_vertex_adapter_flags_stop_reason_refusal_and_extracts_analysis_tags() -> None:
    responses = [
        # 1. Refusal with empty content
        {
            "id": "msg_refusal_empty",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [],
            "stop_reason": "refusal",
            "stop_details": {
                "type": "refusal",
                "category": "reasoning_extraction",
                "explanation": "Blocked by anti-distillation policy.",
            },
            "usage": {"input_tokens": 1200, "output_tokens": 0},
        },
        # 2. Refusal with truncated "<" fragment
        {
            "id": "msg_refusal_angle",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": "<"}],
            "stop_reason": "refusal",
            "stop_details": {
                "type": "refusal",
                "category": "reasoning_extraction",
                "explanation": "Truncated mid-stream due to refusal.",
            },
            "usage": {"input_tokens": 1250, "output_tokens": 1},
        },
        # 3. Clean <analysis> tag extraction
        {
            "id": "msg_analysis_ok",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "<analysis>Verified auth-service p95=42ms and error_rate=0.04%."
                        "</analysis>\n"
                        "auth-service is healthy."
                    ),
                }
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 90, "output_tokens": 25},
        },
        # 4. Pre-tool plain text without XML tags captured as reasoning
        {
            "id": "msg_pretool_plain",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {
                    "type": "text",
                    "text": "Fetching live payments-api telemetry before deciding on escalation.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_pretool_1",
                    "name": "get_service_status",
                    "input": {"service_name": "payments-api"},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 105, "output_tokens": 40},
        },
    ]
    idx = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal idx
        payload = responses[idx]
        idx += 1
        return httpx2.Response(200, json=payload)

    settings = Settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-5-5",
        anthropic_vertex_project_id="ops-refusal-project",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_refusal_test",
        _env_file=None,  # type: ignore[call-arg]
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )

        resp_empty = await adapter.ainvoke([HumanMessage(content="Trigger empty refusal")])
        assert resp_empty.malformed is True
        assert resp_empty.stop_reason == "refusal"
        assert resp_empty.stop_details is not None
        assert resp_empty.stop_details.get("category") == "reasoning_extraction"
        assert resp_empty.malformed_reason is not None
        assert "refusal" in resp_empty.malformed_reason.lower()
        assert "reasoning_extraction" in resp_empty.malformed_reason
        assert "Blocked by anti-distillation policy." in resp_empty.malformed_reason
        assert resp_empty.tool_calls == []

        resp_angle = await adapter.ainvoke([HumanMessage(content="Trigger truncated refusal")])
        assert resp_angle.malformed is True
        assert resp_angle.stop_reason == "refusal"
        assert resp_angle.malformed_reason is not None
        assert "reasoning_extraction" in resp_angle.malformed_reason
        assert "Truncated mid-stream due to refusal." in resp_angle.malformed_reason
        assert resp_angle.tool_calls == []

        resp_analysis = await adapter.ainvoke([HumanMessage(content="Check auth-service")])
        assert resp_analysis.malformed is False
        assert resp_analysis.stop_reason == "end_turn"
        assert resp_analysis.reasoning == "Verified auth-service p95=42ms and error_rate=0.04%."
        assert resp_analysis.content == "auth-service is healthy."

        resp_pretool = await adapter.ainvoke([HumanMessage(content="Check payments-api")])
        assert resp_pretool.malformed is False
        assert resp_pretool.stop_reason == "tool_use"
        assert (
            resp_pretool.reasoning
            == "Fetching live payments-api telemetry before deciding on escalation."
        )
        assert len(resp_pretool.tool_calls) == 1
        assert resp_pretool.tool_calls[0].name == "get_service_status"



