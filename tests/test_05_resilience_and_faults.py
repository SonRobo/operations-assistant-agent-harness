"""Behavioral tests for resilience guardrails, loop prevention & fault injection."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Awaitable, Callable, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

from ops_harness.config import Settings
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from tests.conftest import HarnessTestClient

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


def _fast_settings(**overrides: object) -> Settings:
    """Create in-memory test Settings with fast deterministic backoff for resilience tests."""
    defaults: dict[str, object] = {
        "storage_backend": "memory",
        "llm_provider": "mock",
        "opik_enabled": False,
        "seed_on_startup": True,
        "tool_max_retries": 2,
        "tool_retry_base_delay_seconds": 0.01,
        "max_malformed_retries": 2,
        "doom_loop_threshold": 3,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


async def test_transient_tool_error_retries_with_backoff_and_recovers(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=0.01)
    )

    def _summarize_recovered_telemetry(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        payload = json.loads(str(tool_msgs[0].content))
        assert payload["found"] is True
        assert payload["service_name"] == "payments-api"
        assert payload["status"] == "outage"
        return ModelResponse(
            reasoning="Telemetry recovered after transient retries; reporting payments-api outage.",
            content=(
                f"payments-api is in {payload['status']} "
                f"(p95={payload['latency_p95_ms']}ms)."
            ),
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Fetch payments-api telemetry despite transient instability.",
            tool_calls=[
                ToolCallSpec(
                    id="call_transient_recover",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
            usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
        ),
        _summarize_recovered_telemetry,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Check payments-api status despite transient telemetry instability.",
            "debug_faults": {
                "get_service_status": {
                    "mode": "transient_error",
                    "fail_times": 2,
                    "error_message": "Simulated 503 telemetry gateway hiccup",
                }
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "payments-api is in outage" in run["final_response"]
    assert run["error"] is None

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    retry_events = [e for e in events if e["event_type"] == "tool_retry"]
    tool_error_events = [e for e in events if e["event_type"] == "tool_error"]
    tool_call_events = [e for e in events if e["event_type"] == "tool_call"]

    assert len(retry_events) == 2
    assert [e["attempt"] for e in retry_events] == [1, 2]
    for retry_evt in retry_events:
        assert retry_evt["tool_name"] == "get_service_status"
        assert retry_evt["error"]["code"] == "TOOL_EXECUTION_ERROR"
        assert "503 telemetry gateway hiccup" in retry_evt["error"]["message"]
        assert retry_evt["output_payload"]["backoff_seconds"] > 0

    # Exponential backoff increases between attempt 1 and attempt 2
    assert (
        retry_events[1]["output_payload"]["backoff_seconds"]
        > retry_events[0]["output_payload"]["backoff_seconds"]
    )
    assert tool_error_events == []
    assert len(tool_call_events) == 1
    assert tool_call_events[0]["attempt"] == 3
    assert tool_call_events[0]["output_payload"]["status"] == "outage"


async def test_transient_tool_error_exhaustion_emits_tool_error_without_crashing_worker(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=0.01)
    )

    def _handle_exhausted_observation(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["ok"] is False
        assert obs["tool_name"] == "get_service_status"
        assert obs["error"]["code"] == "TOOL_EXECUTION_ERROR"
        return ModelResponse(
            reasoning="Telemetry remained unavailable after all retries; informing operator.",
            content="Unable to fetch payments-api telemetry due to persistent upstream 503 errors.",
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Check payments-api telemetry.",
            tool_calls=[
                ToolCallSpec(
                    id="call_transient_exhaust",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        _handle_exhausted_observation,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Check payments-api telemetry during sustained outage",
            "debug_faults": {
                "get_service_status": {
                    "mode": "transient_error",
                    "fail_times": 5,
                }
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "Unable to fetch payments-api telemetry" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    retry_events = [e for e in events if e["event_type"] == "tool_retry"]
    tool_error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert [e["attempt"] for e in retry_events] == [1, 2]
    assert len(tool_error_events) == 1
    assert tool_error_events[0]["attempt"] == 3
    assert tool_error_events[0]["error"]["code"] == "TOOL_EXECUTION_ERROR"


async def test_tool_timeout_exhaustion_and_recovery_through_http_worker_seam(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=0.01)
    )

    # 1. Timeout exhaustion (default fail_times=None fails every attempt)
    def _after_timeout_exhaustion(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["ok"] is False
        assert obs["tool_name"] == "search_knowledge_base"
        assert obs["error"]["code"] == "TOOL_EXECUTION_ERROR"
        assert "timed out" in obs["error"]["message"].lower()
        return ModelResponse(
            reasoning="Knowledge base timed out after all retries; answering with caveat.",
            content="Knowledge base search timed out; unable to consult runbooks right now.",
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Search internal runbooks for api-gateway 504 errors.",
            tool_calls=[
                ToolCallSpec(
                    id="call_kb_timeout",
                    name="search_knowledge_base",
                    args={"query": "api-gateway 504 timeout"},
                )
            ],
        ),
        _after_timeout_exhaustion,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Search runbooks for api-gateway 504 errors",
            "config": {"tool_timeout_seconds": 0.03},
            "debug_faults": {
                "search_knowledge_base": {
                    "mode": "timeout",
                    "delay_seconds": 0.25,
                }
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "timed out" in run["final_response"].lower()

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    retry_events = [e for e in events if e["event_type"] == "tool_retry"]
    error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert [e["attempt"] for e in retry_events] == [1, 2]
    assert len(error_events) == 1
    assert error_events[0]["attempt"] == 3
    assert error_events[0]["tool_name"] == "search_knowledge_base"
    assert error_events[0]["error"]["code"] == "TOOL_EXECUTION_ERROR"
    assert error_events[0]["error"]["details"]["timeout_seconds"] == 0.03

    # 2. Timeout with fail_times=1 recovers on retry attempt 2
    client.model.queue_turns(
        ModelResponse(
            reasoning="Query auth-service status.",
            tool_calls=[
                ToolCallSpec(
                    id="call_timeout_recover",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Recovered after single timeout.",
            content="auth-service is healthy.",
        ),
    )
    recover_submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Check auth-service health with flaky first timeout",
            "config": {"tool_timeout_seconds": 0.03},
            "debug_faults": {
                "get_service_status": {
                    "mode": "timeout",
                    "fail_times": 1,
                    "delay_seconds": 0.2,
                }
            },
        },
    )
    assert recover_submit.status_code == 202
    recover_run_id = recover_submit.json()["run_id"]
    await client.drain_worker()

    recover_events = (
        await client.http.get(f"/api/v1/runs/{recover_run_id}/trace")
    ).json()["events"]
    assert [e["attempt"] for e in recover_events if e["event_type"] == "tool_retry"] == [1]
    assert [e for e in recover_events if e["event_type"] == "tool_error"] == []
    tool_calls = [e for e in recover_events if e["event_type"] == "tool_call"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["attempt"] == 2
    assert tool_calls[0]["output_payload"]["status"] == "healthy"


async def test_permanent_error_and_malformed_output_do_not_retry_and_surface_structured_errors(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=0.01)
    )

    def _after_permanent_and_malformed(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        perm_obs = json.loads(str(tool_msgs[0].content))
        malformed_obs = json.loads(str(tool_msgs[1].content))
        assert perm_obs["ok"] is False
        assert perm_obs["error"]["code"] == "TOOL_EXECUTION_ERROR"
        assert "403 forbidden" in perm_obs["error"]["message"].lower()
        assert malformed_obs["ok"] is False
        assert malformed_obs["error"]["code"] == "TOOL_VALIDATION_ERROR"
        assert malformed_obs["error"]["details"]["stage"] == "output"
        return ModelResponse(
            reasoning=(
                "Both tools failed with non-retryable errors; summarizing partial visibility."
            ),
            content="Unable to retrieve telemetry (403) or valid runbook payload.",
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Check telemetry and search runbooks.",
            tool_calls=[
                ToolCallSpec(
                    id="call_perm",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                ),
                ToolCallSpec(
                    id="call_malformed_out",
                    name="search_knowledge_base",
                    args={"query": "payments-api"},
                ),
            ],
        ),
        _after_permanent_and_malformed,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Investigate payments-api under permanent and malformed tool faults",
            "debug_faults": {
                "get_service_status": {
                    "mode": "permanent_error",
                    "error_message": "Upstream telemetry API returned 403 Forbidden",
                },
                "search_knowledge_base": {
                    "mode": "malformed_output",
                },
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e for e in events if e["event_type"] == "tool_retry"] == []
    error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert len(error_events) == 2
    assert error_events[0]["tool_name"] == "get_service_status"
    assert error_events[0]["attempt"] == 1
    assert error_events[0]["error"]["code"] == "TOOL_EXECUTION_ERROR"
    assert error_events[1]["tool_name"] == "search_knowledge_base"
    assert error_events[1]["attempt"] == 1
    assert error_events[1]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert error_events[1]["error"]["details"]["stage"] == "output"


async def test_side_effecting_tools_are_never_retried_on_transient_error_or_timeout(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=3, tool_retry_base_delay_seconds=0.01)
    )

    # 1. Transient error on approved create_incident MUST NOT blindly retry
    client.model.queue_turns(
        ModelResponse(
            reasoning="Propose SEV1 incident for payments-api outage.",
            tool_calls=[
                ToolCallSpec(
                    id="call_se_transient",
                    name="create_incident",
                    args={
                        "title": "payments-api outage",
                        "description": "Elevated 5xx errors and connection pool exhaustion.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Side-effecting incident creation failed without blind retries.",
            content="Incident creation failed on first attempt; did not blindly retry.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Create incident for payments-api outage",
            "config": {"tool_timeout_seconds": 0.03},
            "debug_faults": {
                "create_incident": {
                    "mode": "transient_error",
                    "fail_times": 1,
                }
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()
    assert (await client.http.get(f"/api/v1/runs/{run_id}")).json()["status"] == "WAITING_APPROVAL"

    approve = await client.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "oncall-lead"},
    )
    assert approve.status_code == 202
    await client.drain_worker()

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e for e in events if e["event_type"] == "tool_retry"] == []
    error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert len(error_events) == 1
    assert error_events[0]["tool_name"] == "create_incident"
    assert error_events[0]["attempt"] == 1

    # 2. Timeout on approved create_incident MUST NOT blindly retry
    client.model.queue_turns(
        ModelResponse(
            reasoning="Propose SEV2 incident under timeout fault.",
            tool_calls=[
                ToolCallSpec(
                    id="call_se_timeout",
                    name="create_incident",
                    args={
                        "title": "checkout-service latency spike",
                        "description": "Sustained p95 latency degradation.",
                        "severity": "SEV2",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Incident creation timed out; did not blindly retry.",
            content="Incident creation timed out without retrying.",
        ),
    )
    timeout_submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Create incident under timeout fault",
            "config": {"tool_timeout_seconds": 0.03},
            "debug_faults": {
                "create_incident": {
                    "mode": "timeout",
                    "fail_times": 1,
                    "delay_seconds": 0.2,
                }
            },
        },
    )
    assert timeout_submit.status_code == 202
    timeout_run_id = timeout_submit.json()["run_id"]
    await client.drain_worker()
    assert (
        await client.http.get(f"/api/v1/runs/{timeout_run_id}")
    ).json()["status"] == "WAITING_APPROVAL"

    approve_timeout = await client.http.post(
        f"/api/v1/runs/{timeout_run_id}/approval",
        json={"decision": "approve", "reviewer": "oncall-lead"},
    )
    assert approve_timeout.status_code == 202
    await client.drain_worker()

    timeout_events = (
        await client.http.get(f"/api/v1/runs/{timeout_run_id}/trace")
    ).json()["events"]
    assert [e for e in timeout_events if e["event_type"] == "tool_retry"] == []
    timeout_errors = [e for e in timeout_events if e["event_type"] == "tool_error"]
    assert len(timeout_errors) == 1
    assert timeout_errors[0]["tool_name"] == "create_incident"
    assert timeout_errors[0]["attempt"] == 1

    # No incidents were created on either failed side-effecting call
    incidents = (await client.http.get("/api/v1/incidents")).json()
    assert incidents["count"] == 0

    # Invalid debug_faults mode is rejected at the HTTP boundary with 422
    bad_fault = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Invalid fault test",
            "debug_faults": {"get_service_status": {"mode": "not_a_real_mode"}},
        },
    )
    assert bad_fault.status_code == 422


async def test_max_steps_limit_terminates_cleanly_with_limit_reached_trace(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings())

    # Queue 4 distinct tool calls so doom-loop does NOT fire, only max_steps=2 fires
    client.model.queue_turns(
        ModelResponse(
            reasoning="Step 1: inspect payments-api.",
            tool_calls=[
                ToolCallSpec(
                    id="step_1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Step 2: inspect checkout-service.",
            tool_calls=[
                ToolCallSpec(
                    id="step_2",
                    name="get_service_status",
                    args={"service_name": "checkout-service"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Step 3: should never execute because max_steps=2.",
            content="Should not reach step 3.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Audit every microservice exhaustively",
            "config": {"max_steps": 2},
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "MAX_STEPS_EXCEEDED"
    assert run["step_count"] == 2
    assert run["completed_at"] is not None
    assert run["error"] is not None
    assert run["error"]["code"] == "MAX_STEPS_EXCEEDED"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    limit_events = [e for e in events if e["event_type"] == "limit_reached"]
    assert len(limit_events) == 1
    assert limit_events[0]["error"]["code"] == "MAX_STEPS_EXCEEDED"
    assert events[-1]["event_type"] == "run_failed"
    assert events[-1]["error"]["code"] == "MAX_STEPS_EXCEEDED"


async def test_max_duration_seconds_terminates_cleanly_as_timed_out(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=0, tool_retry_base_delay_seconds=0.0)
    )

    # Step 1 triggers a slow tool call that pushes wall-clock time past max_duration_seconds=0.05
    client.model.queue_turns(
        ModelResponse(
            reasoning="Inspect payments-api telemetry.",
            tool_calls=[
                ToolCallSpec(
                    id="slow_step_1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Step 2 should be blocked by wall-clock deadline.",
            content="Should not execute after deadline.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Investigate payments-api under tight wall-clock deadline",
            "config": {
                "max_duration_seconds": 0.05,
                "tool_timeout_seconds": 0.08,
            },
            "debug_faults": {
                "get_service_status": {
                    "mode": "permanent_error",
                    "delay_seconds": 0.06,
                    "error_message": "Slow downstream failure",
                }
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "TIMED_OUT"
    assert run["completed_at"] is not None
    assert run["error"] is not None
    assert run["error"]["code"] == "TIMED_OUT"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    limit_events = [e for e in events if e["event_type"] == "limit_reached"]
    assert len(limit_events) == 1
    assert limit_events[0]["error"]["code"] == "TIMED_OUT"
    assert events[-1]["event_type"] == "run_failed"
    assert events[-1]["error"]["code"] == "TIMED_OUT"


async def test_malformed_llm_responses_trigger_self_correction_reprompts_and_recover(
    harness_factory: HarnessFactory,
) -> None:
    from langchain_core.messages import HumanMessage

    client = await harness_factory(settings=_fast_settings(max_malformed_retries=2))

    def _recovered_turn_three(messages: Sequence[BaseMessage]) -> ModelResponse:
        human_msgs = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        # Initial objective + 2 self-correction reprompts
        assert len(human_msgs) >= 3
        assert any("correct" in msg.lower() or "malformed" in msg.lower() for msg in human_msgs[1:])
        return ModelResponse(
            reasoning="Self-corrected response format after reprompt.",
            content="auth-service is operating within normal SLO thresholds.",
            usage=TokenUsage(input_tokens=60, output_tokens=20, total_tokens=80),
        )

    client.model.queue_turns(
        ModelResponse(content="   ", tool_calls=[]),
        ModelResponse(content='{"reasoning": "truncated json without closing brace', tool_calls=[]),
        _recovered_turn_three,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize auth-service status"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["error"] is None
    assert "auth-service is operating within normal SLO thresholds" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
    assert len(malformed_events) == 2
    assert [e["attempt"] for e in malformed_events] == [1, 2]
    for evt in malformed_events:
        assert evt["error"]["code"] == "MALFORMED_LLM_RESPONSE"
    assert events[-1]["event_type"] == "run_completed"


async def test_malformed_llm_retry_exhaustion_fails_cleanly_with_malformed_llm_response_code(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(max_malformed_retries=2))

    client.model.queue_turns(
        ModelResponse(
            reasoning="Calling an unknown tool.",
            tool_calls=[
                ToolCallSpec(
                    id="bad_unknown_1",
                    name="restart_production_cluster",
                    args={"cluster": "us-east-1"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Calling known tool with missing required service_name.",
            tool_calls=[
                ToolCallSpec(
                    id="bad_schema_2",
                    name="get_service_status",
                    args={},
                )
            ],
        ),
        ModelResponse(
            content="<reasoning>unclosed reasoning tag with no answer",
            tool_calls=[],
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate broken model output behavior"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "FAILED"
    assert run["completed_at"] is not None
    assert run["error"] is not None
    assert run["error"]["code"] == "MALFORMED_LLM_RESPONSE"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
    assert len(malformed_events) == 3
    assert [e["attempt"] for e in malformed_events] == [1, 2, 3]
    assert events[-1]["event_type"] == "run_failed"
    assert events[-1]["error"]["code"] == "MALFORMED_LLM_RESPONSE"

    # Worker stays healthy and processes a subsequent valid run cleanly
    healthy = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service health"},
    )
    assert healthy.status_code == 202
    await client.drain_worker()
    healthy_run = (await client.http.get(f"/api/v1/runs/{healthy.json()['run_id']}")).json()
    assert healthy_run["status"] == "COMPLETED"


async def test_valid_llm_turn_resets_malformed_retry_counter_and_explicit_malformed_flag_works(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(max_malformed_retries=1))

    client.model.queue_turns(
        ModelResponse(content="", tool_calls=[]),
        ModelResponse(
            reasoning="Recovered by calling get_service_status with valid schema.",
            tool_calls=[
                ToolCallSpec(
                    id="valid_reset_call",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        ),
        ModelResponse(
            content="corrupted frame",
            malformed=True,
            malformed_reason="Explicit malformed response test signal",
        ),
        ModelResponse(
            reasoning="Recovered a second time after counter reset.",
            content="auth-service is healthy with 0.05% error rate.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Verify auth-service health across intermittent malformed turns"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "auth-service is healthy" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
    assert len(malformed_events) == 2
    assert [e["attempt"] for e in malformed_events] == [1, 1]


async def test_duplicate_identical_tool_calls_trigger_doom_loop_termination_before_max_steps(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(doom_loop_threshold=3))

    client.model.queue_turns(
        ModelResponse(
            reasoning="Check payments-api status (1st time).",
            tool_calls=[
                ToolCallSpec(
                    id="loop_1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Check payments-api status again with whitespace variation (2nd time).",
            tool_calls=[
                ToolCallSpec(
                    id="loop_2",
                    name="get_service_status",
                    args={"service_name": "  payments-api  "},
                )
            ],
        ),
        ModelResponse(
            reasoning="Stuck repeating identical get_service_status call (3rd time).",
            tool_calls=[
                ToolCallSpec(
                    id="loop_3",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Should never reach step 4 after doom-loop detection.",
            content="Unreachable turn.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Repeatedly inspect payments-api until loop protection triggers",
            "config": {"max_steps": 10},
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "FAILED"
    assert run["step_count"] == 3
    assert run["completed_at"] is not None
    assert run["error"] is not None
    assert run["error"]["code"] == "LOOP_DETECTED"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_calls = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_calls) == 2

    limit_events = [e for e in events if e["event_type"] == "limit_reached"]
    assert len(limit_events) == 1
    assert limit_events[0]["tool_name"] == "get_service_status"
    assert limit_events[0]["error"]["code"] == "LOOP_DETECTED"
    assert events[-1]["event_type"] == "run_failed"
    assert events[-1]["error"]["code"] == "LOOP_DETECTED"


async def test_distinct_tool_arguments_do_not_false_positive_doom_loop_detection(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(doom_loop_threshold=3))

    client.model.queue_turns(
        ModelResponse(
            reasoning="Inspect payments-api.",
            tool_calls=[
                ToolCallSpec(
                    id="diff_1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Inspect auth-service.",
            tool_calls=[
                ToolCallSpec(
                    id="diff_2",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Inspect billing-api.",
            tool_calls=[
                ToolCallSpec(
                    id="diff_3",
                    name="get_service_status",
                    args={"service_name": "billing-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Inspect redis-cache.",
            tool_calls=[
                ToolCallSpec(
                    id="diff_4",
                    name="get_service_status",
                    args={"service_name": "redis-cache"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Completed multi-service inspection without duplicate calls.",
            content="Inspected all four services cleanly.",
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Inspect four distinct services"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["error"] is None

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e for e in events if e["event_type"] == "limit_reached"] == []
    assert len([e for e in events if e["event_type"] == "tool_call"]) == 4


async def test_stale_worker_lease_is_atomically_reclaimed_after_expiry_and_completes_run(
    harness_factory: HarnessFactory,
) -> None:
    import asyncio
    from datetime import UTC, datetime, timedelta

    from ops_harness.worker.runner import Worker

    client = await harness_factory(settings=_fast_settings())
    client.model.queue_turns(
        ModelResponse(
            reasoning="Verified billing-api health after worker recovery.",
            content="billing-api is healthy after stale-lease job recovery.",
        )
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Verify billing-api health after worker crash"},
    )
    assert submit.status_code == 202
    created = submit.json()
    run_id = created["run_id"]
    job_id = created["job_id"]

    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    # Simulate crashed worker claiming the job and dying without completing or renewing
    crashed_claim = await client.container.storage.claim_next_job(
        "worker-crashed",
        lease_seconds=30,
        now=t0,
    )
    assert crashed_claim is not None
    assert crashed_claim.job_id == job_id
    assert crashed_claim.status == "PROCESSING"
    assert crashed_claim.attempts == 1
    assert crashed_claim.worker_id == "worker-crashed"

    worker_b = Worker(
        storage=client.container.storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-b",
        lease_seconds=60,
    )
    worker_c = Worker(
        storage=client.container.storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-c",
        lease_seconds=60,
    )

    # Before lease expiry, another worker MUST NOT steal the active lease
    early = await worker_b.process_next_job(now=t0 + timedelta(seconds=15))
    assert early is None

    # After lease expiry, two workers race to reclaim — exactly ONE wins atomically
    t_expired = t0 + timedelta(seconds=31)
    reclaimed_results = await asyncio.gather(
        worker_b.process_next_job(now=t_expired),
        worker_c.process_next_job(now=t_expired),
    )
    winners = [job for job in reclaimed_results if job is not None]
    assert len(winners) == 1
    reclaimed = winners[0]
    assert reclaimed.job_id == job_id
    assert reclaimed.status == "COMPLETED"
    assert reclaimed.attempts == 2
    assert reclaimed.worker_id in {"worker-b", "worker-c"}
    assert reclaimed.locked_at == t_expired
    assert reclaimed.lease_expires_at == t_expired + timedelta(seconds=60)

    # Crashed worker zombie cannot renew or complete the job it lost ownership of
    assert (
        await client.container.storage.renew_job_lease(
            job_id,
            "worker-crashed",
            lease_seconds=30,
            now=t_expired,
        )
        is False
    )
    assert await client.container.storage.complete_job(job_id, "worker-crashed") is None

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "billing-api is healthy after stale-lease job recovery" in run["final_response"]


async def test_mongo_storage_claim_next_job_atomically_reclaims_expired_leases() -> None:
    from datetime import UTC, datetime, timedelta
    from typing import Any

    from pymongo import ASCENDING, ReturnDocument

    from ops_harness.domain.enums import JobStatus, JobType
    from ops_harness.storage.mongo import MongoStorageBundle

    t_now = datetime(2026, 6, 1, 12, 5, 0, tzinfo=UTC)
    captured: dict[str, Any] = {}

    class _FakeJobsCollection:
        async def find_one_and_update(
            self,
            filter_doc: dict[str, Any],
            update_doc: dict[str, Any],
            *,
            sort: list[tuple[str, int]],
            return_document: Any,
        ) -> dict[str, Any]:
            captured["filter"] = filter_doc
            captured["update"] = update_doc
            captured["sort"] = sort
            captured["return_document"] = return_document
            return {
                "_id": "job_reclaimed_1",
                "job_id": "job_reclaimed_1",
                "run_id": "run_1",
                "job_type": JobType.START_RUN.value,
                "payload": {},
                "status": JobStatus.PROCESSING.value,
                "worker_id": "worker-reclaimer",
                "locked_at": t_now,
                "lease_expires_at": t_now + timedelta(seconds=45),
                "attempts": 2,
                "error": None,
                "created_at": t_now - timedelta(minutes=2),
                "updated_at": t_now,
            }

    bundle = object.__new__(MongoStorageBundle)
    bundle._db = {"jobs": _FakeJobsCollection()}  # type: ignore[assignment]

    claimed = await bundle.claim_next_job("worker-reclaimer", lease_seconds=45, now=t_now)
    assert claimed is not None
    assert claimed.job_id == "job_reclaimed_1"
    assert claimed.worker_id == "worker-reclaimer"
    assert claimed.attempts == 2
    assert claimed.lease_expires_at == t_now + timedelta(seconds=45)

    assert captured["filter"] == {
        "$or": [
            {"status": JobStatus.QUEUED.value},
            {
                "status": JobStatus.PROCESSING.value,
                "lease_expires_at": {"$lte": t_now},
            },
        ]
    }
    assert captured["update"]["$set"]["status"] == JobStatus.PROCESSING.value
    assert captured["update"]["$set"]["worker_id"] == "worker-reclaimer"
    assert captured["update"]["$set"]["locked_at"] == t_now
    assert captured["update"]["$set"]["lease_expires_at"] == t_now + timedelta(seconds=45)
    assert captured["update"]["$inc"] == {"attempts": 1}
    assert captured["sort"] == [("created_at", ASCENDING)]
    assert captured["return_document"] == ReturnDocument.AFTER


async def test_llm_turn_exceeding_max_duration_terminates_cleanly_as_timed_out(
    harness_factory: HarnessFactory,
) -> None:
    import asyncio
    from typing import Any

    class _SlowModelAdapter:
        @property
        def provider_name(self) -> str:
            return "mock-slow"

        async def ainvoke(
            self,
            messages: Sequence[BaseMessage],
            *,
            tools: Sequence[Any] = (),
            callbacks: Sequence[Any] = (),
            timeout_seconds: float | None = None,
        ) -> ModelResponse:
            del messages, tools, callbacks, timeout_seconds
            await asyncio.sleep(0.3)
            return ModelResponse(content="Too late")

    import httpx

    from ops_harness.api.app import create_app
    from ops_harness.runtime import build_container
    from ops_harness.storage.memory import InMemoryStorageBundle

    del harness_factory
    container = build_container(
        _fast_settings(),
        storage=InMemoryStorageBundle(),
        model_adapter=_SlowModelAdapter(),
    )
    await container.startup()
    app = create_app(container=container)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as http:
            submit = await http.post(
                "/api/v1/runs",
                json={
                    "objective": "Test wall-clock timeout during slow LLM call",
                    "config": {"max_duration_seconds": 0.04},
                },
            )
            assert submit.status_code == 202
            run_id = submit.json()["run_id"]

            job = await container.worker.process_next_job()
            assert job is not None
            assert job.status == "COMPLETED"

            run = (await http.get(f"/api/v1/runs/{run_id}")).json()
            assert run["status"] == "TIMED_OUT"
            assert run["error"]["code"] == "TIMED_OUT"

            events = (await http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
            assert any(
                e["event_type"] == "limit_reached" and e["error"]["code"] == "TIMED_OUT"
                for e in events
            )
            assert events[-1]["event_type"] == "run_failed"
    finally:
        await container.shutdown()


async def test_default_mock_mode_handles_debug_faults_for_postman_demos(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=0.01)
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Investigate payments-api latency under fault injection",
            "debug_faults": {
                "get_service_status": {"mode": "transient_error", "fail_times": 1},
                "search_knowledge_base": {
                    "mode": "permanent_error",
                    "error_message": "Simulated KB maintenance outage",
                },
            },
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "payments-api" in run["final_response"]
    assert "Simulated KB maintenance outage" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert len([e for e in events if e["event_type"] == "tool_retry"]) == 1
    assert len([e for e in events if e["event_type"] == "tool_error"]) == 1
    assert len([e for e in events if e["event_type"] == "tool_call"]) == 1


async def test_reclaimed_start_run_after_crash_resumes_with_vertex_formatting() -> None:
    import asyncio
    from datetime import timedelta
    from typing import Any

    import httpx
    import httpx2

    from ops_harness.api.app import create_app
    from ops_harness.domain.models import utc_now
    from ops_harness.llm.vertex import VertexAnthropicModelAdapter
    from ops_harness.runtime import build_container
    from ops_harness.storage.memory import InMemoryStorageBundle
    from ops_harness.worker.runner import Worker

    turn2_entered = asyncio.Event()
    captured_bodies: list[dict[str, Any]] = []
    call_num = 0

    async def vertex_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal call_num
        call_num += 1
        body = json.loads(request.content.decode())
        captured_bodies.append(body)
        if call_num == 1:
            return httpx2.Response(
                200,
                json={
                    "id": "msg_crash_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5@20250929",
                    "content": [
                        {
                            "type": "text",
                            "text": "<reasoning>Inspecting payments-api telemetry.</reasoning>",
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_crash_1",
                            "name": "get_service_status",
                            "input": {"service_name": "payments-api"},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 50, "output_tokens": 25},
                },
            )
        if call_num == 2:
            # Simulate hard worker crash right as Turn 2 LLM starts (after Step 1 + tool checkpoint)
            turn2_entered.set()
            await asyncio.Event().wait()
        return httpx2.Response(
            200,
            json={
                "id": "msg_crash_3",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5@20250929",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<reasoning>Recovered cleanly from checkpoint.</reasoning>\n"
                            "payments-api is in outage after checkpoint recovery."
                        ),
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 90, "output_tokens": 30},
            },
        )

    settings = _fast_settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-4-5@20250929",
        anthropic_vertex_project_id="ops-crash-test",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_crash_test",
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(vertex_handler)) as mock_http:
        adapter = VertexAnthropicModelAdapter.from_settings(settings, async_http_client=mock_http)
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
            ) as http:
                submit = await http.post(
                    "/api/v1/runs",
                    json={"objective": "Diagnose payments-api across mid-run worker crash"},
                )
                assert submit.status_code == 202
                run_id = submit.json()["run_id"]
                job_id = submit.json()["job_id"]

                t0 = utc_now()
                worker_1 = Worker(
                    storage=container.storage,
                    orchestrator=container.orchestrator,
                    worker_id="worker-crash-1",
                    lease_seconds=30,
                )
                w1_task = asyncio.create_task(worker_1.process_next_job(now=t0))
                await turn2_entered.wait()
                w1_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await w1_task

                # Job is still PROCESSING with worker-crash-1; run is RUNNING with checkpoint
                stuck_job = await container.storage.get_job(job_id)
                assert stuck_job is not None
                assert stuck_job.status == "PROCESSING"

                # Worker 2 reclaims the expired lease and resumes cleanly
                worker_2 = Worker(
                    storage=container.storage,
                    orchestrator=container.orchestrator,
                    worker_id="worker-recover-2",
                    lease_seconds=60,
                )
                reclaimed = await worker_2.process_next_job(now=t0 + timedelta(seconds=45))
                assert reclaimed is not None
                assert reclaimed.job_id == job_id
                assert reclaimed.attempts == 2
                assert reclaimed.status == "COMPLETED"

                run = (await http.get(f"/api/v1/runs/{run_id}")).json()
                assert run["status"] == "COMPLETED"
                assert run["step_count"] == 2
                assert "checkpoint recovery" in run["final_response"]

                # Inspect the Vertex Anthropic payload sent on recovery (call #3):
                # Must have single system prompt and zero duplicate initial user messages!
                recovered_body = captured_bodies[-1]
                assert len(recovered_body["messages"]) == 3
                assert [m["role"] for m in recovered_body["messages"]] == [
                    "user",
                    "assistant",
                    "user",
                ]

                events = (await http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
                assert [e["event_type"] for e in events].count("run_started") == 1
                assert [e["event_type"] for e in events].count("tool_call") == 1
                assert [e["event_type"] for e in events].count("run_completed") == 1
        finally:
            await container.shutdown()


async def test_reclaimed_jobs_after_paused_terminal_and_continue_states_are_idempotent(
    harness_factory: HarnessFactory,
) -> None:
    import asyncio
    from datetime import timedelta

    from langchain_core.messages import HumanMessage

    from ops_harness.domain.enums import JobStatus
    from ops_harness.domain.models import utc_now
    from ops_harness.worker.runner import Worker

    client = await harness_factory(settings=_fast_settings())
    storage = client.container.storage

    async def _simulate_stale_reclaim(job_id: str, worker_id: str) -> None:
        """Reset a job to expired PROCESSING as if worker died before complete_job()."""
        t_past = utc_now() - timedelta(seconds=120)
        stored = storage._jobs[job_id]  # type: ignore[attr-defined]
        storage._jobs[job_id] = stored.model_copy(  # type: ignore[attr-defined]
            update={
                "status": JobStatus.PROCESSING,
                "worker_id": "worker-died-before-ack",
                "locked_at": t_past,
                "lease_expires_at": t_past + timedelta(seconds=30),
            }
        )
        reclaimer = Worker(
            storage=storage,
            orchestrator=client.container.orchestrator,
            worker_id=worker_id,
            lease_seconds=60,
        )
        reclaimed = await reclaimer.process_next_job()
        assert reclaimed is not None
        assert reclaimed.job_id == job_id
        assert reclaimed.status == JobStatus.COMPLETED

    # 1. START_RUN reclaimed after already reaching WAITING_APPROVAL
    client.model.queue_turns(
        ModelResponse(
            reasoning="Proposing incident for approval.",
            tool_calls=[
                ToolCallSpec(
                    id="call_replay_apr",
                    name="create_incident",
                    args={
                        "title": "payments-api outage",
                        "description": "High 5xx rate.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(reasoning="Done after approval.", content="Incident confirmed."),
    )
    sub_apr = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api outage"},
    )
    apr_run_id = sub_apr.json()["run_id"]
    apr_start_job_id = sub_apr.json()["job_id"]
    await client.drain_worker()
    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}")).json()["status"] == (
        "WAITING_APPROVAL"
    )
    trace_count_before = (
        await client.http.get(f"/api/v1/runs/{apr_run_id}/trace")
    ).json()["count"]

    await _simulate_stale_reclaim(apr_start_job_id, "worker-reclaim-apr-start")

    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}")).json()["status"] == (
        "WAITING_APPROVAL"
    )
    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}/trace")).json()[
        "count"
    ] == trace_count_before

    # Approve and complete, then replay RESUME_APPROVAL -> must remain COMPLETED with no dupes
    approve_resp = await client.http.post(
        f"/api/v1/runs/{apr_run_id}/approval",
        json={"decision": "approve", "reviewer": "ic@example.com"},
    )
    resume_apr_job_id = approve_resp.json()["job_id"]
    await client.drain_worker()
    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}")).json()["status"] == "COMPLETED"
    trace_after_approve = (
        await client.http.get(f"/api/v1/runs/{apr_run_id}/trace")
    ).json()["count"]

    await _simulate_stale_reclaim(resume_apr_job_id, "worker-reclaim-apr-resume")

    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}")).json()["status"] == "COMPLETED"
    assert (await client.http.get(f"/api/v1/runs/{apr_run_id}/trace")).json()[
        "count"
    ] == trace_after_approve
    assert (await client.http.get("/api/v1/incidents", params={"run_id": apr_run_id})).json()[
        "count"
    ] == 1

    # 2. START_RUN reclaimed after already reaching MAX_STEPS_EXCEEDED
    client.model.queue_turns(
        ModelResponse(
            reasoning="Step 1 tool call.",
            tool_calls=[
                ToolCallSpec(
                    id="call_max_1",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        )
    )
    sub_max = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Inspect auth-service", "config": {"max_steps": 1}},
    )
    max_run_id = sub_max.json()["run_id"]
    max_job_id = sub_max.json()["job_id"]
    await client.drain_worker()
    assert (await client.http.get(f"/api/v1/runs/{max_run_id}")).json()["status"] == (
        "MAX_STEPS_EXCEEDED"
    )
    max_trace_before = (await client.http.get(f"/api/v1/runs/{max_run_id}/trace")).json()["count"]

    await _simulate_stale_reclaim(max_job_id, "worker-reclaim-max-steps")

    assert (await client.http.get(f"/api/v1/runs/{max_run_id}")).json()["status"] == (
        "MAX_STEPS_EXCEEDED"
    )
    assert (await client.http.get(f"/api/v1/runs/{max_run_id}/trace")).json()[
        "count"
    ] == max_trace_before

    # 3. CONTINUE_RUN mid-turn crash recovery + post-completion replay: zero duplicate HumanMessage
    from typing import Any

    from ops_harness.llm.scripted import ScriptedModelAdapter

    turn2_step2_entered = asyncio.Event()
    turn2_step2_crashed = False
    observed_human_messages: list[list[str]] = []

    class _ContinueCrashAdapter(ScriptedModelAdapter):
        async def ainvoke(
            self,
            messages: Sequence[BaseMessage],
            *,
            tools: Sequence[Any] = (),
            callbacks: Sequence[Any] = (),
            timeout_seconds: float | None = None,
        ) -> ModelResponse:
            nonlocal turn2_step2_crashed
            humans = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
            if len(humans) >= 2 and any(isinstance(m, ToolMessage) for m in messages):
                observed_human_messages.append(humans)
                if not turn2_step2_crashed:
                    turn2_step2_crashed = True
                    turn2_step2_entered.set()
                    await asyncio.Event().wait()
                return ModelResponse(
                    reasoning="Recovered CONTINUE_RUN mid-turn cleanly.",
                    content="Follow-up completed without duplicating HumanMessage.",
                )
            return await super().ainvoke(
                messages,
                tools=tools,
                callbacks=callbacks,
                timeout_seconds=timeout_seconds,
            )

    cont_model = _ContinueCrashAdapter(
        turns=[
            ModelResponse(reasoning="Turn 1 done.", content="auth-service is healthy."),
            ModelResponse(
                reasoning="Turn 2 step 1: check billing-api.",
                tool_calls=[
                    ToolCallSpec(
                        id="call_cont_1",
                        name="get_service_status",
                        args={"service_name": "billing-api"},
                    )
                ],
            ),
        ]
    )
    cont_client = await harness_factory(settings=_fast_settings(), model=cont_model)
    cont_storage = cont_client.container.storage

    sub_cont = await cont_client.http.post(
        "/api/v1/runs", json={"objective": "Check auth-service"}
    )
    cont_run_id = sub_cont.json()["run_id"]
    await cont_client.drain_worker()
    assert (await cont_client.http.get(f"/api/v1/runs/{cont_run_id}")).json()["status"] == (
        "COMPLETED"
    )

    cont_resp = await cont_client.http.post(
        f"/api/v1/runs/{cont_run_id}/input",
        json={"message": "Also inspect billing-api"},
    )
    cont_job_id = cont_resp.json()["job_id"]

    t_cont = utc_now()
    w_cont_1 = Worker(
        storage=cont_storage,
        orchestrator=cont_client.container.orchestrator,
        worker_id="worker-cont-crash",
        lease_seconds=30,
    )
    w_cont_task = asyncio.create_task(w_cont_1.process_next_job(now=t_cont))
    await turn2_step2_entered.wait()
    w_cont_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await w_cont_task

    w_cont_2 = Worker(
        storage=cont_storage,
        orchestrator=cont_client.container.orchestrator,
        worker_id="worker-cont-recover",
        lease_seconds=60,
    )
    recovered_cont = await w_cont_2.process_next_job(now=t_cont + timedelta(seconds=45))
    assert recovered_cont is not None
    assert recovered_cont.status == JobStatus.COMPLETED

    assert observed_human_messages[-1] == [
        "Check auth-service",
        "Also inspect billing-api",
    ]
    cont_events = (await cont_client.http.get(f"/api/v1/runs/{cont_run_id}/trace")).json()["events"]
    assert (
        sum(
            1
            for e in cont_events
            if e["event_type"] == "input_received" and e["job_id"] == cont_job_id
        )
        == 1
    )

    # Replaying the already-completed CONTINUE_RUN job must be a strict no-op
    cont_trace_count = len(cont_events)
    t_past = utc_now() - timedelta(seconds=120)
    stored_cont = cont_storage._jobs[cont_job_id]  # type: ignore[attr-defined]
    cont_storage._jobs[cont_job_id] = stored_cont.model_copy(  # type: ignore[attr-defined]
        update={
            "status": JobStatus.PROCESSING,
            "worker_id": "worker-died-before-ack",
            "locked_at": t_past,
            "lease_expires_at": t_past + timedelta(seconds=30),
        }
    )
    reclaim_done = await Worker(
        storage=cont_storage,
        orchestrator=cont_client.container.orchestrator,
        worker_id="worker-cont-replay-done",
        lease_seconds=60,
    ).process_next_job()
    assert reclaim_done is not None
    assert reclaim_done.status == JobStatus.COMPLETED
    assert (await cont_client.http.get(f"/api/v1/runs/{cont_run_id}")).json()["status"] == (
        "COMPLETED"
    )
    assert (await cont_client.http.get(f"/api/v1/runs/{cont_run_id}/trace")).json()[
        "count"
    ] == cont_trace_count


async def test_worker_survives_transient_heartbeat_and_poll_errors_without_crashing(
    harness_factory: HarnessFactory,
) -> None:
    import asyncio
    from datetime import datetime
    from typing import Any

    from ops_harness.domain.enums import JobStatus
    from ops_harness.domain.models import JobRecord
    from ops_harness.llm.scripted import ScriptedModelAdapter
    from ops_harness.storage.memory import InMemoryStorageBundle
    from ops_harness.worker.runner import Worker

    heartbeat_errors = 0
    poll_errors = 0

    class _FlakyWorkerStorage(InMemoryStorageBundle):
        async def renew_job_lease(
            self,
            job_id: str,
            worker_id: str,
            lease_seconds: int,
            *,
            now: datetime | None = None,
        ) -> bool:
            nonlocal heartbeat_errors
            if heartbeat_errors == 0:
                heartbeat_errors += 1
                raise ConnectionError("Transient MongoDB heartbeat error")
            return await super().renew_job_lease(job_id, worker_id, lease_seconds, now=now)

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: int,
            *,
            now: datetime | None = None,
        ) -> JobRecord | None:
            nonlocal poll_errors
            if poll_errors < 2 and worker_id == "worker-daemon-resilient":
                poll_errors += 1
                raise ConnectionError("Transient MongoDB poll error")
            return await super().claim_next_job(worker_id, lease_seconds, now=now)

    class _SlightlySlowModel(ScriptedModelAdapter):
        async def ainvoke(
            self,
            messages: Sequence[BaseMessage],
            *,
            tools: Sequence[Any] = (),
            callbacks: Sequence[Any] = (),
            timeout_seconds: float | None = None,
        ) -> ModelResponse:
            await asyncio.sleep(0.05)
            return await super().ainvoke(
                messages,
                tools=tools,
                callbacks=callbacks,
                timeout_seconds=timeout_seconds,
            )

    storage = _FlakyWorkerStorage()
    model = _SlightlySlowModel(
        turns=[
            ModelResponse(reasoning="Completed despite heartbeat blip.", content="Run 1 ok."),
            ModelResponse(reasoning="Completed despite poll blips.", content="Run 2 ok."),
        ]
    )
    client = await harness_factory(settings=_fast_settings(), storage=storage, model=model)

    # 1. Transient renew_job_lease failure MUST NOT fail or crash process_next_job
    sub1 = await client.http.post("/api/v1/runs", json={"objective": "Heartbeat resilience test"})
    run1_id = sub1.json()["run_id"]
    worker_hb = Worker(
        storage=storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-hb-resilient",
        lease_seconds=30,
        heartbeat_seconds=0.01,
    )
    job1 = await worker_hb.process_next_job()
    assert job1 is not None
    assert job1.status == JobStatus.COMPLETED
    assert heartbeat_errors == 1
    assert (await client.http.get(f"/api/v1/runs/{run1_id}")).json()["status"] == "COMPLETED"

    # 2. Transient claim_next_job failures MUST NOT crash run_forever daemon loop
    sub2 = await client.http.post("/api/v1/runs", json={"objective": "Poll-loop resilience test"})
    run2_id = sub2.json()["run_id"]

    stop_event = asyncio.Event()
    daemon = Worker(
        storage=storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-daemon-resilient",
        lease_seconds=30,
        heartbeat_seconds=0.05,
        poll_interval_seconds=0.01,
    )
    daemon_task = asyncio.create_task(daemon.run_forever(stop_event=stop_event))
    try:
        for _ in range(100):
            body = (await client.http.get(f"/api/v1/runs/{run2_id}")).json()
            if body["status"] == "COMPLETED":
                break
            await asyncio.sleep(0.01)
    finally:
        stop_event.set()
        await asyncio.wait_for(daemon_task, timeout=2.0)

    assert poll_errors == 2
    assert (await client.http.get(f"/api/v1/runs/{run2_id}")).json()["status"] == "COMPLETED"


async def test_tool_execution_and_retry_backoff_clamp_to_run_wall_clock_deadline(
    harness_factory: HarnessFactory,
) -> None:
    import time

    # 1. Huge retry backoff (5s) MUST be clamped against tight max_duration_seconds (0.06s)
    client_retry = await harness_factory(
        settings=_fast_settings(tool_max_retries=2, tool_retry_base_delay_seconds=5.0)
    )
    client_retry.model.queue_turns(
        ModelResponse(
            reasoning="Fetch payments-api telemetry.",
            tool_calls=[
                ToolCallSpec(
                    id="call_clamp_retry",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(reasoning="Unreachable.", content="Should have timed out."),
    )

    sub_retry = await client_retry.http.post(
        "/api/v1/runs",
        json={
            "objective": "Verify retry backoff respects max_duration_seconds",
            "config": {"max_duration_seconds": 0.06, "tool_timeout_seconds": 5.0},
            "debug_faults": {
                "get_service_status": {"mode": "transient_error", "fail_times": 2},
            },
        },
    )
    assert sub_retry.status_code == 202
    retry_run_id = sub_retry.json()["run_id"]

    t_start = time.perf_counter()
    await client_retry.drain_worker()
    elapsed_retry = time.perf_counter() - t_start

    assert elapsed_retry < 0.5, f"Retry backoff overshot run deadline: {elapsed_retry:.2f}s"
    retry_run = (await client_retry.http.get(f"/api/v1/runs/{retry_run_id}")).json()
    assert retry_run["status"] == "TIMED_OUT"
    assert retry_run["error"]["code"] == "TIMED_OUT"
    assert retry_run["error"]["details"]["limit"] == "max_duration_seconds"

    # 2. Multi-tool batch: Tool 1 clamped to remaining deadline; Tool 2 NEVER executes
    client_batch = await harness_factory(
        settings=_fast_settings(tool_max_retries=0, tool_retry_base_delay_seconds=0.0)
    )
    client_batch.model.queue_turns(
        ModelResponse(
            reasoning="Inspect status and runbooks in one batch.",
            tool_calls=[
                ToolCallSpec(
                    id="call_clamp_t1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                ),
                ToolCallSpec(
                    id="call_clamp_t2",
                    name="search_knowledge_base",
                    args={"query": "payments-api"},
                ),
            ],
        ),
        ModelResponse(reasoning="Unreachable.", content="Should not reach turn 2."),
    )
    sub_batch = await client_batch.http.post(
        "/api/v1/runs",
        json={
            "objective": "Verify sequential tool batch stops when wall-clock expires",
            "config": {"max_duration_seconds": 0.06, "tool_timeout_seconds": 5.0},
            "debug_faults": {
                "get_service_status": {"mode": "timeout", "delay_seconds": 3.0},
            },
        },
    )
    batch_run_id = sub_batch.json()["run_id"]

    t_batch = time.perf_counter()
    await client_batch.drain_worker()
    elapsed_batch = time.perf_counter() - t_batch

    assert elapsed_batch < 0.5, f"Tool timeout was not clamped to deadline: {elapsed_batch:.2f}s"
    batch_run = (await client_batch.http.get(f"/api/v1/runs/{batch_run_id}")).json()
    assert batch_run["status"] == "TIMED_OUT"
    assert batch_run["error"]["code"] == "TIMED_OUT"
    assert batch_run["error"]["details"]["limit"] == "max_duration_seconds"
    batch_events = (await client_batch.http.get(f"/api/v1/runs/{batch_run_id}/trace")).json()[
        "events"
    ]
    assert not any(
        e.get("tool_name") == "search_knowledge_base" for e in batch_events
    ), "Second tool in batch must not run after deadline expired"
    limit_events = [e for e in batch_events if e["event_type"] == "limit_reached"]
    assert len(limit_events) == 1
    assert limit_events[0]["output_payload"]["limit"] == "max_duration_seconds"


async def test_llm_timeout_distinguishes_per_call_llm_timeout_from_run_max_duration(
    harness_factory: HarnessFactory,
) -> None:
    import asyncio
    from typing import Any

    class _SlowLlmAdapter:
        @property
        def provider_name(self) -> str:
            return "mock-slow"

        async def ainvoke(
            self,
            messages: Sequence[BaseMessage],
            *,
            tools: Sequence[Any] = (),
            callbacks: Sequence[Any] = (),
            timeout_seconds: float | None = None,
        ) -> ModelResponse:
            del messages, tools, callbacks, timeout_seconds
            await asyncio.sleep(0.3)
            return ModelResponse(content="Too late")

    # 1. Per-call llm_timeout_seconds (0.04s) < max_duration_seconds (10.0s)
    client_llm = await harness_factory(
        settings=_fast_settings(llm_timeout_seconds=0.04),
        model=_SlowLlmAdapter(),  # type: ignore[arg-type]
    )
    sub_llm = await client_llm.http.post(
        "/api/v1/runs",
        json={
            "objective": "Trigger per-call LLM timeout",
            "config": {"max_duration_seconds": 10.0},
        },
    )
    llm_run_id = sub_llm.json()["run_id"]
    await client_llm.drain_worker()

    llm_run = (await client_llm.http.get(f"/api/v1/runs/{llm_run_id}")).json()
    assert llm_run["status"] == "TIMED_OUT"
    assert llm_run["error"]["code"] == "TIMED_OUT"
    assert llm_run["error"]["details"]["limit"] == "llm_timeout_seconds"
    llm_events = (await client_llm.http.get(f"/api/v1/runs/{llm_run_id}/trace")).json()["events"]
    llm_limits = [e for e in llm_events if e["event_type"] == "limit_reached"]
    assert len(llm_limits) == 1
    assert llm_limits[0]["output_payload"]["limit"] == "llm_timeout_seconds"

    # 2. Run max_duration_seconds (0.04s) < llm_timeout_seconds (10.0s)
    client_dur = await harness_factory(
        settings=_fast_settings(llm_timeout_seconds=10.0),
        model=_SlowLlmAdapter(),  # type: ignore[arg-type]
    )
    sub_dur = await client_dur.http.post(
        "/api/v1/runs",
        json={
            "objective": "Trigger run wall-clock deadline during LLM call",
            "config": {"max_duration_seconds": 0.04},
        },
    )
    dur_run_id = sub_dur.json()["run_id"]
    await client_dur.drain_worker()

    dur_run = (await client_dur.http.get(f"/api/v1/runs/{dur_run_id}")).json()
    assert dur_run["status"] == "TIMED_OUT"
    assert dur_run["error"]["code"] == "TIMED_OUT"
    assert dur_run["error"]["details"]["limit"] == "max_duration_seconds"
    dur_events = (await client_dur.http.get(f"/api/v1/runs/{dur_run_id}/trace")).json()["events"]
    dur_limits = [e for e in dur_events if e["event_type"] == "limit_reached"]
    assert len(dur_limits) == 1
    assert dur_limits[0]["output_payload"]["limit"] == "max_duration_seconds"


async def test_valid_fenced_json_block_with_trailing_markdown_prose_is_not_malformed(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(max_malformed_retries=2))

    # 1. Valid fenced ```json ... ``` block followed by Markdown prose -> COMPLETED, 0 malformed
    valid_markdown_with_json = (
        "```json\n"
        '{"service": "payments-api", "status": "outage", "latency_p95_ms": 4850}\n'
        "```\n\n"
        "Recommended next step: roll back `payments-api` deployment `v4.18.2`."
    )
    client.model.queue_turns(
        ModelResponse(
            reasoning="Formatting summary JSON block followed by markdown action items.",
            content=valid_markdown_with_json,
        )
    )
    sub_ok = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize payments-api status with JSON and next steps"},
    )
    ok_run_id = sub_ok.json()["run_id"]
    await client.drain_worker()

    ok_run = (await client.http.get(f"/api/v1/runs/{ok_run_id}")).json()
    assert ok_run["status"] == "COMPLETED"
    assert "roll back" in ok_run["final_response"]
    ok_events = (await client.http.get(f"/api/v1/runs/{ok_run_id}/trace")).json()["events"]
    assert [e for e in ok_events if e["event_type"] == "llm_malformed"] == []

    # 2. Broken JSON inside fenced ```json ... ``` block + trailing prose -> triggers llm_malformed
    broken_markdown_json = (
        "```json\n"
        '{"service": "payments-api", \n'
        "```\n\n"
        "Trailing text after broken JSON block."
    )
    client.model.queue_turns(
        ModelResponse(content=broken_markdown_json, tool_calls=[]),
        ModelResponse(
            reasoning="Corrected malformed JSON response.",
            content="payments-api is in outage; recommend rollback.",
        ),
    )
    sub_bad = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize payments-api with broken fenced JSON first"},
    )
    bad_run_id = sub_bad.json()["run_id"]
    await client.drain_worker()

    bad_run = (await client.http.get(f"/api/v1/runs/{bad_run_id}")).json()
    assert bad_run["status"] == "COMPLETED"
    bad_events = (await client.http.get(f"/api/v1/runs/{bad_run_id}/trace")).json()["events"]
    assert len([e for e in bad_events if e["event_type"] == "llm_malformed"]) == 1


async def test_analysis_tags_pre_tool_rationale_and_truncated_fragment_guard(
    harness_factory: HarnessFactory,
) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    client = await harness_factory(settings=_fast_settings(max_malformed_retries=2))
    observed_system_prompts: list[str] = []
    observed_reprompts: list[str] = []

    def _step1_pre_tool_plain_text(messages: Sequence[BaseMessage]) -> ModelResponse:
        sys_msgs = [str(m.content) for m in messages if isinstance(m, SystemMessage)]
        observed_system_prompts.extend(sys_msgs)
        return ModelResponse(
            content="Checking auth-service telemetry before summarizing status.",
            reasoning=None,
            tool_calls=[
                ToolCallSpec(
                    id="call_plain_text_rationale",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        )

    def _step2_analysis_tag(messages: Sequence[BaseMessage]) -> ModelResponse:
        del messages
        return ModelResponse(
            content=(
                "<analysis>Confirmed auth-service latency 42ms and 0.04% error rate.</analysis>\n"
                "auth-service is healthy and operating within SLO targets."
            ),
            reasoning=None,
            tool_calls=[],
        )

    client.model.queue_turns(_step1_pre_tool_plain_text, _step2_analysis_tag)

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service health"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    # System prompt must avoid <reasoning> / "step-by-step reasoning" anti-distillation trigger
    assert observed_system_prompts
    sys_prompt = observed_system_prompts[0]
    assert "<reasoning>" not in sys_prompt.lower()
    assert "step-by-step reasoning" not in sys_prompt.lower()
    assert "<analysis>" in sys_prompt

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["latest_reasoning"] == "Confirmed auth-service latency 42ms and 0.04% error rate."
    assert run["final_response"] == "auth-service is healthy and operating within SLO targets."
    assert "<analysis>" not in (run["final_response"] or "")

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    llm_events = [e for e in events if e["event_type"] == "llm_call"]
    assert len(llm_events) == 2
    assert llm_events[0]["reasoning"] == (
        "Checking auth-service telemetry before summarizing status."
    )
    assert llm_events[1]["reasoning"] == (
        "Confirmed auth-service latency 42ms and 0.04% error rate."
    )

    # Truncated fragments like "<" or "<analysis" MUST NOT silently complete as COMPLETED
    def _recover_after_truncated_fragments(messages: Sequence[BaseMessage]) -> ModelResponse:
        human_msgs = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        observed_reprompts.extend(human_msgs[1:])
        return ModelResponse(
            content="<analysis>Recovered cleanly.</analysis>\nauth-service is healthy.",
            reasoning=None,
            tool_calls=[],
        )

    client.model.queue_turns(
        ModelResponse(content="<", tool_calls=[]),
        ModelResponse(content="<analysis", tool_calls=[]),
        _recover_after_truncated_fragments,
    )

    frag_submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Verify truncated tag fragments do not complete silently"},
    )
    frag_run_id = frag_submit.json()["run_id"]
    await client.drain_worker()

    frag_run = (await client.http.get(f"/api/v1/runs/{frag_run_id}")).json()
    assert frag_run["status"] == "COMPLETED"
    assert frag_run["final_response"] == "auth-service is healthy."
    assert observed_reprompts
    for reprompt in observed_reprompts:
        assert "<reasoning>" not in reprompt.lower()
        assert "<analysis>" in reprompt

    frag_events = (await client.http.get(f"/api/v1/runs/{frag_run_id}/trace")).json()["events"]
    malformed_events = [e for e in frag_events if e["event_type"] == "llm_malformed"]
    assert len(malformed_events) == 2

    # Unclosed <analysis> tag and persistent "<" exhaust retries -> FAILED (never COMPLETED "<")
    client.model.queue_turns(
        ModelResponse(content="<analysis>The", tool_calls=[]),
        ModelResponse(content="<", tool_calls=[]),
        ModelResponse(content="<", tool_calls=[]),
    )
    fail_submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Verify persistent truncated fragments fail cleanly"},
    )
    fail_run_id = fail_submit.json()["run_id"]
    await client.drain_worker()

    fail_run = (await client.http.get(f"/api/v1/runs/{fail_run_id}")).json()
    assert fail_run["status"] == "FAILED"
    assert fail_run["final_response"] is None
    assert fail_run["error"]["code"] == "MALFORMED_LLM_RESPONSE"


async def test_vertex_refusal_with_truncated_content_fails_with_diagnostic_reason(
    harness_factory: HarnessFactory,
) -> None:
    import httpx2

    from ops_harness.llm.vertex import VertexAnthropicModelAdapter

    def refusal_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "msg_live_refusal",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "<"}],
                "stop_reason": "refusal",
                "stop_details": {
                    "type": "refusal",
                    "category": "reasoning_extraction",
                    "explanation": "Refused by Anthropic policy filter.",
                },
                "usage": {"input_tokens": 500, "output_tokens": 1},
            },
        )

    settings = _fast_settings(
        llm_provider="anthropic_vertex",
        anthropic_model="claude-sonnet-5-5",
        anthropic_vertex_project_id="ops-refusal-e2e",
        cloud_ml_region="global",
        anthropic_vertex_base_url="https://vertex-proxy.example.test/v1",
        anthropic_auth_token="tok_e2e_refusal",
        max_malformed_retries=1,
    )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(refusal_handler)) as mock_http:
        vertex_adapter = VertexAnthropicModelAdapter.from_settings(
            settings,
            async_http_client=mock_http,
        )
        client = await harness_factory(settings=settings, model=vertex_adapter)

        submit = await client.http.post(
            "/api/v1/runs",
            json={"objective": "Check notification-dispatcher status"},
        )
        assert submit.status_code == 202
        run_id = submit.json()["run_id"]
        await client.drain_worker()

        run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
        assert run["status"] == "FAILED"
        assert run["final_response"] is None
        assert run["error"]["code"] == "MALFORMED_LLM_RESPONSE"
        assert "reasoning_extraction" in run["error"]["message"]
        assert "Refused by Anthropic policy filter." in run["error"]["message"]

        events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
        llm_calls = [e for e in events if e["event_type"] == "llm_call"]
        malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
        assert len(llm_calls) == 2
        assert llm_calls[0]["output_payload"]["stop_reason"] == "refusal"
        assert len(malformed_events) == 2
        assert "reasoning_extraction" in malformed_events[0]["error"]["message"]


def test_context_window_trimmer_keeps_latest_turns_and_preserves_tool_pairs() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    from ops_harness.llm.base import estimate_message_tokens, trim_messages_to_token_budget

    sys_msg = SystemMessage(content="You are Ops Assistant.")
    turn1_h = HumanMessage(content="Turn 1: check auth-service " + ("x" * 240))
    turn1_ai_tc = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_t1",
                "name": "get_service_status",
                "args": {"service_name": "auth-service"},
                "type": "tool_call",
            }
        ],
    )
    turn1_tool = ToolMessage(
        content='{"found": true, "service_name": "auth-service", "status": "healthy"}',
        tool_call_id="call_t1",
        name="get_service_status",
    )
    turn1_ai = AIMessage(content="Turn 1 summary: auth-service is healthy " + ("y" * 240))

    turn2_h = HumanMessage(content="Turn 2: check payments-api now.")
    turn2_ai_tc = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_t2",
                "name": "get_service_status",
                "args": {"service_name": "payments-api"},
                "type": "tool_call",
            }
        ],
    )
    turn2_tool = ToolMessage(
        content='{"found": true, "service_name": "payments-api", "status": "outage"}',
        tool_call_id="call_t2",
        name="get_service_status",
    )

    all_msgs = [
        sys_msg,
        turn1_h,
        turn1_ai_tc,
        turn1_tool,
        turn1_ai,
        turn2_h,
        turn2_ai_tc,
        turn2_tool,
    ]
    # Budget large enough for system + turn 2, too tight for turn 1 + turn 2
    turn2_window = [sys_msg, turn2_h, turn2_ai_tc, turn2_tool]
    budget = sum(estimate_message_tokens(m) for m in turn2_window) + 5
    trimmed = trim_messages_to_token_budget(all_msgs, max_tokens=budget)

    assert trimmed.trimmed is True
    assert trimmed.dropped_count == 4
    assert trimmed.estimated_tokens <= budget
    assert trimmed.messages == [sys_msg, turn2_h, turn2_ai_tc, turn2_tool]
    assert isinstance(trimmed.messages[0], SystemMessage)
    assert isinstance(trimmed.messages[1], HumanMessage)


async def test_multi_turn_run_trims_oldest_turns_to_max_context_tokens_while_keeping_checkpoint(
    harness_factory: HarnessFactory,
) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    seen_prompts: list[list[BaseMessage]] = []

    def _capture_and_reply(reply_text: str) -> Callable[[Sequence[BaseMessage]], ModelResponse]:
        def _handler(messages: Sequence[BaseMessage]) -> ModelResponse:
            seen_prompts.append(list(messages))
            return ModelResponse(
                reasoning=f"Answering with {reply_text}",
                content=reply_text,
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            )

        return _handler

    # Tight budget: enough for SYSTEM_PROMPT (~330 tokens) + 1 latest turn, drops older turns
    client = await harness_factory(settings=_fast_settings(max_context_tokens=550))
    client.model.queue_turns(
        _capture_and_reply("Turn 1 complete. " + ("alpha " * 140)),
        _capture_and_reply("Turn 2 complete. " + ("beta " * 140)),
        _capture_and_reply("Turn 3 complete: latest turn fits within token threshold."),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Turn 1 objective: inspect auth-service " + ("detail " * 80)},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    follow_2 = await client.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Turn 2 follow-up: inspect checkout-service " + ("more " * 80)},
    )
    assert follow_2.status_code == 202
    await client.drain_worker()

    follow_3 = await client.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Turn 3 follow-up: confirm payments-api status."},
    )
    assert follow_3.status_code == 202
    await client.drain_worker()

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "Turn 3 complete" in run["final_response"]

    # Turn 3 prompt must preserve SystemMessage + latest HumanMessage while dropping older turns
    assert len(seen_prompts) == 3
    turn3_prompt = seen_prompts[2]
    assert isinstance(turn3_prompt[0], SystemMessage)
    assert isinstance(turn3_prompt[1], HumanMessage)
    combined_turn3 = "\n".join(str(m.content) for m in turn3_prompt)
    assert "Turn 3 follow-up" in combined_turn3
    assert "Turn 1 objective" not in combined_turn3

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    llm_calls = [e for e in events if e["event_type"] == "llm_call"]
    assert llm_calls[-1]["output_payload"]["context_window"]["trimmed"] is True
    assert llm_calls[-1]["output_payload"]["context_window"]["dropped_messages"] >= 2


async def test_transient_llm_provider_error_retries_with_backoff_and_recovers(
    harness_factory: HarnessFactory,
) -> None:
    class _SimulatedRateLimitError(RuntimeError):
        status_code = 429

    attempts = {"count": 0}

    def _flaky_llm(_messages: Sequence[BaseMessage]) -> ModelResponse:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise _SimulatedRateLimitError("429 Too Many Requests")
        return ModelResponse(
            reasoning="Recovered cleanly after transient 429 backoff.",
            content="auth-service is healthy after transient LLM retry.",
            usage=TokenUsage(input_tokens=30, output_tokens=15, total_tokens=45),
        )

    client = await harness_factory(
        settings=_fast_settings(llm_max_retries=2, llm_retry_base_delay_seconds=0.01)
    )
    client.model.queue_turns(_flaky_llm, _flaky_llm, _flaky_llm)

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service health"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert attempts["count"] == 3
    assert "recovered" in run["latest_reasoning"].lower()

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    llm_calls = [e for e in events if e["event_type"] == "llm_call"]
    assert len(llm_calls) == 1
    assert llm_calls[0]["attempt"] == 3


async def test_transient_llm_provider_error_exhaustion_fails_run_cleanly(
    harness_factory: HarnessFactory,
) -> None:
    class _SimulatedOverloadedError(RuntimeError):
        status_code = 529

    attempts = {"count": 0}

    def _always_overloaded(_messages: Sequence[BaseMessage]) -> ModelResponse:
        attempts["count"] += 1
        raise _SimulatedOverloadedError("529 Overloaded")

    client = await harness_factory(
        settings=_fast_settings(llm_max_retries=1, llm_retry_base_delay_seconds=0.01)
    )
    client.model.queue_turns(_always_overloaded, _always_overloaded)

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service health"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    jobs = await client.drain_worker()

    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"
    assert attempts["count"] == 2

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "FAILED"
    assert run["error"]["code"] == "INTERNAL_ERROR"
    assert run["error"]["details"]["transient"] is True
    assert run["error"]["details"]["status_code"] == 529
    assert run["error"]["details"]["attempts"] == 2


async def test_max_tokens_truncated_llm_response_triggers_malformed_recovery(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory(settings=_fast_settings(max_malformed_retries=2))
    client.model.queue_turns(
        ModelResponse(
            reasoning="Starting summary",
            content="payments-api is currently experiencing a severe outage caused by",
            stop_reason="max_tokens",
            usage=TokenUsage(input_tokens=40, output_tokens=50, total_tokens=90),
        ),
        ModelResponse(
            reasoning="Providing concise complete summary within token limit.",
            content="payments-api is in outage (34.5% errors) due to DB pool exhaustion.",
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=55, output_tokens=20, total_tokens=75),
        ),
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize payments-api status"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "DB pool exhaustion" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    malformed_events = [e for e in events if e["event_type"] == "llm_malformed"]
    assert len(malformed_events) == 1
    assert "max_tokens" in malformed_events[0]["error"]["message"]













