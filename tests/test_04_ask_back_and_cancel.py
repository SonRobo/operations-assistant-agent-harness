"""Behavioral tests for ask-back clarification, follow-ups & run cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from ops_harness.domain.enums import ApprovalStatus, JobStatus, RunStatus
from ops_harness.domain.models import ApprovalRecord, ServiceStatusRecord
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from ops_harness.storage.memory import InMemoryStorageBundle
from tests.conftest import HarnessTestClient

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


async def test_ambiguous_objective_pauses_in_waiting_input_and_resumes_to_completion(
    harness: HarnessTestClient,
) -> None:
    def _after_user_reply(messages: Sequence[BaseMessage]) -> ModelResponse:
        # Verify 1:1 tool_use <-> tool_result pairing for ask_user before next LLM call
        ask_ai_msgs = [
            msg
            for msg in messages
            if isinstance(msg, AIMessage)
            and any(tc["name"] == "ask_user" for tc in msg.tool_calls)
        ]
        assert len(ask_ai_msgs) == 1
        ask_tool_msgs = [
            msg for msg in messages if isinstance(msg, ToolMessage) and msg.name == "ask_user"
        ]
        assert len(ask_tool_msgs) == 1
        assert ask_tool_msgs[0].tool_call_id == "call_ask_1"

        obs = json.loads(str(ask_tool_msgs[0].content))
        assert obs["question"] == "Which service is experiencing slowness?"
        assert obs["answer"] == "payments-api is returning elevated latency"
        assert obs["suggested_options"] == ["payments-api", "checkout-service", "api-gateway"]

        return ModelResponse(
            reasoning="Operator identified payments-api; checking live service telemetry now.",
            tool_calls=[
                ToolCallSpec(
                    id="call_status_payments",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
            usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85),
        )

    def _final_diagnosis(messages: Sequence[BaseMessage]) -> ModelResponse:
        status_msgs = [
            msg
            for msg in messages
            if isinstance(msg, ToolMessage) and msg.name == "get_service_status"
        ]
        assert len(status_msgs) == 1
        status_data = json.loads(str(status_msgs[0].content))
        assert status_data["found"] is True
        assert status_data["service_name"] == "payments-api"
        return ModelResponse(
            reasoning="Confirmed payments-api outage after operator clarification.",
            content=(
                f"payments-api is in {status_data['status']} with "
                f"p95 latency {status_data['latency_p95_ms']}ms."
            ),
            usage=TokenUsage(input_tokens=75, output_tokens=30, total_tokens=105),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="The objective does not specify which service is slow; asking the operator.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_1",
                    name="ask_user",
                    args={
                        "question": "Which service is experiencing slowness?",
                        "context": "Multiple services exist; need the target service name.",
                        "suggested_options": ["payments-api", "checkout-service", "api-gateway"],
                    },
                )
            ],
            usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
        ),
        _after_user_reply,
        _final_diagnosis,
    )

    # 1. Submit ambiguous objective
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Things seem slow right now, can you look into it?"},
    )
    assert submit.status_code == 202
    created = submit.json()
    run_id = created["run_id"]
    thread_id = created["thread_id"]

    # 2. Worker runs until ask_user interrupt -> WAITING_INPUT
    first_jobs = await harness.drain_worker()
    assert len(first_jobs) == 1
    assert first_jobs[0].status == "COMPLETED"

    paused_resp = await harness.http.get(f"/api/v1/runs/{run_id}")
    assert paused_resp.status_code == 200
    paused_run = paused_resp.json()
    assert paused_run["status"] == "WAITING_INPUT"
    assert paused_run["completed_at"] is None
    assert paused_run["pending_question"] == {
        "question": "Which service is experiencing slowness?",
        "context": "Multiple services exist; need the target service name.",
        "suggested_options": ["payments-api", "checkout-service", "api-gateway"],
        "tool_call_id": "call_ask_1",
    }

    # Verify input_requested trace event recorded once before pause
    paused_trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in paused_trace] == [
        "run_started",
        "llm_call",
        "input_requested",
    ]
    assert paused_trace[2]["tool_name"] == "ask_user"
    assert paused_trace[2]["input_payload"]["question"] == "Which service is experiencing slowness?"

    # 3. Operator replies via POST /api/v1/runs/{run_id}/input
    reply = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "payments-api is returning elevated latency"},
    )
    assert reply.status_code == 202
    reply_body = reply.json()
    assert reply_body["run_id"] == run_id
    assert reply_body["thread_id"] == thread_id
    assert reply_body["job_type"] == "RESUME_INPUT"
    assert reply_body["job_id"].startswith("job_")
    assert reply_body["status"] == "QUEUED"

    # 4. Worker drains RESUME_INPUT job -> resumes from checkpoint to COMPLETED
    resume_jobs = await harness.drain_worker()
    assert len(resume_jobs) == 1
    assert resume_jobs[0].job_id == reply_body["job_id"]
    assert resume_jobs[0].job_type == "RESUME_INPUT"
    assert resume_jobs[0].status == "COMPLETED"

    final_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert final_run["status"] == "COMPLETED"
    assert final_run["pending_question"] is None
    assert final_run["completed_at"] is not None
    assert "payments-api is in outage" in final_run["final_response"]
    assert final_run["usage"]["llm_calls"] == 3
    assert final_run["usage"]["tool_calls"] == 2  # ask_user + get_service_status
    assert final_run["usage"]["total_tokens"] == 250

    # 5. Verify idempotent trace timeline (no duplicate input_requested on node re-execution!)
    final_events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["seq"] for e in final_events] == list(range(1, len(final_events) + 1))
    assert [e["event_type"] for e in final_events] == [
        "run_started",
        "llm_call",
        "input_requested",
        "input_received",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_completed",
    ]
    assert sum(1 for e in final_events if e["event_type"] == "input_requested") == 1
    received_evt = final_events[3]
    assert received_evt["job_id"] == reply_body["job_id"]
    assert received_evt["tool_name"] == "ask_user"
    assert received_evt["output_payload"]["answer"] == "payments-api is returning elevated latency"


async def test_invalid_ask_user_arguments_emit_validation_error_and_allow_recovery(
    harness: HarnessTestClient,
) -> None:
    def _after_invalid_ask(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [
            msg for msg in messages if isinstance(msg, ToolMessage) and msg.name == "ask_user"
        ]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "call_ask_bad"
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["ok"] is False
        assert obs["error"]["code"] == "TOOL_VALIDATION_ERROR"
        assert obs["error"]["details"]["stage"] == "input"
        return ModelResponse(
            reasoning="Retrying ask_user with valid schema fields.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_good",
                    name="ask_user",
                    args={
                        "question": "Which environment should I inspect?",
                        "suggested_options": ["production", "staging"],
                    },
                )
            ],
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Attempt ask_user with blank question and unexpected extra field.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_bad",
                    name="ask_user",
                    args={
                        "question": "   ",
                        "suggested_options": ["   "],
                        "unexpected_extra": True,
                    },
                )
            ],
        ),
        _after_invalid_ask,
        ModelResponse(
            reasoning="Operator confirmed production environment.",
            content="Proceeding with production environment audit.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check deployment status"},
    )
    run_id = submit.json()["run_id"]

    await harness.drain_worker()
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_INPUT"
    assert paused["pending_question"]["question"] == "Which environment should I inspect?"
    assert paused["pending_question"]["suggested_options"] == ["production", "staging"]

    await harness.http.post(f"/api/v1/runs/{run_id}/input", json={"message": "production"})
    await harness.drain_worker()

    completed = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert completed["status"] == "COMPLETED"
    assert "production" in completed["final_response"]

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_errors = [e for e in events if e["event_type"] == "tool_error"]
    assert len(tool_errors) == 1
    assert tool_errors[0]["tool_name"] == "ask_user"
    assert tool_errors[0]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert tool_errors[0]["error"]["details"]["stage"] == "input"


async def test_mixed_batch_read_tool_and_ask_user_preserves_one_to_one_tool_pairing(
    harness: HarnessTestClient,
) -> None:
    def _after_mixed_batch(messages: Sequence[BaseMessage]) -> ModelResponse:
        # Both tool_calls from the single AIMessage MUST have matching ToolMessages
        ai_msg = next(msg for msg in messages if isinstance(msg, AIMessage) and msg.tool_calls)
        requested_ids = {tc["id"] for tc in ai_msg.tool_calls}
        assert requested_ids == {"call_read_1", "call_ask_mixed"}

        tool_msgs = [msg for msg in messages if isinstance(msg, ToolMessage)]
        returned_ids = {msg.tool_call_id for msg in tool_msgs}
        assert returned_ids == requested_ids

        read_obs = json.loads(
            str(next(msg for msg in tool_msgs if msg.tool_call_id == "call_read_1").content)
        )
        ask_obs = json.loads(
            str(next(msg for msg in tool_msgs if msg.tool_call_id == "call_ask_mixed").content)
        )
        assert read_obs["service_name"] == "api-gateway"
        assert ask_obs["answer"] == "Focus on checkout traffic"

        return ModelResponse(
            reasoning="Combined api-gateway telemetry with operator scope clarification.",
            content="Scoped api-gateway diagnosis to checkout traffic.",
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Inspect api-gateway while asking operator which customer flow is impacted.",
            tool_calls=[
                ToolCallSpec(
                    id="call_read_1",
                    name="get_service_status",
                    args={"service_name": "api-gateway"},
                ),
                ToolCallSpec(
                    id="call_ask_mixed",
                    name="ask_user",
                    args={
                        "question": "Which customer flow is impacted?",
                        "suggested_options": ["checkout traffic", "search traffic"],
                    },
                ),
            ],
        ),
        _after_mixed_batch,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check api-gateway timeouts for impacted user flow"},
    )
    run_id = submit.json()["run_id"]

    await harness.drain_worker()
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_INPUT"
    assert paused["pending_question"]["tool_call_id"] == "call_ask_mixed"

    # Read tool already ran before pausing at ask_user_gate
    mid_events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in mid_events] == [
        "run_started",
        "llm_call",
        "tool_call",
        "input_requested",
    ]
    assert mid_events[2]["tool_name"] == "get_service_status"

    reply = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Focus on checkout traffic"},
    )
    assert reply.status_code == 202
    await harness.drain_worker()

    final_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert final_run["status"] == "COMPLETED"
    assert "checkout traffic" in final_run["final_response"]


async def test_default_mock_adapter_asks_clarifying_question_for_ambiguous_prompt(
    harness: HarnessTestClient,
) -> None:
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Things seem slow right now, can you look into it?"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    await harness.drain_worker()
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_INPUT"
    assert paused["pending_question"] is not None
    assert "service" in paused["pending_question"]["question"].lower()
    assert len(paused["pending_question"]["suggested_options"]) >= 2

    reply = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Please check payments-api"},
    )
    assert reply.status_code == 202

    await harness.drain_worker()
    completed = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert completed["status"] == "COMPLETED"
    assert completed["pending_question"] is None
    assert "payments-api" in completed["final_response"]
    assert "outage" in completed["final_response"].lower()


async def test_post_completion_followup_retains_thread_history_and_resets_per_turn_budget(
    harness: HarnessTestClient,
) -> None:
    def _turn1_summary(messages: Sequence[BaseMessage]) -> ModelResponse:
        status_msg = next(
            msg
            for msg in messages
            if isinstance(msg, ToolMessage) and msg.name == "get_service_status"
        )
        data = json.loads(str(status_msg.content))
        return ModelResponse(
            reasoning="Summarized billing-api health from telemetry.",
            content=f"billing-api is {data['status']} (p95={data['latency_p95_ms']}ms).",
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        )

    def _turn2_followup_step1(messages: Sequence[BaseMessage]) -> ModelResponse:
        # Full prior conversation history must be retained on the same thread_id!
        human_contents = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        assert human_contents == [
            "Check billing-api health.",
            "Compare that with checkout-service.",
        ]
        ai_contents = [str(m.content) for m in messages if isinstance(m, AIMessage) and m.content]
        assert any("billing-api is" in text for text in ai_contents)
        prior_tool_msgs = [msg for msg in messages if isinstance(msg, ToolMessage)]
        assert len(prior_tool_msgs) == 1
        assert prior_tool_msgs[0].tool_call_id == "call_billing_t1"

        return ModelResponse(
            reasoning="Retained billing-api context; now checking checkout-service for comparison.",
            tool_calls=[
                ToolCallSpec(
                    id="call_checkout_t2",
                    name="get_service_status",
                    args={"service_name": "checkout-service"},
                )
            ],
            usage=TokenUsage(input_tokens=90, output_tokens=25, total_tokens=115),
        )

    def _turn2_followup_summary(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [msg for msg in messages if isinstance(msg, ToolMessage)]
        assert len(tool_msgs) == 2
        checkout_data = json.loads(str(tool_msgs[-1].content))
        assert checkout_data["service_name"] == "checkout-service"
        return ModelResponse(
            reasoning="Compared billing-api and checkout-service telemetry across turns.",
            content=(
                "billing-api is healthy while checkout-service is "
                f"{checkout_data['status']} (p95={checkout_data['latency_p95_ms']}ms)."
            ),
            usage=TokenUsage(input_tokens=110, output_tokens=30, total_tokens=140),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Inspect billing-api health first.",
            tool_calls=[
                ToolCallSpec(
                    id="call_billing_t1",
                    name="get_service_status",
                    args={"service_name": "billing-api"},
                )
            ],
            usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
        ),
        _turn1_summary,
        _turn2_followup_step1,
        _turn2_followup_summary,
    )

    # Turn 1 with tight max_steps=2 (uses both steps)
    submit = await harness.http.post(
        "/api/v1/runs",
        json={
            "objective": "Check billing-api health.",
            "config": {"max_steps": 2, "max_duration_seconds": 60.0},
        },
    )
    assert submit.status_code == 202
    created = submit.json()
    run_id = created["run_id"]
    thread_id = created["thread_id"]

    turn1_jobs = await harness.drain_worker()
    assert len(turn1_jobs) == 1
    assert turn1_jobs[0].status == "COMPLETED"

    turn1_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert turn1_run["status"] == "COMPLETED"
    assert turn1_run["step_count"] == 2
    assert turn1_run["usage"]["llm_calls"] == 2
    assert turn1_run["usage"]["tool_calls"] == 1
    assert "billing-api is healthy" in turn1_run["final_response"]

    # Turn 2 follow-up on the SAME completed run & thread_id
    followup = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Compare that with checkout-service."},
    )
    assert followup.status_code == 202
    followup_body = followup.json()
    assert followup_body["run_id"] == run_id
    assert followup_body["thread_id"] == thread_id
    assert followup_body["job_type"] == "CONTINUE_RUN"
    assert followup_body["status"] == "QUEUED"

    turn2_jobs = await harness.drain_worker()
    assert len(turn2_jobs) == 1
    assert turn2_jobs[0].job_id == followup_body["job_id"]
    assert turn2_jobs[0].job_type == "CONTINUE_RUN"
    assert turn2_jobs[0].status == "COMPLETED"

    turn2_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert turn2_run["status"] == "COMPLETED"
    assert turn2_run["thread_id"] == thread_id
    # Per-turn step budget reset cleanly (Turn 2 used steps 1..2), while cumulative usage grew
    assert turn2_run["step_count"] == 2
    assert turn2_run["usage"]["llm_calls"] == 4
    assert turn2_run["usage"]["tool_calls"] == 2
    assert turn2_run["usage"]["total_tokens"] == 380
    assert "billing-api is healthy" in turn2_run["final_response"]
    assert "checkout-service is degraded" in turn2_run["final_response"]

    # Verify Turn 2 trace steps started fresh from 1 while seq remained strictly monotonic
    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    turn2_llm_events = [
        e
        for e in events
        if e["job_id"] == followup_body["job_id"] and e["event_type"] == "llm_call"
    ]
    assert [e["step"] for e in turn2_llm_events] == [1, 2]
    assert any(
        e["job_id"] == followup_body["job_id"] and e["event_type"] == "input_received"
        for e in events
    )


async def test_post_completion_followup_can_trigger_new_ask_user_interrupt_and_resume(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Answered initial check cleanly.",
            content="auth-service is healthy.",
        ),
        ModelResponse(
            reasoning="Follow-up asks for regional action without naming a region; asking user.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_followup",
                    name="ask_user",
                    args={
                        "question": "Which region should I check next?",
                        "suggested_options": ["us-east-1", "eu-west-1"],
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Completed regional check after follow-up clarification.",
            content="Verified auth-service health in eu-west-1.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()
    assert (await harness.http.get(f"/api/v1/runs/{run_id}")).json()["status"] == "COMPLETED"

    # Follow-up triggers a new WAITING_INPUT interrupt
    followup = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Also verify regional replication"},
    )
    assert followup.status_code == 202
    assert followup.json()["job_type"] == "CONTINUE_RUN"
    await harness.drain_worker()

    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_INPUT"
    assert paused["pending_question"]["question"] == "Which region should I check next?"

    # Reply resumes the follow-up turn to COMPLETED
    reply = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "eu-west-1"},
    )
    assert reply.status_code == 202
    assert reply.json()["job_type"] == "RESUME_INPUT"
    await harness.drain_worker()

    final_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert final_run["status"] == "COMPLETED"
    assert final_run["pending_question"] is None
    assert "eu-west-1" in final_run["final_response"]


async def test_submit_input_enforces_404_422_and_409_conflict_guards(
    harness: HarnessTestClient,
) -> None:
    # 404 on unknown run
    missing = await harness.http.post(
        "/api/v1/runs/run_missing/input",
        json={"message": "payments-api"},
    )
    assert missing.status_code == 404

    # 422 on blank message
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check billing-api"},
    )
    run_id = submit.json()["run_id"]
    blank = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "   "},
    )
    assert blank.status_code == 422

    # 409 Conflict when QUEUED
    queued_conflict = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "extra details"},
    )
    assert queued_conflict.status_code == 409
    assert queued_conflict.json()["error"]["code"] == "INVALID_STATE_TRANSITION"

    # Drain run_id's initial job so no queued job remains before testing other states
    await harness.drain_worker()

    # 409 Conflict across all disallowed non-input states
    for disallowed_status in (
        RunStatus.RUNNING,
        RunStatus.WAITING_APPROVAL,
        RunStatus.CANCELLED,
        RunStatus.FAILED,
        RunStatus.TIMED_OUT,
        RunStatus.MAX_STEPS_EXCEEDED,
    ):
        await harness.container.storage.update_run(run_id, status=disallowed_status)
        resp = await harness.http.post(
            f"/api/v1/runs/{run_id}/input",
            json={"message": "cannot send now"},
        )
        assert resp.status_code == 409, f"Expected 409 for {disallowed_status}"
        assert resp.json()["error"]["code"] == "INVALID_STATE_TRANSITION"

    # Double-submitting /input on a WAITING_INPUT run returns 409 on the second request
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Need service clarification.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_dup",
                    name="ask_user",
                    args={"question": "Which service?"},
                )
            ],
        ),
        ModelResponse(reasoning="Done.", content="Checked payments-api."),
    )
    submit2 = await harness.http.post("/api/v1/runs", json={"objective": "Something is slow"})
    run2_id = submit2.json()["run_id"]
    await harness.drain_worker()
    assert (await harness.http.get(f"/api/v1/runs/{run2_id}")).json()["status"] == "WAITING_INPUT"

    first_input = await harness.http.post(
        f"/api/v1/runs/{run2_id}/input",
        json={"message": "payments-api"},
    )
    assert first_input.status_code == 202

    second_input = await harness.http.post(
        f"/api/v1/runs/{run2_id}/input",
        json={"message": "duplicate reply"},
    )
    assert second_input.status_code == 409
    assert second_input.json()["error"]["code"] == "INVALID_STATE_TRANSITION"


async def test_cancel_queued_run_cancels_job_logs_trace_and_prevents_execution(
    harness: HarnessTestClient,
) -> None:
    llm_invocations = 0

    def _should_never_run(_messages: Sequence[BaseMessage]) -> ModelResponse:
        nonlocal llm_invocations
        llm_invocations += 1
        return ModelResponse(reasoning="Unexpected.", content="Should not run.")

    harness.model.queue_turns(_should_never_run)

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api latency"},
    )
    assert submit.status_code == 202
    created = submit.json()
    run_id = created["run_id"]
    job_id = created["job_id"]

    # Cancel with empty body (no JSON payload required)
    cancel_resp = await harness.http.post(f"/api/v1/runs/{run_id}/cancel")
    assert cancel_resp.status_code == 200
    cancelled = cancel_resp.json()
    assert cancelled["run_id"] == run_id
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["previous_status"] == "QUEUED"
    assert cancelled["cancelled_jobs"] == 1
    assert cancelled["cancelled_approvals"] == 0
    assert cancelled["error"]["code"] == "RUN_CANCELLED"
    assert cancelled["completed_at"] is not None

    # Queued job is marked CANCELLED so worker never claims or executes it
    stored_job = await harness.container.storage.get_job(job_id)
    assert stored_job is not None
    assert stored_job.status == JobStatus.CANCELLED

    processed_jobs = await harness.drain_worker()
    assert processed_jobs == []
    assert llm_invocations == 0

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "CANCELLED"
    assert run["step_count"] == 0
    assert run["error"]["code"] == "RUN_CANCELLED"

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in events] == ["run_cancelled"]
    assert events[0]["output_payload"]["cancelled_jobs"] == 1


async def test_cancel_waiting_input_and_waiting_approval_runs_clears_pending_state(
    harness: HarnessTestClient,
) -> None:
    # 1. Cancel a WAITING_INPUT run with explicit reason
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Objective is ambiguous; asking operator.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_cancel",
                    name="ask_user",
                    args={"question": "Which service should I inspect?"},
                )
            ],
        )
    )
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Something is broken"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_INPUT"
    assert paused["pending_question"] is not None

    cancel_resp = await harness.http.post(
        f"/api/v1/runs/{run_id}/cancel",
        json={"reason": "Operator resolved alert manually"},
    )
    assert cancel_resp.status_code == 200
    body = cancel_resp.json()
    assert body["status"] == "CANCELLED"
    assert body["previous_status"] == "WAITING_INPUT"
    assert body["error"]["code"] == "RUN_CANCELLED"
    assert body["error"]["message"] == "Operator resolved alert manually"

    cancelled_run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert cancelled_run["status"] == "CANCELLED"
    assert cancelled_run["pending_question"] is None

    # Subsequent /input must be rejected with 409 Conflict
    late_input = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "payments-api"},
    )
    assert late_input.status_code == 409

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in events] == [
        "run_started",
        "llm_call",
        "input_requested",
        "run_cancelled",
    ]

    # 2. Cancel a WAITING_APPROVAL run -> marks PENDING approvals as CANCELLED
    submit_apr = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api outage"},
    )
    apr_run_id = submit_apr.json()["run_id"]
    apr_thread_id = submit_apr.json()["thread_id"]
    approval = ApprovalRecord(
        run_id=apr_run_id,
        thread_id=apr_thread_id,
        tool_call_id="call_inc_1",
        tool_name="create_incident",
        proposed_args={
            "title": "payments-api outage",
            "description": "High error rate",
            "severity": "SEV1",
        },
        idempotency_key=f"idem_{apr_run_id}_call_inc_1",
        status=ApprovalStatus.PENDING,
    )
    await harness.container.storage.create_approval(approval)
    await harness.container.storage.update_run(
        apr_run_id,
        status=RunStatus.WAITING_APPROVAL,
        pending_approval_id=approval.approval_id,
    )

    cancel_apr_resp = await harness.http.post(
        f"/api/v1/runs/{apr_run_id}/cancel",
        json={"reason": "Duplicate incident already opened"},
    )
    assert cancel_apr_resp.status_code == 200
    apr_body = cancel_apr_resp.json()
    assert apr_body["status"] == "CANCELLED"
    assert apr_body["previous_status"] == "WAITING_APPROVAL"
    assert apr_body["cancelled_approvals"] == 1
    assert apr_body["cancelled_jobs"] == 1

    stored_approval = await harness.container.storage.get_approval(approval.approval_id)
    assert stored_approval is not None
    assert stored_approval.status == ApprovalStatus.CANCELLED
    assert stored_approval.decided_at is not None

    apr_run = (await harness.http.get(f"/api/v1/runs/{apr_run_id}")).json()
    assert apr_run["status"] == "CANCELLED"
    assert apr_run["pending_approval_id"] is None


async def test_cancel_active_running_run_halts_before_tool_and_before_next_llm_step(
    harness_factory: HarnessFactory,
) -> None:
    # --- Part A: Cancel mid-LLM before requested tool runs ---
    llm_entered = asyncio.Event()
    allow_llm_return = asyncio.Event()
    llm_call_count = 0

    class _CoordinatedModelAdapter:
        @property
        def provider_name(self) -> str:
            return "mock"

        async def ainvoke(
            self,
            messages: Sequence[BaseMessage],
            *,
            tools: Sequence[Any] = (),
            callbacks: Sequence[Any] = (),
            timeout_seconds: float | None = None,
        ) -> ModelResponse:
            del messages, tools, callbacks, timeout_seconds
            nonlocal llm_call_count
            llm_call_count += 1
            if llm_call_count == 1:
                llm_entered.set()
                await allow_llm_return.wait()
                return ModelResponse(
                    reasoning="Requesting service status.",
                    tool_calls=[
                        ToolCallSpec(
                            id="call_should_not_run",
                            name="get_service_status",
                            args={"service_name": "payments-api"},
                        )
                    ],
                )
            raise AssertionError("Second LLM step must never run after cancellation")

    client_a = await harness_factory(model=_CoordinatedModelAdapter())  # type: ignore[arg-type]
    submit_a = await client_a.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api"},
    )
    run_a_id = submit_a.json()["run_id"]

    worker_task_a = asyncio.create_task(client_a.container.worker.process_next_job())
    await llm_entered.wait()

    # Cancel while run is actively RUNNING inside step 1's LLM call
    cancel_a = await client_a.http.post(
        f"/api/v1/runs/{run_a_id}/cancel",
        json={"reason": "Stop mid-flight before tool call"},
    )
    assert cancel_a.status_code == 200
    assert cancel_a.json()["previous_status"] == "RUNNING"
    assert cancel_a.json()["status"] == "CANCELLED"

    allow_llm_return.set()
    finished_job_a = await worker_task_a
    assert finished_job_a is not None
    assert finished_job_a.status == JobStatus.CANCELLED
    assert llm_call_count == 1

    run_a = (await client_a.http.get(f"/api/v1/runs/{run_a_id}")).json()
    assert run_a["status"] == "CANCELLED"
    assert run_a["usage"]["tool_calls"] == 0

    events_a = (await client_a.http.get(f"/api/v1/runs/{run_a_id}/trace")).json()["events"]
    event_types_a = [e["event_type"] for e in events_a]
    assert "tool_call" not in event_types_a
    assert "run_completed" not in event_types_a
    assert "run_cancelled" in event_types_a

    # --- Part B: Cancel mid-tool before step 2 LLM runs ---
    tool_entered = asyncio.Event()
    allow_tool_return = asyncio.Event()

    class _CoordinatedStorage(InMemoryStorageBundle):
        async def get_service(self, service_name: str) -> ServiceStatusRecord | None:
            tool_entered.set()
            await allow_tool_return.wait()
            return await super().get_service(service_name)

    step2_llm_calls = 0

    def _turn2_must_not_run(_messages: Sequence[BaseMessage]) -> ModelResponse:
        nonlocal step2_llm_calls
        step2_llm_calls += 1
        return ModelResponse(reasoning="Unexpected.", content="Should never run.")

    client_b = await harness_factory(storage=_CoordinatedStorage())
    client_b.model.queue_turns(
        ModelResponse(
            reasoning="Inspect billing-api status.",
            tool_calls=[
                ToolCallSpec(
                    id="call_tool_before_cancel",
                    name="get_service_status",
                    args={"service_name": "billing-api"},
                )
            ],
        ),
        _turn2_must_not_run,
    )

    submit_b = await client_b.http.post(
        "/api/v1/runs",
        json={"objective": "Check billing-api"},
    )
    run_b_id = submit_b.json()["run_id"]

    worker_task_b = asyncio.create_task(client_b.container.worker.process_next_job())
    await tool_entered.wait()

    cancel_b = await client_b.http.post(
        f"/api/v1/runs/{run_b_id}/cancel",
        json={"reason": "Stop after tool before next LLM turn"},
    )
    assert cancel_b.status_code == 200
    assert cancel_b.json()["previous_status"] == "RUNNING"

    allow_tool_return.set()
    finished_job_b = await worker_task_b
    assert finished_job_b is not None
    assert finished_job_b.status == JobStatus.CANCELLED
    assert step2_llm_calls == 0

    run_b = (await client_b.http.get(f"/api/v1/runs/{run_b_id}")).json()
    assert run_b["status"] == "CANCELLED"

    events_b = (await client_b.http.get(f"/api/v1/runs/{run_b_id}/trace")).json()["events"]
    event_types_b = [e["event_type"] for e in events_b]
    assert event_types_b.count("llm_call") == 1
    assert event_types_b.count("tool_call") == 1
    assert "run_completed" not in event_types_b
    assert "run_cancelled" in event_types_b


async def test_cancel_enforces_404_and_409_conflict_for_terminal_runs(
    harness: HarnessTestClient,
) -> None:
    missing = await harness.http.post("/api/v1/runs/run_unknown/cancel")
    assert missing.status_code == 404

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check billing-api"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    completed_conflict = await harness.http.post(f"/api/v1/runs/{run_id}/cancel")
    assert completed_conflict.status_code == 409
    assert completed_conflict.json()["error"]["code"] == "INVALID_STATE_TRANSITION"

    for terminal_status in (
        RunStatus.FAILED,
        RunStatus.TIMED_OUT,
        RunStatus.MAX_STEPS_EXCEEDED,
        RunStatus.CANCELLED,
    ):
        await harness.container.storage.update_run(run_id, status=terminal_status)
        resp = await harness.http.post(f"/api/v1/runs/{run_id}/cancel")
        assert resp.status_code == 409, f"Expected 409 for {terminal_status}"
        assert resp.json()["error"]["code"] == "INVALID_STATE_TRANSITION"


async def test_concurrent_cancel_is_never_clobbered_by_final_update_and_reports_atomic_status(
    harness_factory: HarnessFactory,
) -> None:
    from ops_harness.domain.enums import TraceEventType
    from ops_harness.domain.models import RunRecord

    # 1. Cancel races right BEFORE orchestrator persists final COMPLETED status
    cancel_hook_fired = False

    class _RaceOnCompleteStorage(InMemoryStorageBundle):
        async def update_run_if_status(
            self,
            run_id: str,
            *,
            expected_statuses: Sequence[RunStatus],
            **fields: Any,
        ) -> RunRecord | None:
            nonlocal cancel_hook_fired
            if fields.get("status") == RunStatus.COMPLETED and not cancel_hook_fired:
                cancel_hook_fired = True
                # Simulate concurrent POST /cancel winning the status write right before COMPLETED
                from ops_harness.domain.errors import ErrorCode, ErrorDetail

                await self.cancel_run(
                    run_id,
                    error=ErrorDetail(
                        code=ErrorCode.RUN_CANCELLED,
                        message="Cancelled concurrently right before completion",
                    ),
                    allowed_statuses={RunStatus.RUNNING, RunStatus.QUEUED},
                )
            return await super().update_run_if_status(
                run_id,
                expected_statuses=expected_statuses,
                **fields,
            )

        async def update_run(self, run_id: str, **fields: Any) -> RunRecord | None:
            nonlocal cancel_hook_fired
            if fields.get("status") == RunStatus.COMPLETED and not cancel_hook_fired:
                cancel_hook_fired = True
                from ops_harness.domain.errors import ErrorCode, ErrorDetail

                await self.cancel_run(
                    run_id,
                    error=ErrorDetail(
                        code=ErrorCode.RUN_CANCELLED,
                        message="Cancelled concurrently right before completion",
                    ),
                    allowed_statuses={RunStatus.RUNNING, RunStatus.QUEUED},
                )
            return await super().update_run(run_id, **fields)

    race_storage = _RaceOnCompleteStorage()
    client = await harness_factory(storage=race_storage)
    client.model.queue_turns(
        ModelResponse(reasoning="Finalizing answer.", content="Everything looks fine.")
    )
    submit = await client.http.post("/api/v1/runs", json={"objective": "Check auth-service"})
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.CANCELLED

    run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == RunStatus.CANCELLED.value
    assert run["error"]["code"] == "RUN_CANCELLED"

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert TraceEventType.RUN_COMPLETED.value not in [e["event_type"] for e in events]

    # 2. cancel_run reports the TRUE atomic previous_status if status changed after initial read
    class _TransitionBeforeCancelStorage(InMemoryStorageBundle):
        async def cancel_run(
            self,
            run_id: str,
            *,
            error: Any,
            allowed_statuses: set[RunStatus],
        ) -> tuple[RunRecord, RunStatus] | None:
            # Simulate worker transitioning QUEUED -> RUNNING between get_run and cancel_run
            await super().update_run_if_status(
                run_id,
                expected_statuses=(RunStatus.QUEUED,),
                status=RunStatus.RUNNING,
            )
            return await super().cancel_run(
                run_id,
                error=error,
                allowed_statuses=allowed_statuses,
            )

    client2 = await harness_factory(storage=_TransitionBeforeCancelStorage())
    sub2 = await client2.http.post("/api/v1/runs", json={"objective": "Check billing-api"})
    run2_id = sub2.json()["run_id"]
    cancel2 = await client2.http.post(f"/api/v1/runs/{run2_id}/cancel")
    assert cancel2.status_code == 200
    assert cancel2.json()["previous_status"] == RunStatus.RUNNING.value
    assert cancel2.json()["error"]["details"]["previous_status"] == RunStatus.RUNNING.value


async def test_ask_user_gate_crash_replay_after_clearing_pending_question_is_idempotent(
    harness_factory: HarnessFactory,
) -> None:
    from datetime import timedelta

    from ops_harness.domain.enums import TraceEventType
    from ops_harness.domain.models import TraceEvent, utc_now
    from ops_harness.worker.runner import Worker

    crashed_once = False
    crash_ready = asyncio.Event()

    class _CrashAfterInputReceivedStorage(InMemoryStorageBundle):
        async def append_trace(self, event: TraceEvent) -> TraceEvent:
            nonlocal crashed_once
            persisted = await super().append_trace(event)
            if event.event_type == TraceEventType.INPUT_RECEIVED and not crashed_once:
                crashed_once = True
                # Simulate hard crash right after pending_question=None & INPUT_RECEIVED persisted,
                # BEFORE LangGraph commits the post-resume checkpoint!
                crash_ready.set()
                await asyncio.Event().wait()
            return persisted

    storage = _CrashAfterInputReceivedStorage()
    client = await harness_factory(storage=storage)
    client.model.queue_turns(
        ModelResponse(
            reasoning="Objective ambiguous; asking operator.",
            tool_calls=[
                ToolCallSpec(
                    id="call_ask_crash_idem",
                    name="ask_user",
                    args={"question": "Which service should I inspect?"},
                )
            ],
        ),
        ModelResponse(
            reasoning="Resumed cleanly after crash replay.",
            content="Inspected payments-api after crash-safe clarification resume.",
        ),
    )

    submit = await client.http.post("/api/v1/runs", json={"objective": "Something is slow"})
    run_id = submit.json()["run_id"]
    await client.drain_worker()
    assert (await client.http.get(f"/api/v1/runs/{run_id}")).json()["status"] == "WAITING_INPUT"

    reply = await client.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "payments-api"},
    )
    assert reply.status_code == 202

    t0 = utc_now()
    worker_1 = Worker(
        storage=storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-ask-crash",
        lease_seconds=30,
    )
    w1_task = asyncio.create_task(worker_1.process_next_job(now=t0))
    await crash_ready.wait()
    w1_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await w1_task

    assert crashed_once is True

    # Worker 2 reclaims the expired RESUME_INPUT job after pending_question was already cleared
    worker_2 = Worker(
        storage=storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-ask-recover",
        lease_seconds=60,
    )
    reclaimed = await worker_2.process_next_job(now=t0 + timedelta(seconds=45))
    assert reclaimed is not None
    assert reclaimed.status == JobStatus.COMPLETED

    final_run = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert final_run["status"] == "COMPLETED"
    assert final_run["pending_question"] is None
    assert "crash-safe clarification resume" in final_run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    event_types = [e["event_type"] for e in events]
    assert event_types.count("input_requested") == 1
    assert event_types.count("input_received") == 1
    assert event_types.count("run_completed") == 1




