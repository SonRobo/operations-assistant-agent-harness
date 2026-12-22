"""Behavioral tests for create_incident tool & Human-in-the-Loop Approval Gate."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from tests.conftest import HarnessTestClient

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


async def test_create_incident_pauses_for_approval_and_creates_incident_when_approved(
    harness: HarnessTestClient,
) -> None:
    def _finish_after_incident_created(messages: Sequence[BaseMessage]) -> ModelResponse:
        ai_msgs = [m for m in messages if isinstance(m, AIMessage) and m.tool_calls]
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(ai_msgs) == 1
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "call_inc_approve_1"
        payload = json.loads(str(tool_msgs[0].content))
        assert payload["incident_id"].startswith("inc_")
        assert payload["severity"] == "SEV1"
        assert payload["title"] == "payments-api production outage"
        return ModelResponse(
            reasoning="Incident was approved and persisted; reporting incident ID to operator.",
            content=(
                f"Created {payload['severity']} incident {payload['incident_id']} "
                f"for payments-api outage."
            ),
            usage=TokenUsage(input_tokens=95, output_tokens=30, total_tokens=125),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="payments-api has 34.5% error rate; escalating as SEV1 incident.",
            content="",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_approve_1",
                    name="create_incident",
                    args={
                        "title": "payments-api production outage",
                        "description": (
                            "p95 latency 4850ms and 34.5% 5xx errors after deploy v4.18.2."
                        ),
                        "severity": "SEV1",
                    },
                )
            ],
            usage=TokenUsage(input_tokens=70, output_tokens=35, total_tokens=105),
        ),
        _finish_after_incident_created,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate the confirmed payments-api outage to an incident"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    thread_id = submit.json()["thread_id"]

    # First worker drain pauses in WAITING_APPROVAL via LangGraph interrupt()
    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run_paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run_paused["status"] == "WAITING_APPROVAL"
    assert run_paused["completed_at"] is None
    assert run_paused["pending_approval_id"] is not None
    approval_id = run_paused["pending_approval_id"]
    assert run_paused["pending_approval"] is not None
    assert run_paused["pending_approval"]["approval_id"] == approval_id
    assert run_paused["pending_approval"]["status"] == "PENDING"
    assert run_paused["pending_approval"]["tool_name"] == "create_incident"
    assert run_paused["pending_approval"]["proposed_args"] == {
        "title": "payments-api production outage",
        "description": "p95 latency 4850ms and 34.5% 5xx errors after deploy v4.18.2.",
        "severity": "SEV1",
    }
    assert run_paused["pending_approval"]["idempotency_key"].startswith("idem_inc_")

    # Pending approval is visible on GET /api/v1/approvals, GET /api/v1/runs, and 0 incidents yet
    listed_waiting = await harness.http.get("/api/v1/runs", params={"status": "WAITING_APPROVAL"})
    assert listed_waiting.status_code == 200
    assert listed_waiting.json()["count"] == 1
    assert listed_waiting.json()["items"][0]["pending_approval"]["approval_id"] == approval_id

    approvals_resp = await harness.http.get(
        "/api/v1/approvals",
        params={"run_id": run_id, "status": "PENDING"},
    )
    assert approvals_resp.status_code == 200
    assert approvals_resp.json()["count"] == 1
    assert approvals_resp.json()["items"][0]["approval_id"] == approval_id
    assert approvals_resp.json()["items"][0]["thread_id"] == thread_id

    incidents_before = await harness.http.get("/api/v1/incidents", params={"run_id": run_id})
    assert incidents_before.status_code == 200
    assert incidents_before.json()["count"] == 0

    # Approve via HTTP -> 202 Accepted
    approve_resp = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={
            "decision": "approve",
            "reviewer": "oncall-ic@example.com",
            "note": "Confirmed customer impact on checkout.",
        },
    )
    assert approve_resp.status_code == 202
    approve_body = approve_resp.json()
    assert approve_body["run_id"] == run_id
    assert approve_body["approval_id"] == approval_id
    assert approve_body["job_id"].startswith("job_")
    assert approve_body["decision"] == "approve"
    assert approve_body["status"] == "QUEUED"

    # Second worker drain resumes checkpointed graph and creates the incident
    resume_jobs = await harness.drain_worker()
    assert len(resume_jobs) == 1
    assert resume_jobs[0].job_type == "RESUME_APPROVAL"
    assert resume_jobs[0].status == "COMPLETED"

    run_done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run_done["status"] == "COMPLETED"
    assert run_done["pending_approval_id"] is None
    assert run_done["pending_approval"] is None
    assert run_done["completed_at"] is not None
    assert run_done["step_count"] == 2
    assert run_done["usage"]["llm_calls"] == 2
    assert run_done["usage"]["tool_calls"] == 1
    assert run_done["usage"]["total_tokens"] == 230

    # Incident persisted once and exposed via GET /api/v1/incidents
    incidents_after = await harness.http.get("/api/v1/incidents", params={"run_id": run_id})
    assert incidents_after.status_code == 200
    inc_body = incidents_after.json()
    assert inc_body["count"] == 1
    incident = inc_body["items"][0]
    assert incident["incident_id"].startswith("inc_")
    assert incident["run_id"] == run_id
    assert incident["approval_id"] == approval_id
    assert incident["idempotency_key"] == run_paused["pending_approval"]["idempotency_key"]
    assert incident["title"] == "payments-api production outage"
    assert incident["severity"] == "SEV1"
    assert incident["status"] == "OPEN"
    assert incident["incident_id"] in run_done["final_response"]

    # Approval transitioned to APPROVED with reviewer metadata
    approved_list = await harness.http.get(
        "/api/v1/approvals",
        params={"run_id": run_id, "status": "APPROVED"},
    )
    assert approved_list.status_code == 200
    assert approved_list.json()["count"] == 1
    decided = approved_list.json()["items"][0]
    assert decided["approval_id"] == approval_id
    assert decided["reviewer"] == "oncall-ic@example.com"
    assert decided["decision_note"] == "Confirmed customer impact on checkout."
    assert decided["final_args"] == decided["proposed_args"]
    assert decided["decided_at"] is not None

    # Trace confirms single approval_requested (idempotent across interrupt re-execution),
    # approval_decided, tool_call, and run_completed in monotonic order
    trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["seq"] for e in trace] == list(range(1, len(trace) + 1))
    event_types = [e["event_type"] for e in trace]
    assert event_types == [
        "run_started",
        "llm_call",
        "approval_requested",
        "approval_decided",
        "tool_call",
        "llm_call",
        "run_completed",
    ]
    assert trace[4]["tool_name"] == "create_incident"
    assert trace[4]["output_payload"]["incident_id"] == incident["incident_id"]


async def test_reject_approval_skips_incident_creation_and_feeds_reason_to_llm(
    harness: HarnessTestClient,
) -> None:
    def _adapt_after_rejection(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "call_inc_reject_1"
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["ok"] is False
        assert obs["approved"] is False
        assert obs["status"] == "REJECTED"
        assert "already tracked in INC-9042" in obs["reason"]
        return ModelResponse(
            reasoning="Reviewer rejected duplicate ticket; summarizing without creating incident.",
            content=(
                "No new incident was created because the outage is already tracked in INC-9042. "
                "Continuing to monitor search-indexer."
            ),
            usage=TokenUsage(input_tokens=85, output_tokens=28, total_tokens=113),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="search-indexer error rate elevated; proposing SEV2 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_reject_1",
                    name="create_incident",
                    args={
                        "title": "search-indexer elevated 5xx rate",
                        "description": "Indexer queue backlog growing after schema push.",
                        "severity": "SEV2",
                    },
                )
            ],
        ),
        _adapt_after_rejection,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check search-indexer and escalate if needed"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_APPROVAL"
    approval_id = paused["pending_approval_id"]

    reject_resp = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={
            "decision": "reject",
            "reviewer": "ic-lead@example.com",
            "note": "Duplicate: already tracked in INC-9042.",
        },
    )
    assert reject_resp.status_code == 202
    assert reject_resp.json()["decision"] == "reject"
    assert reject_resp.json()["final_args"] is None

    resume_jobs = await harness.drain_worker()
    assert len(resume_jobs) == 1
    assert resume_jobs[0].status == "COMPLETED"

    done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"
    assert done["pending_approval_id"] is None
    assert "INC-9042" in done["final_response"]
    assert done["usage"]["tool_calls"] == 0

    # Zero incidents created; approval is REJECTED with reviewer note
    incidents = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 0

    rejected_approvals = (
        await harness.http.get(
            "/api/v1/approvals",
            params={"run_id": run_id, "status": "REJECTED"},
        )
    ).json()
    assert rejected_approvals["count"] == 1
    rec = rejected_approvals["items"][0]
    assert rec["approval_id"] == approval_id
    assert rec["status"] == "REJECTED"
    assert rec["reviewer"] == "ic-lead@example.com"
    assert rec["decision_note"] == "Duplicate: already tracked in INC-9042."
    assert rec["final_args"] is None

    trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in trace] == [
        "run_started",
        "llm_call",
        "approval_requested",
        "approval_decided",
        "llm_call",
        "run_completed",
    ]
    assert trace[3]["output_payload"] == {"status": "REJECTED"}


async def test_reject_can_lead_to_revised_incident_proposal_and_subsequent_approval(
    harness: HarnessTestClient,
) -> None:
    def _repropose_lower_severity(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["status"] == "REJECTED"
        assert "SEV3" in obs["reason"]
        return ModelResponse(
            reasoning="Re-proposing incident downgraded to SEV3 per reviewer feedback.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_revised_2",
                    name="create_incident",
                    args={
                        "title": "reporting-export-service delayed exports",
                        "description": "Batch exports delayed by 20m; non-customer-blocking.",
                        "severity": "SEV3",
                    },
                )
            ],
        )

    def _finish(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        created = json.loads(str(tool_msgs[1].content))
        assert created["severity"] == "SEV3"
        return ModelResponse(
            reasoning="Revised SEV3 incident approved and created.",
            content=f"Created revised SEV3 incident {created['incident_id']}.",
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV1 incident for export latency.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_initial_1",
                    name="create_incident",
                    args={
                        "title": "reporting-export-service outage",
                        "description": "Exports are slow.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        _repropose_lower_severity,
        _finish,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate reporting-export-service delays"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    first_paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    first_approval_id = first_paused["pending_approval_id"]

    # Reject first proposal using `reason` alias
    rej = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "reject", "reason": "Downgrade to SEV3 and re-propose."},
    )
    assert rej.status_code == 202
    await harness.drain_worker()

    # Run pauses again on the revised proposal with a distinct approval_id
    second_paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert second_paused["status"] == "WAITING_APPROVAL"
    second_approval_id = second_paused["pending_approval_id"]
    assert second_approval_id != first_approval_id
    assert second_paused["pending_approval"]["proposed_args"]["severity"] == "SEV3"

    app_resp = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "ic-2@example.com"},
    )
    assert app_resp.status_code == 202
    await harness.drain_worker()

    done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"

    incidents = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 1
    assert incidents["items"][0]["approval_id"] == second_approval_id
    assert incidents["items"][0]["severity"] == "SEV3"


async def test_edit_approval_validates_payload_returns_422_on_invalid_and_persists_edited_incident(
    harness: HarnessTestClient,
) -> None:
    def _finish_after_edit(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        created = json.loads(str(tool_msgs[0].content))
        assert created["title"] == "checkout-service degraded latency in us-east"
        assert created["severity"] == "SEV2"
        assert "timeout spike" in created["description"]
        return ModelResponse(
            reasoning="Created edited SEV2 incident.",
            content=(
                f"Created {created['severity']} incident {created['incident_id']}: "
                f"{created['title']}."
            ),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="checkout-service latency spiked; proposing SEV1 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_edit_1",
                    name="create_incident",
                    args={
                        "title": "checkout-service total outage",
                        "description": "Upstream timeout spike causing elevated p95 latency.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        _finish_after_edit,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate checkout-service latency issue"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_APPROVAL"
    approval_id = paused["pending_approval_id"]

    # Invalid edit payloads MUST return 422 and leave run intact in WAITING_APPROVAL
    invalid_payloads = [
        {"decision": "edit"},
        {"decision": "edit", "edited_args": {}},
        {"decision": "edit", "edited_args": {"severity": "SEV99"}},
        {"decision": "edit", "edited_args": {"severity": "critical"}},
        {"decision": "edit", "edited_args": {"title": "   "}},
        {"decision": "edit", "edited_args": {"description": ""}},
        {"decision": "edit", "edited_args": {"severity": "SEV2", "unexpected_field": True}},
        {"decision": "approve", "edited_args": {"severity": "SEV2"}},
        {"decision": "reject", "edited_args": {"severity": "SEV2"}},
    ]
    for bad_body in invalid_payloads:
        bad_resp = await harness.http.post(
            f"/api/v1/runs/{run_id}/approval",
            json=bad_body,
        )
        assert bad_resp.status_code == 422, (
            f"Expected 422 for {bad_body}, got {bad_resp.status_code}"
        )

    # Run must STILL be WAITING_APPROVAL after all invalid 422 submissions
    still_paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert still_paused["status"] == "WAITING_APPROVAL"
    assert still_paused["pending_approval_id"] == approval_id

    # Valid partial edit refines title + severity while keeping original description
    edit_resp = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={
            "decision": "edit",
            "reviewer": "sre-commander@example.com",
            "note": "Downgraded to SEV2 because fallback checkout path is active.",
            "edited_args": {
                "title": "  checkout-service degraded latency in us-east  ",
                "severity": "SEV2",
            },
        },
    )
    assert edit_resp.status_code == 202
    assert edit_resp.json()["decision"] == "edit"
    assert edit_resp.json()["final_args"] == {
        "title": "checkout-service degraded latency in us-east",
        "description": "Upstream timeout spike causing elevated p95 latency.",
        "severity": "SEV2",
    }

    await harness.drain_worker()

    done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"
    assert "SEV2" in done["final_response"]

    # Approval retains original proposed_args, edited_args, and validated final_args
    approvals = (await harness.http.get("/api/v1/approvals", params={"run_id": run_id})).json()
    assert approvals["count"] == 1
    approval_rec = approvals["items"][0]
    assert approval_rec["status"] == "APPROVED"
    assert approval_rec["proposed_args"] == {
        "title": "checkout-service total outage",
        "description": "Upstream timeout spike causing elevated p95 latency.",
        "severity": "SEV1",
    }
    assert approval_rec["edited_args"] == {
        "title": "checkout-service degraded latency in us-east",
        "severity": "SEV2",
    }
    assert approval_rec["final_args"] == {
        "title": "checkout-service degraded latency in us-east",
        "description": "Upstream timeout spike causing elevated p95 latency.",
        "severity": "SEV2",
    }

    # Created incident uses the edited values
    incidents = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 1
    inc = incidents["items"][0]
    assert inc["title"] == "checkout-service degraded latency in us-east"
    assert inc["description"] == "Upstream timeout spike causing elevated p95 latency."
    assert inc["severity"] == "SEV2"


async def test_mixed_batch_executes_read_tools_before_approval_interrupt_and_preserves_pairing(
    harness: HarnessTestClient,
) -> None:
    def _verify_pairing_and_finish(messages: Sequence[BaseMessage]) -> ModelResponse:
        ai_with_tools = [m for m in messages if isinstance(m, AIMessage) and m.tool_calls]
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(ai_with_tools) == 1
        ai_ids = {tc["id"] for tc in ai_with_tools[0].tool_calls}
        tool_ids = [tm.tool_call_id for tm in tool_msgs]
        # Exact 1:1 Anthropic tool_use <-> tool_result pairing invariant
        assert len(tool_ids) == 3
        assert len(set(tool_ids)) == 3
        assert set(tool_ids) == ai_ids

        by_id = {tm.tool_call_id: json.loads(str(tm.content)) for tm in tool_msgs}
        assert by_id["call_mixed_status"]["found"] is True
        assert by_id["call_mixed_status"]["status"] == "outage"
        assert by_id["call_mixed_kb"]["total_hits"] >= 1
        assert by_id["call_mixed_inc"]["incident_id"].startswith("inc_")
        return ModelResponse(
            reasoning="All three mixed-batch tool calls resolved with exact 1:1 pairing.",
            content=(
                f"Verified payments-api outage, consulted runbook, and created "
                f"{by_id['call_mixed_inc']['incident_id']}."
            ),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning=(
                "Inspecting payments-api, searching runbook, and requesting incident in one batch."
            ),
            tool_calls=[
                ToolCallSpec(
                    id="call_mixed_status",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                ),
                ToolCallSpec(
                    id="call_mixed_inc",
                    name="create_incident",
                    args={
                        "title": "payments-api outage from mixed batch",
                        "description": "High error rate detected alongside diagnostic lookup.",
                        "severity": "SEV1",
                    },
                ),
                ToolCallSpec(
                    id="call_mixed_kb",
                    name="search_knowledge_base",
                    args={"query": "payments-api latency runbook", "limit": 2},
                ),
            ],
        ),
        _verify_pairing_and_finish,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Diagnose payments-api and open a SEV1 incident"},
    )
    run_id = submit.json()["run_id"]

    await harness.drain_worker()

    # While paused in WAITING_APPROVAL, BOTH read-only tools already ran and ZERO incidents exist
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_APPROVAL"
    assert paused["usage"]["tool_calls"] == 2
    assert (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()[
        "count"
    ] == 0

    paused_trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in paused_trace] == [
        "run_started",
        "llm_call",
        "tool_call",
        "tool_call",
        "approval_requested",
    ]
    assert [paused_trace[2]["tool_name"], paused_trace[3]["tool_name"]] == [
        "get_service_status",
        "search_knowledge_base",
    ]

    # Approving resumes without re-running read-only tools and completes with 1 incident
    approve = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "ic@example.com"},
    )
    assert approve.status_code == 202
    await harness.drain_worker()

    done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"
    assert done["usage"]["tool_calls"] == 3

    incidents = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 1
    assert incidents["items"][0]["incident_id"] in done["final_response"]

    full_trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e["event_type"] for e in full_trace] == [
        "run_started",
        "llm_call",
        "tool_call",
        "tool_call",
        "approval_requested",
        "approval_decided",
        "tool_call",
        "llm_call",
        "run_completed",
    ]


async def test_multiple_create_incident_calls_in_one_turn_are_each_gated_individually(
    harness: HarnessTestClient,
) -> None:
    def _finish_both(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        first_obs = json.loads(str(tool_msgs[0].content))
        second_obs = json.loads(str(tool_msgs[1].content))
        assert first_obs["incident_id"].startswith("inc_")
        assert second_obs["status"] == "REJECTED"
        return ModelResponse(
            reasoning="First incident approved and created; second incident rejected.",
            content=f"Created {first_obs['incident_id']}; skipped second ticket per reviewer.",
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Proposing two incidents for correlated failures.",
            tool_calls=[
                ToolCallSpec(
                    id="call_multi_1",
                    name="create_incident",
                    args={
                        "title": "Primary payments-api outage",
                        "description": "Primary API returning 500s.",
                        "severity": "SEV1",
                    },
                ),
                ToolCallSpec(
                    id="call_multi_2",
                    name="create_incident",
                    args={
                        "title": "Secondary webhook-relay lag",
                        "description": "Downstream webhooks delayed.",
                        "severity": "SEV3",
                    },
                ),
            ],
        ),
        _finish_both,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api and webhook-relay issues"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    paused_1 = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused_1["status"] == "WAITING_APPROVAL"
    assert paused_1["pending_approval"]["proposed_args"]["title"] == "Primary payments-api outage"

    assert (
        await harness.http.post(f"/api/v1/runs/{run_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await harness.drain_worker()

    # Second create_incident now pauses for its own decision
    paused_2 = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused_2["status"] == "WAITING_APPROVAL"
    assert paused_2["pending_approval"]["proposed_args"]["title"] == "Secondary webhook-relay lag"
    assert paused_2["pending_approval_id"] != paused_1["pending_approval_id"]

    assert (
        await harness.http.post(
            f"/api/v1/runs/{run_id}/approval",
            json={"decision": "reject", "note": "Track secondary symptom under primary ticket."},
        )
    ).status_code == 202
    await harness.drain_worker()

    done = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"
    incidents = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 1
    assert incidents["items"][0]["title"] == "Primary payments-api outage"


async def test_invalid_llm_create_incident_args_fail_validation_before_approval_and_recover(
    harness: HarnessTestClient,
) -> None:
    def _retry_with_valid_args(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        err_obs = json.loads(str(tool_msgs[0].content))
        assert err_obs["ok"] is False
        assert err_obs["error"]["code"] == "TOOL_VALIDATION_ERROR"
        assert err_obs["error"]["details"]["stage"] == "input"
        return ModelResponse(
            reasoning="Retrying create_incident with valid SEV2 enum and non-blank title.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_valid_retry",
                    name="create_incident",
                    args={
                        "title": "inventory-service elevated latency",
                        "description": "p95 latency rose above 1500ms.",
                        "severity": "SEV2",
                    },
                )
            ],
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Attempting create_incident with invalid severity and blank title.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_invalid_1",
                    name="create_incident",
                    args={
                        "title": "   ",
                        "description": "Missing valid severity.",
                        "severity": "SEV99",
                        "extra_unknown": 123,
                    },
                )
            ],
        ),
        _retry_with_valid_args,
        ModelResponse(
            reasoning="Incident approved after valid schema retry.",
            content="Incident created successfully after schema correction.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Open incident for inventory-service latency"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    # Invalid first call did NOT pause; valid second call paused in WAITING_APPROVAL
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_APPROVAL"
    assert paused["pending_approval"]["proposed_args"]["severity"] == "SEV2"

    approvals = (await harness.http.get("/api/v1/approvals", params={"run_id": run_id})).json()
    assert approvals["count"] == 1

    trace_before = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_errors = [e for e in trace_before if e["event_type"] == "tool_error"]
    assert len(tool_errors) == 1
    assert tool_errors[0]["tool_name"] == "create_incident"
    assert tool_errors[0]["error"]["code"] == "TOOL_VALIDATION_ERROR"

    assert (
        await harness.http.post(f"/api/v1/runs/{run_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await harness.drain_worker()
    assert (await harness.http.get(f"/api/v1/runs/{run_id}")).json()["status"] == "COMPLETED"


async def test_approval_endpoint_enforces_409_conflict_and_404_and_list_filters(
    harness: HarnessTestClient,
) -> None:
    import asyncio

    # Unknown run -> 404
    missing = await harness.http.post(
        "/api/v1/runs/run_does_not_exist/approval",
        json={"decision": "approve"},
    )
    assert missing.status_code == 404

    # QUEUED run -> 409 Conflict
    queued_submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service"},
    )
    queued_run_id = queued_submit.json()["run_id"]
    conflict_queued = await harness.http.post(
        f"/api/v1/runs/{queued_run_id}/approval",
        json={"decision": "approve"},
    )
    assert conflict_queued.status_code == 409
    assert conflict_queued.json()["error"]["code"] == "INVALID_STATE_TRANSITION"

    # Drain queued run to COMPLETED -> still 409 Conflict
    await harness.drain_worker()
    conflict_completed = await harness.http.post(
        f"/api/v1/runs/{queued_run_id}/approval",
        json={"decision": "approve"},
    )
    assert conflict_completed.status_code == 409

    # Create two incident runs with different severities to test concurrent 409 + filters
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV1 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_flt_1",
                    name="create_incident",
                    args={
                        "title": "SEV1 payments outage",
                        "description": "Payments down.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Proposing SEV4 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_flt_2",
                    name="create_incident",
                    args={
                        "title": "SEV4 minor doc mismatch",
                        "description": "Stale alert link.",
                        "severity": "SEV4",
                    },
                )
            ],
        ),
        ModelResponse(reasoning="Done 1.", content="Created SEV1."),
        ModelResponse(reasoning="Done 2.", content="Created SEV4."),
    )

    r1 = (await harness.http.post("/api/v1/runs", json={"objective": "Run 1"})).json()["run_id"]
    r2 = (await harness.http.post("/api/v1/runs", json={"objective": "Run 2"})).json()["run_id"]
    await harness.drain_worker()

    # Concurrent double-submit on r1 BEFORE worker drains: strictly one 202 and one 409
    resp_a, resp_b = await asyncio.gather(
        harness.http.post(f"/api/v1/runs/{r1}/approval", json={"decision": "approve"}),
        harness.http.post(f"/api/v1/runs/{r1}/approval", json={"decision": "approve"}),
    )
    assert sorted([resp_a.status_code, resp_b.status_code]) == [202, 409]

    # Third submission while QUEUED -> 409
    resp_c = await harness.http.post(f"/api/v1/runs/{r1}/approval", json={"decision": "reject"})
    assert resp_c.status_code == 409

    # Approve r2 as well
    assert (
        await harness.http.post(f"/api/v1/runs/{r2}/approval", json={"decision": "approve"})
    ).status_code == 202
    await harness.drain_worker()

    # Test GET /api/v1/approvals filters
    all_approvals = await harness.http.get("/api/v1/approvals")
    assert all_approvals.status_code == 200
    assert all_approvals.json()["count"] == 2

    r1_approvals = await harness.http.get("/api/v1/approvals", params={"run_id": r1})
    assert r1_approvals.json()["count"] == 1
    assert r1_approvals.json()["items"][0]["run_id"] == r1

    pending_approvals = await harness.http.get("/api/v1/approvals", params={"status": "PENDING"})
    assert pending_approvals.json()["count"] == 0

    bad_status = await harness.http.get("/api/v1/approvals", params={"status": "INVALID"})
    assert bad_status.status_code == 422

    # Test GET /api/v1/incidents filters
    all_incidents = await harness.http.get("/api/v1/incidents")
    assert all_incidents.status_code == 200
    assert all_incidents.json()["count"] == 2

    sev1_only = await harness.http.get("/api/v1/incidents", params={"severity": "SEV1"})
    assert sev1_only.status_code == 200
    assert sev1_only.json()["count"] == 1
    assert sev1_only.json()["items"][0]["run_id"] == r1

    sev4_only = await harness.http.get("/api/v1/incidents", params={"severity": "SEV4"})
    assert sev4_only.json()["count"] == 1
    assert sev4_only.json()["items"][0]["run_id"] == r2

    bad_sev = await harness.http.get("/api/v1/incidents", params={"severity": "SEV9"})
    assert bad_sev.status_code == 422

    # Already-decided approval (even if run were somehow WAITING_APPROVAL) returns 409 Conflict
    from ops_harness.domain.enums import RunStatus

    r1_apr_id = r1_approvals.json()["items"][0]["approval_id"]
    await harness.container.storage.update_run(
        r1,
        status=RunStatus.WAITING_APPROVAL,
        pending_approval_id=r1_apr_id,
    )
    already_decided = await harness.http.post(
        f"/api/v1/runs/{r1}/approval",
        json={"decision": "approve"},
    )
    assert already_decided.status_code == 409
    assert already_decided.json()["error"]["code"] == "INVALID_STATE_TRANSITION"


async def test_direct_unapproved_bypass_and_payload_tamper_are_blocked_at_tool_seam(
    harness: HarnessTestClient,
) -> None:
    from ops_harness.tools.registry import ToolCategory, ToolExecutionContext

    spec = harness.container.tool_registry.get("create_incident")
    assert spec is not None
    assert spec.category == ToolCategory.SIDE_EFFECTING
    assert spec.retryable is False
    assert spec.requires_approval is True

    # Pause a run with a PENDING approval
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV2 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_bypass_1",
                    name="create_incident",
                    args={
                        "title": "auth-service token latency",
                        "description": "Token validation latency elevated.",
                        "severity": "SEV2",
                    },
                )
            ],
        ),
        ModelResponse(reasoning="Done.", content="Completed after approval."),
    )
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate auth-service latency"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    approval_id = paused["pending_approval_id"]
    valid_args = {
        "title": "auth-service token latency",
        "description": "Token validation latency elevated.",
        "severity": "SEV2",
    }

    # 1. No approval_id at all -> blocked with APPROVAL_REQUIRED
    no_approval = await harness.container.tool_executor.execute(
        "create_incident",
        valid_args,
        ToolExecutionContext(run_id=run_id, approval_id=None),
    )
    assert no_approval.ok is False
    assert no_approval.error is not None
    assert no_approval.error.code == "APPROVAL_REQUIRED"
    assert no_approval.attempts == 1

    # 2. Unknown approval_id -> blocked with APPROVAL_REQUIRED
    fake_approval = await harness.container.tool_executor.execute(
        "create_incident",
        valid_args,
        ToolExecutionContext(run_id=run_id, approval_id="apr_nonexistent"),
    )
    assert fake_approval.ok is False
    assert fake_approval.error is not None
    assert fake_approval.error.code == "APPROVAL_REQUIRED"

    # 3. PENDING approval (not yet APPROVED) -> blocked with APPROVAL_REQUIRED
    pending_attempt = await harness.container.tool_executor.execute(
        "create_incident",
        valid_args,
        ToolExecutionContext(run_id=run_id, approval_id=approval_id),
    )
    assert pending_attempt.ok is False
    assert pending_attempt.error is not None
    assert pending_attempt.error.code == "APPROVAL_REQUIRED"

    # Still zero incidents created
    assert (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()[
        "count"
    ] == 0

    # Approve via HTTP + worker drain so approval becomes APPROVED and incident is created
    assert (
        await harness.http.post(f"/api/v1/runs/{run_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await harness.drain_worker()

    created_list = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert created_list["count"] == 1
    first_incident_id = created_list["items"][0]["incident_id"]

    # 4. Cross-run approval reuse -> blocked with APPROVAL_REQUIRED
    wrong_run = await harness.container.tool_executor.execute(
        "create_incident",
        valid_args,
        ToolExecutionContext(run_id="run_other_hijack", approval_id=approval_id),
    )
    assert wrong_run.ok is False
    assert wrong_run.error is not None
    assert wrong_run.error.code == "APPROVAL_REQUIRED"

    # 5. Tampered payload (upgraded severity to SEV1) against APPROVED record -> blocked
    tampered = await harness.container.tool_executor.execute(
        "create_incident",
        {**valid_args, "severity": "SEV1"},
        ToolExecutionContext(run_id=run_id, approval_id=approval_id),
    )
    assert tampered.ok is False
    assert tampered.error is not None
    assert tampered.error.code == "APPROVAL_REQUIRED"

    # 6. Idempotent replay with exact APPROVED approval & payload -> returns SAME incident_id
    replayed = await harness.container.tool_executor.execute(
        "create_incident",
        valid_args,
        ToolExecutionContext(run_id=run_id, approval_id=approval_id),
    )
    assert replayed.ok is True
    assert replayed.output is not None
    assert replayed.output["incident_id"] == first_incident_id
    assert replayed.output["deduplicated"] is True

    # Strictly ONE incident exists in storage / GET /api/v1/incidents
    after_replay = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert after_replay["count"] == 1
    assert after_replay["items"][0]["incident_id"] == first_incident_id


async def test_rejected_approval_cannot_be_used_to_create_incident_at_tool_seam(
    harness: HarnessTestClient,
) -> None:
    from ops_harness.tools.registry import ToolExecutionContext

    args = {
        "title": "billing-api minor warning",
        "description": "Transient warning observed.",
        "severity": "SEV4",
    }
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV4 incident.",
            tool_calls=[ToolCallSpec(id="call_rej_guard", name="create_incident", args=args)],
        ),
        ModelResponse(reasoning="Acknowledged rejection.", content="No incident created."),
    )

    submit = await harness.http.post("/api/v1/runs", json={"objective": "Check billing-api"})
    run_id = submit.json()["run_id"]
    await harness.drain_worker()
    approval_id = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()["pending_approval_id"]

    assert (
        await harness.http.post(
            f"/api/v1/runs/{run_id}/approval",
            json={"decision": "reject", "note": "Not actionable."},
        )
    ).status_code == 202
    await harness.drain_worker()

    # Attempting to invoke create_incident with the REJECTED approval_id is blocked
    blocked = await harness.container.tool_executor.execute(
        "create_incident",
        args,
        ToolExecutionContext(run_id=run_id, approval_id=approval_id),
    )
    assert blocked.ok is False
    assert blocked.error is not None
    assert blocked.error.code == "APPROVAL_REQUIRED"
    assert (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()[
        "count"
    ] == 0


async def test_create_incident_never_blindly_retries_on_timeout_and_validates_output_schema(
    harness_factory: HarnessFactory,
) -> None:
    from ops_harness.domain.models import IncidentRecord
    from ops_harness.storage.memory import InMemoryStorageBundle

    class _TimeoutOnceIncidentStorage(InMemoryStorageBundle):
        def __init__(self) -> None:
            super().__init__()
            self.create_incident_calls = 0

        async def create_incident(self, incident: IncidentRecord) -> IncidentRecord:
            self.create_incident_calls += 1
            raise TimeoutError("Downstream incident API timed out after write submission")

    flaky_storage = _TimeoutOnceIncidentStorage()
    client = await harness_factory(storage=flaky_storage)

    def _handle_timeout_error(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["ok"] is False
        assert obs["error"]["code"] == "TOOL_EXECUTION_ERROR"
        assert "timed out" in obs["error"]["message"]
        return ModelResponse(
            reasoning="Incident creation timed out; NOT blindly retrying side effect.",
            content="Incident submission timed out; verify incident system before retrying.",
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV1 incident for api-gateway outage.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_timeout",
                    name="create_incident",
                    args={
                        "title": "api-gateway 502 outage",
                        "description": "Gateway returning 502s.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        _handle_timeout_error,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate api-gateway 502 outage"},
    )
    run_id = submit.json()["run_id"]
    await client.drain_worker()

    assert (
        await client.http.post(f"/api/v1/runs/{run_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await client.drain_worker()

    # Strictly ONE side-effecting attempt — ZERO blind retries!
    assert flaky_storage.create_incident_calls == 1

    done = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done["status"] == "COMPLETED"
    assert "timed out" in done["final_response"].lower()

    trace = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert [e for e in trace if e["event_type"] == "tool_retry"] == []
    tool_errors = [e for e in trace if e["event_type"] == "tool_error"]
    assert len(tool_errors) == 1
    assert tool_errors[0]["attempt"] == 1
    assert tool_errors[0]["tool_name"] == "create_incident"

    # Also verify strict output schema validation on create_incident via malformed_output fault
    client2 = await harness_factory()
    client2.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV3 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_malformed_out",
                    name="create_incident",
                    args={
                        "title": "redis-cache failover warning",
                        "description": "Primary node failed over.",
                        "severity": "SEV3",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Handled malformed incident tool output safely.",
            content="Incident API returned malformed output; escalated manually.",
        ),
    )
    sub2 = await client2.http.post(
        "/api/v1/runs",
        json={
            "objective": "Create incident for redis-cache failover",
            "debug_faults": {"create_incident": {"mode": "malformed_output"}},
        },
    )
    run2_id = sub2.json()["run_id"]
    await client2.drain_worker()
    assert (
        await client2.http.post(f"/api/v1/runs/{run2_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await client2.drain_worker()

    trace2 = (await client2.http.get(f"/api/v1/runs/{run2_id}/trace")).json()["events"]
    err2 = [e for e in trace2 if e["event_type"] == "tool_error"]
    assert len(err2) == 1
    assert err2[0]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert err2[0]["error"]["details"]["stage"] == "output"


async def test_default_mock_adapter_supports_interactive_escalation_approval_and_rejection(
    harness: HarnessTestClient,
) -> None:
    # Approve path without queued turns
    sub1 = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api outage and create an incident"},
    )
    run1_id = sub1.json()["run_id"]
    await harness.drain_worker()

    paused1 = (await harness.http.get(f"/api/v1/runs/{run1_id}")).json()
    assert paused1["status"] == "WAITING_APPROVAL"
    assert paused1["pending_approval"]["proposed_args"]["severity"] == "SEV1"

    assert (
        await harness.http.post(f"/api/v1/runs/{run1_id}/approval", json={"decision": "approve"})
    ).status_code == 202
    await harness.drain_worker()

    done1 = (await harness.http.get(f"/api/v1/runs/{run1_id}")).json()
    assert done1["status"] == "COMPLETED"
    inc1 = (await harness.http.get("/api/v1/incidents", params={"run_id": run1_id})).json()
    assert inc1["count"] == 1
    assert inc1["items"][0]["incident_id"] in done1["final_response"]

    # Reject path without queued turns
    sub2 = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check payments-api and escalate if needed"},
    )
    run2_id = sub2.json()["run_id"]
    await harness.drain_worker()

    paused2 = (await harness.http.get(f"/api/v1/runs/{run2_id}")).json()
    assert paused2["status"] == "WAITING_APPROVAL"

    assert (
        await harness.http.post(
            f"/api/v1/runs/{run2_id}/approval",
            json={"decision": "reject", "note": "Already mitigated by rollback."},
        )
    ).status_code == 202
    await harness.drain_worker()

    done2 = (await harness.http.get(f"/api/v1/runs/{run2_id}")).json()
    assert done2["status"] == "COMPLETED"
    assert "Already mitigated by rollback." in done2["final_response"]
    assert (await harness.http.get("/api/v1/incidents", params={"run_id": run2_id})).json()[
        "count"
    ] == 0


async def test_continue_run_reproposing_create_incident_after_rejection_creates_new_approval(
    harness_factory: HarnessFactory,
) -> None:
    from ops_harness.tools.incident_tool import build_incident_idempotency_key

    # 1. Default mock adapter: Turn 1 rejects -> COMPLETED -> CONTINUE_RUN proposes again -> approve
    client_mock = await harness_factory()
    sub = await client_mock.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api outage and create an incident"},
    )
    assert sub.status_code == 202
    run_id = sub.json()["run_id"]
    await client_mock.drain_worker()

    paused1 = (await client_mock.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused1["status"] == "WAITING_APPROVAL"
    approval_1_id = paused1["pending_approval_id"]
    key_1 = paused1["pending_approval"]["idempotency_key"]

    rej = await client_mock.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "reject", "note": "Wait for rollback verification first."},
    )
    assert rej.status_code == 202
    await client_mock.drain_worker()

    done1 = (await client_mock.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done1["status"] == "COMPLETED"
    assert (await client_mock.http.get("/api/v1/incidents", params={"run_id": run_id})).json()[
        "count"
    ] == 0

    # Turn 2 via CONTINUE_RUN re-requests incident creation
    cont = await client_mock.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Rollback failed — create an incident for payments-api now"},
    )
    assert cont.status_code == 202
    assert cont.json()["job_type"] == "CONTINUE_RUN"
    await client_mock.drain_worker()

    paused2 = (await client_mock.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused2["status"] == "WAITING_APPROVAL"
    approval_2_id = paused2["pending_approval_id"]
    assert approval_2_id is not None
    assert approval_2_id != approval_1_id
    assert paused2["pending_approval"]["status"] == "PENDING"
    assert paused2["pending_approval"]["idempotency_key"] != key_1

    app2 = await client_mock.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "ic-oncall@example.com"},
    )
    assert app2.status_code == 202
    await client_mock.drain_worker()

    done2 = (await client_mock.http.get(f"/api/v1/runs/{run_id}")).json()
    assert done2["status"] == "COMPLETED"
    incidents = (await client_mock.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert incidents["count"] == 1
    assert incidents["items"][0]["approval_id"] == approval_2_id

    # 2. Same tool_call_id & args across Turn 1 vs CONTINUE_RUN get distinct keys via job_id
    client_same_id = await harness_factory()
    same_args = {
        "title": "payments-api persistent outage",
        "description": "5xx error rate remains above 30%.",
        "severity": "SEV1",
    }
    client_same_id.model.queue_turns(
        ModelResponse(
            reasoning="Turn 1 incident proposal.",
            tool_calls=[ToolCallSpec(id="call_inc_reused", name="create_incident", args=same_args)],
        ),
        ModelResponse(reasoning="Turn 1 rejected.", content="No incident created in turn 1."),
        ModelResponse(
            reasoning="Turn 2 re-proposing incident with identical tool_call_id.",
            tool_calls=[ToolCallSpec(id="call_inc_reused", name="create_incident", args=same_args)],
        ),
        ModelResponse(reasoning="Turn 2 approved.", content="Incident created in turn 2."),
    )
    sub2 = await client_same_id.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api outage"},
    )
    r2_id = sub2.json()["run_id"]
    await client_same_id.drain_worker()
    first_apr = (await client_same_id.http.get(f"/api/v1/runs/{r2_id}")).json()[
        "pending_approval_id"
    ]
    assert (
        await client_same_id.http.post(
            f"/api/v1/runs/{r2_id}/approval",
            json={"decision": "reject", "note": "Hold off"},
        )
    ).status_code == 202
    await client_same_id.drain_worker()

    assert (
        await client_same_id.http.post(
            f"/api/v1/runs/{r2_id}/input",
            json={"message": "Create incident now"},
        )
    ).status_code == 202
    await client_same_id.drain_worker()

    second_paused = (await client_same_id.http.get(f"/api/v1/runs/{r2_id}")).json()
    assert second_paused["status"] == "WAITING_APPROVAL"
    assert second_paused["pending_approval_id"] != first_apr
    assert second_paused["pending_approval"]["status"] == "PENDING"

    assert (
        await client_same_id.http.post(
            f"/api/v1/runs/{r2_id}/approval",
            json={"decision": "approve"},
        )
    ).status_code == 202
    await client_same_id.drain_worker()
    assert (await client_same_id.http.get("/api/v1/incidents", params={"run_id": r2_id})).json()[
        "count"
    ] == 1

    # Same job_id replay produces the EXACT same idempotency_key (crash-replay idempotency)
    k_same_a = build_incident_idempotency_key(
        run_id="run_1",
        thread_id="thr_1",
        job_id="job_a",
        tool_call_id="tc_1",
        proposed_args=same_args,
        step=1,
    )
    k_same_b = build_incident_idempotency_key(
        run_id="run_1",
        thread_id="thr_1",
        job_id="job_a",
        tool_call_id="tc_1",
        proposed_args=same_args,
        step=1,
    )
    k_diff_job = build_incident_idempotency_key(
        run_id="run_1",
        thread_id="thr_1",
        job_id="job_b",
        tool_call_id="tc_1",
        proposed_args=same_args,
        step=1,
    )
    assert k_same_a == k_same_b
    assert k_same_a != k_diff_job


async def test_approved_and_edited_tool_message_includes_explicit_approval_metadata(
    harness_factory: HarnessFactory,
) -> None:
    # 1. Plain approve decision enriches ToolMessage with approved=True, was_edited=False, etc.
    client_approve = await harness_factory()
    observed_approve: dict[str, object] = {}

    def _capture_approve_obs(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        observed_approve.update(obs)
        return ModelResponse(
            reasoning="Approval completed and incident created.",
            content=f"Approved and opened {obs['incident_id']}.",
        )

    client_approve.model.queue_turns(
        ModelResponse(
            reasoning="payments-api has 34.5% errors; proposing SEV1.",
            tool_calls=[
                ToolCallSpec(
                    id="call_meta_approve",
                    name="create_incident",
                    args={
                        "title": "payments-api outage",
                        "description": "34.5% 5xx after v4.18.2.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        _capture_approve_obs,
    )
    sub1 = await client_approve.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api outage"},
    )
    r1_id = sub1.json()["run_id"]
    await client_approve.drain_worker()
    assert (
        await client_approve.http.post(
            f"/api/v1/runs/{r1_id}/approval",
            json={
                "decision": "approve",
                "reviewer": "ic-primary@example.com",
                "note": "Verified in live dashboard.",
            },
        )
    ).status_code == 202
    await client_approve.drain_worker()

    assert observed_approve["approved"] is True
    assert observed_approve["decision"] == "approved"
    assert observed_approve["was_edited"] is False
    assert observed_approve["reviewer"] == "ic-primary@example.com"
    assert observed_approve["decision_note"] == "Verified in live dashboard."
    assert observed_approve["proposed_args"] == {
        "title": "payments-api outage",
        "description": "34.5% 5xx after v4.18.2.",
        "severity": "SEV1",
    }
    assert observed_approve["final_args"] == observed_approve["proposed_args"]
    assert isinstance(observed_approve["incident"], dict)
    assert observed_approve["incident"]["incident_id"] == observed_approve["incident_id"]
    assert observed_approve["incident"]["status"] == "OPEN"
    status_note = str(observed_approve.get("status_note") or "")
    assert "already" in status_note.lower()
    assert "open" in status_note.lower()

    # 2. Edit decision marks decision="edited_and_approved", was_edited=True, and exposes final_args
    client_edit = await harness_factory()
    observed_edit: dict[str, object] = {}

    def _capture_edit_obs(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        observed_edit.update(obs)
        return ModelResponse(
            reasoning="Edited approval completed and incident created.",
            content=f"Opened edited ticket {obs['incident_id']}.",
        )

    client_edit.model.queue_turns(
        ModelResponse(
            reasoning="Proposing SEV1 for checkout latency.",
            tool_calls=[
                ToolCallSpec(
                    id="call_meta_edit",
                    name="create_incident",
                    args={
                        "title": "checkout-service outage",
                        "description": "High p95 latency observed.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        _capture_edit_obs,
    )
    sub2 = await client_edit.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate checkout-service issue"},
    )
    r2_id = sub2.json()["run_id"]
    await client_edit.drain_worker()
    assert (
        await client_edit.http.post(
            f"/api/v1/runs/{r2_id}/approval",
            json={
                "decision": "edit",
                "reviewer": "sre-commander@example.com",
                "note": "Adjusted title and downgraded to SEV2.",
                "edited_args": {
                    "title": "[Confirmed] checkout-service degraded latency",
                    "severity": "SEV2",
                },
            },
        )
    ).status_code == 202
    await client_edit.drain_worker()

    assert observed_edit["approved"] is True
    assert observed_edit["decision"] == "edited_and_approved"
    assert observed_edit["was_edited"] is True
    assert observed_edit["reviewer"] == "sre-commander@example.com"
    assert observed_edit["decision_note"] == "Adjusted title and downgraded to SEV2."
    assert observed_edit["proposed_args"] == {
        "title": "checkout-service outage",
        "description": "High p95 latency observed.",
        "severity": "SEV1",
    }
    assert observed_edit["final_args"] == {
        "title": "[Confirmed] checkout-service degraded latency",
        "description": "High p95 latency observed.",
        "severity": "SEV2",
    }
    assert isinstance(observed_edit["incident"], dict)
    assert observed_edit["incident"]["title"] == "[Confirmed] checkout-service degraded latency"
    assert observed_edit["incident"]["severity"] == "SEV2"


async def test_approval_reasoning_uses_current_turn_or_synthesizes_instead_of_stale_prior_turn(
    harness_factory: HarnessFactory,
) -> None:
    # 1. Step 2 omits reasoning -> ApprovalRecord must NOT reuse Step 1's tool-planning blurb
    client_stale = await harness_factory()
    client_stale.model.queue_turns(
        ModelResponse(
            reasoning="Step 1 planning: calling get_service_status to inspect payments-api.",
            tool_calls=[
                ToolCallSpec(
                    id="call_step1_status",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning=None,
            content="",
            tool_calls=[
                ToolCallSpec(
                    id="call_step2_inc_no_reasoning",
                    name="create_incident",
                    args={
                        "title": "payments-api DB pool exhaustion",
                        "description": "p95=4850ms and 34.5% 5xx after v4.18.2.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
    )

    sub1 = await client_stale.http.post(
        "/api/v1/runs",
        json={"objective": "Diagnose payments-api and escalate"},
    )
    r1_id = sub1.json()["run_id"]
    await client_stale.drain_worker()

    paused1 = (await client_stale.http.get(f"/api/v1/runs/{r1_id}")).json()
    assert paused1["status"] == "WAITING_APPROVAL"
    apr1_reasoning = paused1["pending_approval"]["reasoning"]
    assert apr1_reasoning is not None
    assert "Step 1 planning" not in apr1_reasoning
    assert "SEV1" in apr1_reasoning
    assert "payments-api DB pool exhaustion" in apr1_reasoning
    assert "4850ms" in apr1_reasoning

    trace1 = (await client_stale.http.get(f"/api/v1/runs/{r1_id}/trace")).json()["events"]
    apr_req1 = [e for e in trace1 if e["event_type"] == "approval_requested"]
    assert len(apr_req1) == 1
    assert apr_req1[0]["reasoning"] == apr1_reasoning

    # 2. Step 2 includes <analysis> rationale -> ApprovalRecord uses Step 2's rationale verbatim
    client_fresh = await harness_factory()
    client_fresh.model.queue_turns(
        ModelResponse(
            reasoning="Step 1 planning: calling get_service_status first.",
            tool_calls=[
                ToolCallSpec(
                    id="call_fresh_step1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                )
            ],
        ),
        ModelResponse(
            reasoning=None,
            content=(
                "<analysis>Confirmed Tier-0 payments-api outage (34.5% 5xx); SEV1 required."
                "</analysis>"
            ),
            tool_calls=[
                ToolCallSpec(
                    id="call_fresh_step2",
                    name="create_incident",
                    args={
                        "title": "payments-api Tier-0 outage",
                        "description": "Severe DB pool exhaustion.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
    )

    sub2 = await client_fresh.http.post(
        "/api/v1/runs",
        json={"objective": "Diagnose payments-api and escalate with rationale"},
    )
    r2_id = sub2.json()["run_id"]
    await client_fresh.drain_worker()

    paused2 = (await client_fresh.http.get(f"/api/v1/runs/{r2_id}")).json()
    assert paused2["status"] == "WAITING_APPROVAL"
    assert (
        paused2["pending_approval"]["reasoning"]
        == "Confirmed Tier-0 payments-api outage (34.5% 5xx); SEV1 required."
    )






