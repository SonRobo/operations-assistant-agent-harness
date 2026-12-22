"""SSE agent step streaming, incident ticket adjustment API, and CORS tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest

from ops_harness.api import routes_runs
from ops_harness.config import Settings
from ops_harness.domain.models import utc_now
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from ops_harness.llm.scripted import ScriptedModelAdapter
from ops_harness.storage.mongo import MongoStorageBundle
from tests.conftest import HarnessTestClient
from tests.test_07_mongo_integration import LiveMongoSession, _require_live_mongodb_uri

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


async def test_cors_preflight_allows_configured_origins_and_rejects_unknown_origins(
    harness_factory: HarnessFactory,
) -> None:
    harness = await harness_factory(
        settings=Settings(
            storage_backend="memory",
            llm_provider="mock",
            opik_enabled=False,
            seed_on_startup=False,
            api_cors_origins="http://localhost:3000, http://127.0.0.1:5173",
        )
    )

    allowed = await harness.http.options(
        "/api/v1/incidents/inc_demo",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "Content-Type, Last-Event-ID",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    allow_methods = allowed.headers.get("access-control-allow-methods", "")
    assert "PATCH" in allow_methods

    allowed_vite = await harness.http.get(
        "/api/v1/health",
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert allowed_vite.status_code == 200
    assert allowed_vite.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    blocked = await harness.http.options(
        "/api/v1/runs",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers


async def _create_approved_incident(harness: HarnessTestClient) -> tuple[str, str]:
    """Create a real incident via the top-level HTTP + Worker approval seam."""
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Confirmed payments-api outage; proposing SEV1 incident.",
            tool_calls=[
                ToolCallSpec(
                    id="call_inc_t09_1",
                    name="create_incident",
                    args={
                        "title": "payments-api elevated 5xx errors",
                        "description": "Error rate spiked to 34.5% following deploy v4.18.2.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Incident approved and persisted.",
            content="Incident has been opened for payments-api.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api outage and create an incident"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    await harness.drain_worker()
    paused = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == "WAITING_APPROVAL"

    approve = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "oncall@example.com"},
    )
    assert approve.status_code == 202
    await harness.drain_worker()

    listed = (await harness.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert listed["count"] == 1
    return run_id, str(listed["items"][0]["incident_id"])


async def test_get_and_patch_incident_updates_fields_validates_strictly_and_handles_404(
    harness: HarnessTestClient,
) -> None:
    run_id, incident_id = await _create_approved_incident(harness)

    # 404 on unknown incident ID for both GET and PATCH
    missing_get = await harness.http.get("/api/v1/incidents/inc_does_not_exist")
    assert missing_get.status_code == 404
    missing_patch = await harness.http.patch(
        "/api/v1/incidents/inc_does_not_exist",
        json={"status": "ACKNOWLEDGED"},
    )
    assert missing_patch.status_code == 404

    # GET single incident returns initial OPEN state with notes=None, updated_at=None
    fetched = await harness.http.get(f"/api/v1/incidents/{incident_id}")
    assert fetched.status_code == 200
    initial = fetched.json()
    assert initial["incident_id"] == incident_id
    assert initial["run_id"] == run_id
    assert initial["title"] == "payments-api elevated 5xx errors"
    assert initial["severity"] == "SEV1"
    assert initial["status"] == "OPEN"
    assert initial["notes"] is None
    assert initial["updated_at"] is None

    # Invalid PATCH payloads must return 422 and leave incident unchanged
    invalid_payloads = [
        {},
        {"unknown_field": "nope"},
        {"title": ""},
        {"title": "   "},
        {"title": None},
        {"description": ""},
        {"description": "   "},
        {"description": None},
        {"severity": "SEV9"},
        {"severity": None},
        {"status": "CLOSED"},
        {"status": None},
    ]
    for bad in invalid_payloads:
        bad_resp = await harness.http.patch(f"/api/v1/incidents/{incident_id}", json=bad)
        assert bad_resp.status_code == 422, f"Expected 422 for {bad}, got {bad_resp.status_code}"

    # Partial PATCH updates status + notes while preserving title, description, severity
    patch_1 = await harness.http.patch(
        f"/api/v1/incidents/{incident_id}",
        json={
            "status": "ACKNOWLEDGED",
            "notes": "  Rollback to v4.18.1 initiated by SRE.  ",
        },
    )
    assert patch_1.status_code == 200
    body_1 = patch_1.json()
    assert body_1["status"] == "ACKNOWLEDGED"
    assert body_1["notes"] == "Rollback to v4.18.1 initiated by SRE."
    assert body_1["title"] == "payments-api elevated 5xx errors"
    assert body_1["severity"] == "SEV1"
    assert body_1["updated_at"] is not None

    # List filter by status returns the acknowledged ticket
    ack_list = await harness.http.get("/api/v1/incidents", params={"status": "ACKNOWLEDGED"})
    assert ack_list.status_code == 200
    assert ack_list.json()["count"] == 1
    assert ack_list.json()["items"][0]["incident_id"] == incident_id

    open_list = await harness.http.get("/api/v1/incidents", params={"status": "OPEN"})
    assert open_list.status_code == 200
    assert open_list.json()["count"] == 0

    # Full field adjustment (title, description, severity, status) preserves existing notes
    patch_2 = await harness.http.patch(
        f"/api/v1/incidents/{incident_id}",
        json={
            "title": "  payments-api checkout 5xx mitigated  ",
            "description": "  Traffic shifted back to v4.18.1; error rate dropped below 0.1%.  ",
            "severity": "SEV2",
            "status": "MITIGATED",
        },
    )
    assert patch_2.status_code == 200
    body_2 = patch_2.json()
    assert body_2["title"] == "payments-api checkout 5xx mitigated"
    assert body_2["description"] == (
        "Traffic shifted back to v4.18.1; error rate dropped below 0.1%."
    )
    assert body_2["severity"] == "SEV2"
    assert body_2["status"] == "MITIGATED"
    assert body_2["notes"] == "Rollback to v4.18.1 initiated by SRE."
    assert body_2["updated_at"] is not None

    # Explicit notes clearing & resolving
    patch_3 = await harness.http.patch(
        f"/api/v1/incidents/{incident_id}",
        json={"status": "RESOLVED", "notes": "   "},
    )
    assert patch_3.status_code == 200
    body_3 = patch_3.json()
    assert body_3["status"] == "RESOLVED"
    assert body_3["notes"] is None

    # Re-fetching via GET reflects persisted updates
    refetched = (await harness.http.get(f"/api/v1/incidents/{incident_id}")).json()
    assert refetched == body_3


@dataclass(frozen=True)
class ParsedSSEEvent:
    event: str
    data: dict[str, Any]
    event_id: str | None = None


def _parse_sse_stream(raw_text: str) -> tuple[list[ParsedSSEEvent], list[str]]:
    """Parse raw text/event-stream payload into structured events and comment lines."""
    events: list[ParsedSSEEvent] = []
    comments: list[str] = []
    normalized = raw_text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        event_id: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if not line:
                continue
            if line.startswith(":"):
                comments.append(line)
            elif line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("id:"):
                event_id = line[len("id:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if data_lines:
            events.append(
                ParsedSSEEvent(
                    event=event_name,
                    data=json.loads("\n".join(data_lines)),
                    event_id=event_id,
                )
            )
    return events, comments


async def test_sse_stream_returns_404_for_unknown_run(harness: HarnessTestClient) -> None:
    resp = await harness.http.get("/api/v1/runs/run_unknown_sse/stream")
    assert resp.status_code == 404
    body = resp.json()
    assert "not found" in body["detail"].lower()
    assert body["error"]["details"] == {"resource": "Run", "id": "run_unknown_sse"}


async def test_sse_stream_emits_live_progression_from_queued_to_completed_terminal(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Checking auth-service status telemetry before answering.",
            tool_calls=[
                ToolCallSpec(
                    id="call_sse_auth_1",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
            usage=TokenUsage(input_tokens=40, output_tokens=18, total_tokens=58),
        ),
        ModelResponse(
            reasoning="auth-service is healthy with 99.99% uptime; reporting summary.",
            content="auth-service is healthy and operating within SLO.",
            usage=TokenUsage(input_tokens=65, output_tokens=22, total_tokens=87),
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service health"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    async def _run_worker_shortly() -> None:
        await asyncio.sleep(0.06)
        await harness.drain_worker()

    worker_task = asyncio.create_task(_run_worker_shortly())
    try:
        resp = await harness.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"poll_interval_ms": 25, "max_seconds": 5.0},
        )
    finally:
        await worker_task

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers.get("cache-control") == "no-cache"
    assert resp.headers.get("connection") == "keep-alive"
    assert resp.headers.get("x-accel-buffering") == "no"

    events, _comments = _parse_sse_stream(resp.text)
    assert events, "Expected SSE events from stream"

    # First event must be initial QUEUED run_status snapshot
    assert events[0].event == "run_status"
    assert events[0].data["run_id"] == run_id
    assert events[0].data["status"] == "QUEUED"

    # Stream must terminate with stream_end (reason='terminal')
    assert events[-1].event == "stream_end"
    assert events[-1].data["run_id"] == run_id
    assert events[-1].data["status"] == "COMPLETED"
    assert events[-1].data["reason"] == "terminal"

    # Trace events must arrive in exact monotonic seq order with matching id: <seq>
    trace_events = [ev for ev in events if ev.event == "trace_event"]
    persisted_trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert len(trace_events) == len(persisted_trace)
    assert [ev.data["seq"] for ev in trace_events] == [item["seq"] for item in persisted_trace]
    assert [ev.event_id for ev in trace_events] == [str(item["seq"]) for item in persisted_trace]
    assert [ev.data["event_type"] for ev in trace_events] == [
        "run_started",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_completed",
    ]
    assert events[-1].data["last_seq"] == persisted_trace[-1]["seq"]

    # Final run_status must reflect COMPLETED with final_response and reasoning
    status_events = [ev for ev in events if ev.event == "run_status"]
    assert status_events[-1].data["status"] == "COMPLETED"
    assert status_events[-1].data["final_response"] == (
        "auth-service is healthy and operating within SLO."
    )
    assert status_events[-1].data["latest_reasoning"] is not None


async def test_sse_stream_pauses_at_waiting_approval_and_resumes_without_duplicate_traces(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            reasoning="payments-api outage confirmed; requesting incident creation approval.",
            tool_calls=[
                ToolCallSpec(
                    id="call_sse_approval_1",
                    name="create_incident",
                    args={
                        "title": "payments-api checkout failure",
                        "description": "High 5xx rate blocking checkout.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Approval executed and incident persisted; finalizing summary.",
            content="SEV1 incident created for payments-api checkout failure.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Escalate payments-api checkout failure"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    # Stream 1: live progression until WAITING_APPROVAL pause
    async def _drain_first() -> None:
        await asyncio.sleep(0.05)
        await harness.drain_worker()

    t1 = asyncio.create_task(_drain_first())
    try:
        resp_1 = await harness.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"poll_interval_ms": 25, "max_seconds": 5.0},
        )
    finally:
        await t1

    assert resp_1.status_code == 200
    events_1, _ = _parse_sse_stream(resp_1.text)
    assert events_1[-1].event == "stream_end"
    assert events_1[-1].data["status"] == "WAITING_APPROVAL"
    assert events_1[-1].data["reason"] == "paused"

    traces_1 = [ev for ev in events_1 if ev.event == "trace_event"]
    assert [ev.data["event_type"] for ev in traces_1] == [
        "run_started",
        "llm_call",
        "approval_requested",
    ]
    paused_last_seq = events_1[-1].data["last_seq"]
    assert paused_last_seq == traces_1[-1].data["seq"]

    statuses_1 = [ev for ev in events_1 if ev.event == "run_status"]
    assert statuses_1[-1].data["status"] == "WAITING_APPROVAL"
    assert statuses_1[-1].data["pending_approval"] is not None
    assert statuses_1[-1].data["pending_approval"]["proposed_args"]["severity"] == "SEV1"

    # Operator approves the pending incident proposal
    approve = await harness.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "ic@example.com"},
    )
    assert approve.status_code == 202

    # Stream 2: pass smaller after_seq=1 + larger Last-Event-ID=<paused_last_seq>;
    # server MUST take max(after_seq, Last-Event-ID) so zero earlier events replay.
    async def _drain_second() -> None:
        await asyncio.sleep(0.05)
        await harness.drain_worker()

    t2 = asyncio.create_task(_drain_second())
    try:
        resp_2 = await harness.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"after_seq": 1, "poll_interval_ms": 25, "max_seconds": 5.0},
            headers={"Last-Event-ID": str(paused_last_seq)},
        )
    finally:
        await t2

    assert resp_2.status_code == 200
    events_2, _ = _parse_sse_stream(resp_2.text)
    assert events_2[-1].event == "stream_end"
    assert events_2[-1].data["status"] == "COMPLETED"
    assert events_2[-1].data["reason"] == "terminal"

    traces_2 = [ev for ev in events_2 if ev.event == "trace_event"]
    assert traces_2, "Expected post-approval trace events"
    assert all(ev.data["seq"] > paused_last_seq for ev in traces_2)
    assert [ev.data["event_type"] for ev in traces_2] == [
        "approval_decided",
        "tool_call",
        "llm_call",
        "run_completed",
    ]

    # Combined traces from Stream 1 + Stream 2 equal full trace with ZERO duplicates
    all_streamed_seqs = [ev.data["seq"] for ev in traces_1 + traces_2]
    persisted_trace = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    assert all_streamed_seqs == [ev["seq"] for ev in persisted_trace]
    final_seq = events_2[-1].data["last_seq"]
    assert final_seq == persisted_trace[-1]["seq"]

    # Stream 3: reconnect after completion with after_seq=final_seq -> zero trace replays
    resp_3 = await harness.http.get(
        f"/api/v1/runs/{run_id}/stream",
        params={"after_seq": final_seq, "poll_interval_ms": 25, "max_seconds": 2.0},
    )
    assert resp_3.status_code == 200
    events_3, _ = _parse_sse_stream(resp_3.text)
    assert [ev for ev in events_3 if ev.event == "trace_event"] == []
    assert events_3[0].event == "run_status"
    assert events_3[0].data["status"] == "COMPLETED"
    assert events_3[-1].event == "stream_end"
    assert events_3[-1].data["reason"] == "terminal"
    assert events_3[-1].data["last_seq"] == final_seq


async def test_sse_stream_pauses_at_waiting_input_and_resumes_via_after_seq(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Objective is ambiguous; asking operator which service to check.",
            tool_calls=[
                ToolCallSpec(
                    id="call_sse_ask_1",
                    name="ask_user",
                    args={
                        "question": "Which service should I inspect?",
                        "suggested_options": ["auth-service", "payments-api"],
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Operator specified auth-service; responding clearly.",
            content="Confirmed: inspecting auth-service per your clarification.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Things seem slow"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    await harness.drain_worker()

    # Connect to already-paused WAITING_INPUT run
    resp_1 = await harness.http.get(
        f"/api/v1/runs/{run_id}/stream",
        params={"poll_interval_ms": 25, "max_seconds": 2.0},
    )
    assert resp_1.status_code == 200
    events_1, _ = _parse_sse_stream(resp_1.text)
    assert events_1[0].event == "run_status"
    assert events_1[0].data["status"] == "WAITING_INPUT"
    assert events_1[0].data["pending_question"]["question"] == "Which service should I inspect?"
    assert events_1[-1].event == "stream_end"
    assert events_1[-1].data["reason"] == "paused"
    paused_seq = events_1[-1].data["last_seq"]

    # Submit clarification and stream resumed completion with ?after_seq=paused_seq
    reply = await harness.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Check auth-service"},
    )
    assert reply.status_code == 202

    async def _drain_resumed() -> None:
        await asyncio.sleep(0.04)
        await harness.drain_worker()

    task = asyncio.create_task(_drain_resumed())
    try:
        resp_2 = await harness.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"after_seq": paused_seq, "poll_interval_ms": 25, "max_seconds": 5.0},
        )
    finally:
        await task

    assert resp_2.status_code == 200
    events_2, _ = _parse_sse_stream(resp_2.text)
    traces_2 = [ev for ev in events_2 if ev.event == "trace_event"]
    assert all(ev.data["seq"] > paused_seq for ev in traces_2)
    assert [ev.data["event_type"] for ev in traces_2] == [
        "input_received",
        "llm_call",
        "run_completed",
    ]
    assert events_2[-1].event == "stream_end"
    assert events_2[-1].data["reason"] == "terminal"


async def test_sse_stream_emits_keepalive_comments_and_closes_on_timeout(
    harness: HarnessTestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(routes_runs, "SSE_KEEPALIVE_INTERVAL_SECONDS", 0.03)

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Stay queued to verify SSE keepalive and timeout"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    resp = await harness.http.get(
        f"/api/v1/runs/{run_id}/stream",
        params={"poll_interval_ms": 25, "max_seconds": 0.14},
    )
    assert resp.status_code == 200
    events, comments = _parse_sse_stream(resp.text)
    assert any("keepalive" in c for c in comments), f"Expected : keepalive comment, got {comments}"
    assert events[0].event == "run_status"
    assert events[0].data["status"] == "QUEUED"
    assert events[-1].event == "stream_end"
    assert events[-1].data == {
        "run_id": run_id,
        "status": "QUEUED",
        "reason": "timeout",
        "last_seq": 0,
    }


@pytest.fixture
async def live_mongo_session() -> AsyncIterator[LiveMongoSession]:
    uri = await _require_live_mongodb_uri()
    session = LiveMongoSession(uri=uri, db_name=f"ops_harness_t09_{uuid4().hex[:12]}")
    try:
        yield session
    finally:
        await session.cleanup()


@pytest.mark.integration
async def test_mongo_integration_sse_stream_and_incident_patch_persist_across_restart(
    live_mongo_session: LiveMongoSession,
) -> None:
    model = ScriptedModelAdapter()
    model.queue_turns(
        ModelResponse(
            reasoning="Verified payments-api outage in MongoDB telemetry; proposing SEV1 ticket.",
            tool_calls=[
                ToolCallSpec(
                    id="call_mongo_sse_inc_1",
                    name="create_incident",
                    args={
                        "title": "payments-api outage in prod",
                        "description": "5xx error rate exceeded 30% on payments-api.",
                        "severity": "SEV1",
                    },
                )
            ],
        ),
        ModelResponse(
            reasoning="Approved incident created in MongoDB.",
            content="Created SEV1 incident for payments-api.",
        ),
    )

    client = await live_mongo_session.spawn_client(model=model, seed_on_startup=True)
    storage = client.container.storage
    assert isinstance(storage, MongoStorageBundle)

    # 1. Submit run and stream live progression against real MongoDB until WAITING_APPROVAL
    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate payments-api outage and create an incident"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    async def _drain_mongo_1() -> None:
        await asyncio.sleep(0.05)
        await client.drain_worker()

    t1 = asyncio.create_task(_drain_mongo_1())
    try:
        stream_1 = await client.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"poll_interval_ms": 25, "max_seconds": 10.0},
        )
    finally:
        await t1

    assert stream_1.status_code == 200
    events_1, _ = _parse_sse_stream(stream_1.text)
    assert events_1[-1].event == "stream_end"
    assert events_1[-1].data["status"] == "WAITING_APPROVAL"
    assert events_1[-1].data["reason"] == "paused"
    paused_seq = events_1[-1].data["last_seq"]
    assert paused_seq >= 3

    # 2. Approve and resume SSE stream using Last-Event-ID against real MongoDB
    approve = await client.http.post(
        f"/api/v1/runs/{run_id}/approval",
        json={"decision": "approve", "reviewer": "mongo-sre@example.com"},
    )
    assert approve.status_code == 202

    async def _drain_mongo_2() -> None:
        await asyncio.sleep(0.05)
        await client.drain_worker()

    t2 = asyncio.create_task(_drain_mongo_2())
    try:
        stream_2 = await client.http.get(
            f"/api/v1/runs/{run_id}/stream",
            params={"poll_interval_ms": 25, "max_seconds": 10.0},
            headers={"Last-Event-ID": str(paused_seq)},
        )
    finally:
        await t2

    assert stream_2.status_code == 200
    events_2, _ = _parse_sse_stream(stream_2.text)
    assert events_2[-1].event == "stream_end"
    assert events_2[-1].data["status"] == "COMPLETED"
    assert events_2[-1].data["reason"] == "terminal"
    traces_2 = [ev for ev in events_2 if ev.event == "trace_event"]
    assert traces_2 and all(ev.data["seq"] > paused_seq for ev in traces_2)
    assert traces_2[-1].data["event_type"] == "run_completed"

    # 3. Inspect and PATCH the persisted incident in real MongoDB
    listed = (await client.http.get("/api/v1/incidents", params={"run_id": run_id})).json()
    assert listed["count"] == 1
    incident_id = listed["items"][0]["incident_id"]

    patched = await client.http.patch(
        f"/api/v1/incidents/{incident_id}",
        json={
            "title": "payments-api outage mitigated via rollback",
            "description": "Rolled back deploy v4.18.2; 5xx rate returned to baseline.",
            "severity": "SEV2",
            "status": "MITIGATED",
            "notes": "Monitoring for 30m before resolving.",
        },
    )
    assert patched.status_code == 200
    patched_body = patched.json()
    assert patched_body["status"] == "MITIGATED"
    assert patched_body["severity"] == "SEV2"
    assert patched_body["notes"] == "Monitoring for 30m before resolving."
    assert patched_body["updated_at"] is not None

    # 4. Backwards compatibility: legacy MongoDB incident doc without notes/updated_at
    legacy_id = "inc_legacy_compat"
    await storage.incidents.insert_one(
        {
            "_id": legacy_id,
            "incident_id": legacy_id,
            "run_id": run_id,
            "approval_id": "apr_legacy_compat",
            "idempotency_key": "idem_inc_legacy_compat_01",
            "title": "Legacy incident without notes",
            "description": "Persisted prior to optional notes/updated_at schema fields.",
            "severity": "SEV3",
            "status": "OPEN",
            "created_at": utc_now(),
        }
    )

    # 5. Restart full AppContainer against the same MongoDB database and verify persistence
    await live_mongo_session.shutdown_client(client)
    restarted = await live_mongo_session.spawn_client(seed_on_startup=False)

    reloaded = await restarted.http.get(f"/api/v1/incidents/{incident_id}")
    assert reloaded.status_code == 200
    reloaded_body = reloaded.json()
    assert reloaded_body["title"] == "payments-api outage mitigated via rollback"
    assert reloaded_body["description"] == (
        "Rolled back deploy v4.18.2; 5xx rate returned to baseline."
    )
    assert reloaded_body["severity"] == "SEV2"
    assert reloaded_body["status"] == "MITIGATED"
    assert reloaded_body["notes"] == "Monitoring for 30m before resolving."
    assert reloaded_body["updated_at"] is not None

    mitigated = await restarted.http.get("/api/v1/incidents", params={"status": "MITIGATED"})
    assert mitigated.status_code == 200
    assert [item["incident_id"] for item in mitigated.json()["items"]] == [incident_id]

    legacy_get = await restarted.http.get(f"/api/v1/incidents/{legacy_id}")
    assert legacy_get.status_code == 200
    assert legacy_get.json()["status"] == "OPEN"
    assert legacy_get.json()["notes"] is None
    assert legacy_get.json()["updated_at"] is None

    legacy_patch = await restarted.http.patch(
        f"/api/v1/incidents/{legacy_id}",
        json={"status": "RESOLVED", "notes": "Legacy ticket closed cleanly."},
    )
    assert legacy_patch.status_code == 200
    assert legacy_patch.json()["status"] == "RESOLVED"
    assert legacy_patch.json()["notes"] == "Legacy ticket closed cleanly."
    assert legacy_patch.json()["updated_at"] is not None
