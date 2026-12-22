"""Behavioral tests for async run lifecycle, worker queue & LangGraph execution."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from ops_harness.llm.base import ModelResponse, TokenUsage
from ops_harness.storage.memory import InMemoryStorageBundle
from ops_harness.worker.runner import Worker
from tests.conftest import HarnessTestClient

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


async def test_health_endpoint_reports_ok_when_storage_is_reachable(
    harness: HarnessTestClient,
) -> None:
    response = await harness.http.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["storage_connected"] is True
    assert body["storage_backend"] == "memory"
    assert body["llm_provider"] == "mock"


async def test_health_endpoint_reports_degraded_when_storage_is_unreachable(
    harness_factory: HarnessFactory,
) -> None:
    storage = InMemoryStorageBundle(healthy=False)
    client = await harness_factory(storage=storage)

    response = await client.http.get("/api/v1/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["storage_connected"] is False


async def test_submit_run_returns_202_and_persists_queued_run_and_job(
    harness: HarnessTestClient,
) -> None:
    response = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate elevated p95 latency on payments-api"},
    )

    assert response.status_code == 202
    created = response.json()
    assert created["run_id"].startswith("run_")
    assert created["job_id"].startswith("job_")
    assert created["thread_id"].startswith("thr_")
    assert created["status"] == "QUEUED"

    fetched = await harness.http.get(f"/api/v1/runs/{created['run_id']}")
    assert fetched.status_code == 200
    run = fetched.json()
    assert run["run_id"] == created["run_id"]
    assert run["thread_id"] == created["thread_id"]
    assert run["objective"] == "Investigate elevated p95 latency on payments-api"
    assert run["status"] == "QUEUED"
    assert run["step_count"] == 0
    assert run["final_response"] is None
    assert run["latest_reasoning"] is None
    assert run["completed_at"] is None


async def test_submit_run_enforces_server_side_hard_caps_on_config(
    harness: HarnessTestClient,
) -> None:
    response = await harness.http.post(
        "/api/v1/runs",
        json={
            "objective": "Check checkout-service health",
            "config": {
                "max_steps": 999,
                "max_duration_seconds": 9999.0,
                "tool_timeout_seconds": 500.0,
            },
        },
    )

    assert response.status_code == 202
    created = response.json()
    assert created["config"]["max_steps"] == 30
    assert created["config"]["max_duration_seconds"] == 300.0
    assert created["config"]["tool_timeout_seconds"] == 30.0


async def test_submit_run_rejects_invalid_payloads_with_422(
    harness: HarnessTestClient,
) -> None:
    blank = await harness.http.post("/api/v1/runs", json={"objective": "   "})
    assert blank.status_code == 422

    bad_steps = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check auth-service", "config": {"max_steps": 0}},
    )
    assert bad_steps.status_code == 422


async def test_get_unknown_run_returns_404(harness: HarnessTestClient) -> None:
    response = await harness.http.get("/api/v1/runs/run_does_not_exist")
    assert response.status_code == 404
    assert "run_does_not_exist" in response.json()["detail"]


async def test_list_runs_supports_status_filtering_and_newest_first_order(
    harness: HarnessTestClient,
) -> None:
    first = (await harness.http.post("/api/v1/runs", json={"objective": "First check"})).json()
    second = (await harness.http.post("/api/v1/runs", json={"objective": "Second check"})).json()

    all_resp = await harness.http.get("/api/v1/runs")
    assert all_resp.status_code == 200
    all_body = all_resp.json()
    assert all_body["count"] == 2
    assert [item["run_id"] for item in all_body["items"]] == [second["run_id"], first["run_id"]]

    queued_resp = await harness.http.get("/api/v1/runs", params={"status": "QUEUED"})
    assert queued_resp.status_code == 200
    assert queued_resp.json()["count"] == 2

    completed_resp = await harness.http.get("/api/v1/runs", params={"status": "COMPLETED"})
    assert completed_resp.status_code == 200
    assert completed_resp.json()["count"] == 0

    invalid_resp = await harness.http.get("/api/v1/runs", params={"status": "BOGUS"})
    assert invalid_resp.status_code == 422


async def test_worker_processes_queued_run_to_completion_with_reasoning_and_trace(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            content=(
                "<reasoning>Checked request scope for billing-api and verified no active alert."
                "</reasoning>\nBilling-api is operating normally with no escalation needed."
            ),
            usage=TokenUsage(input_tokens=42, output_tokens=28, total_tokens=70),
        )
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize current status for billing-api"},
    )
    assert submit.status_code == 202
    created = submit.json()
    run_id = created["run_id"]
    job_id = created["job_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    claimed = jobs[0]
    assert claimed.job_id == job_id
    assert claimed.status == "COMPLETED"
    assert claimed.worker_id == harness.container.worker.worker_id
    assert claimed.locked_at is not None
    assert claimed.lease_expires_at is not None
    assert claimed.lease_expires_at > claimed.locked_at
    assert claimed.attempts == 1

    # Queue is now empty
    assert await harness.container.worker.process_next_job() is None

    # Poll completed run via HTTP
    run_resp = await harness.http.get(f"/api/v1/runs/{run_id}")
    assert run_resp.status_code == 200
    run = run_resp.json()
    assert run["status"] == "COMPLETED"
    assert (
        run["latest_reasoning"]
        == "Checked request scope for billing-api and verified no active alert."
    )
    assert run["final_response"] == "Billing-api is operating normally with no escalation needed."
    assert run["step_count"] == 1
    assert run["usage"]["input_tokens"] == 42
    assert run["usage"]["output_tokens"] == 28
    assert run["usage"]["total_tokens"] == 70
    assert run["usage"]["llm_calls"] == 1
    assert run["usage"]["total_latency_ms"] >= 0
    assert run["completed_at"] is not None

    # Completed filter reflects transition
    completed_list = await harness.http.get("/api/v1/runs", params={"status": "COMPLETED"})
    assert completed_list.json()["count"] == 1
    assert completed_list.json()["items"][0]["run_id"] == run_id

    # Trace endpoint returns ordered timeline with latency, usage, and reasoning
    trace_resp = await harness.http.get(f"/api/v1/runs/{run_id}/trace")
    assert trace_resp.status_code == 200
    trace_body = trace_resp.json()
    assert trace_body["run_id"] == run_id
    events = trace_body["events"]
    assert trace_body["count"] == len(events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert [e["event_type"] for e in events] == ["run_started", "llm_call", "run_completed"]

    llm_event = events[1]
    assert llm_event["step"] == 1
    assert llm_event["job_id"] == job_id
    assert llm_event["duration_ms"] is not None
    assert llm_event["duration_ms"] >= 0
    assert (
        llm_event["reasoning"]
        == "Checked request scope for billing-api and verified no active alert."
    )
    assert llm_event["usage"] == {"input_tokens": 42, "output_tokens": 28, "total_tokens": 70}


async def test_get_trace_for_unknown_run_returns_404(harness: HarnessTestClient) -> None:
    response = await harness.http.get("/api/v1/runs/run_missing/trace")
    assert response.status_code == 404
    assert "run_missing" in response.json()["detail"]


async def test_concurrent_workers_atomically_claim_each_job_once(
    harness: HarnessTestClient,
) -> None:
    import asyncio

    await harness.http.post("/api/v1/runs", json={"objective": "Check payments-api"})

    worker_a = Worker(
        storage=harness.container.storage,
        orchestrator=harness.container.orchestrator,
        worker_id="worker-a",
    )
    worker_b = Worker(
        storage=harness.container.storage,
        orchestrator=harness.container.orchestrator,
        worker_id="worker-b",
    )

    results = await asyncio.gather(
        worker_a.process_next_job(),
        worker_b.process_next_job(),
    )
    claimed_jobs = [job for job in results if job is not None]
    assert len(claimed_jobs) == 1
    assert claimed_jobs[0].status == "COMPLETED"
    assert claimed_jobs[0].worker_id in {"worker-a", "worker-b"}


async def test_unhandled_llm_error_marks_run_and_job_failed_without_crashing_worker(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(RuntimeError("upstream gateway exploded"))

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate search-service outage"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "FAILED"
    assert jobs[0].error is not None
    assert jobs[0].error.code == "INTERNAL_ERROR"
    assert "upstream gateway exploded" in jobs[0].error.message

    run_resp = await harness.http.get(f"/api/v1/runs/{run_id}")
    assert run_resp.status_code == 200
    run = run_resp.json()
    assert run["status"] == "FAILED"
    assert run["error"]["code"] == "INTERNAL_ERROR"
    assert "upstream gateway exploded" in run["error"]["message"]
    assert run["completed_at"] is not None

    trace_resp = await harness.http.get(f"/api/v1/runs/{run_id}/trace")
    events = trace_resp.json()["events"]
    assert [e["event_type"] for e in events] == ["run_started", "run_failed"]
    assert events[-1]["error"]["code"] == "INTERNAL_ERROR"

    # Worker continues processing subsequent healthy runs cleanly
    next_submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check healthy-service"},
    )
    next_run_id = next_submit.json()["run_id"]
    next_jobs = await harness.drain_worker()
    assert len(next_jobs) == 1
    assert next_jobs[0].status == "COMPLETED"
    next_run = (await harness.http.get(f"/api/v1/runs/{next_run_id}")).json()
    assert next_run["status"] == "COMPLETED"
    assert next_run["latest_reasoning"] is not None
    assert next_run["final_response"] is not None


async def test_api_and_worker_emit_correlated_structured_json_logs(
    harness: HarnessTestClient,
) -> None:
    import json
    import logging

    from ops_harness.observability.logging import JsonLogFormatter

    captured_lines: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_lines.append(self.format(record))

    handler = _ListHandler()
    handler.setFormatter(JsonLogFormatter())
    pkg_logger = logging.getLogger("ops_harness")
    prev_level = pkg_logger.level
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.addHandler(handler)
    try:
        submit = await harness.http.post(
            "/api/v1/runs",
            json={"objective": "Audit logs correlation for orders-api"},
        )
        created = submit.json()
        await harness.drain_worker()
    finally:
        pkg_logger.removeHandler(handler)
        pkg_logger.setLevel(prev_level)

    records = [json.loads(line) for line in captured_lines]
    api_records = [r for r in records if r["component"] == "api"]
    worker_records = [r for r in records if r["component"] == "worker"]

    assert len(api_records) >= 1
    assert len(worker_records) >= 3

    for rec in api_records + worker_records:
        assert rec["run_id"] == created["run_id"]
        assert rec["job_id"] == created["job_id"]
        assert rec["thread_id"] == created["thread_id"]
        assert isinstance(rec["step"], int)

    assert any(r["step"] == 1 and r.get("event") == "llm_call" for r in worker_records)
