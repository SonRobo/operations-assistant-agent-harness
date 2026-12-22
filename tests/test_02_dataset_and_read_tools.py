"""Behavioral tests for multi-split ops dataset, seeder & read-only tools."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from langchain_core.messages import BaseMessage, ToolMessage

from ops_harness.config import Settings
from ops_harness.dataset.loader import DEFAULT_DATASET_DIR, load_dataset
from ops_harness.dataset.seeder import seed_storage
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from ops_harness.storage.memory import InMemoryStorageBundle
from tests.conftest import HarnessTestClient

HarnessFactory = Callable[..., Awaitable[HarnessTestClient]]


def test_bundled_dataset_splits_and_huggingface_dataset_card_meet_spec() -> None:
    dataset = load_dataset(local_dataset_dir=DEFAULT_DATASET_DIR)

    assert dataset.source == "local"
    assert 25 <= len(dataset.knowledge_base) <= 35
    assert 15 <= len(dataset.services) <= 20
    assert 15 <= len(dataset.eval_scenarios) <= 20

    # Knowledge base covers SEV1-SEV4 severity policies and service runbooks
    kb_ids = {doc.doc_id for doc in dataset.knowledge_base}
    assert len(kb_ids) == len(dataset.knowledge_base)
    kb_blob = " ".join(f"{d.title} {' '.join(d.tags)} {d.content}" for d in dataset.knowledge_base)
    for sev in ("SEV1", "SEV2", "SEV3", "SEV4"):
        assert sev in kb_blob

    # Services span healthy, degraded, outage, and maintenance states with telemetry
    service_names = {svc.service_name for svc in dataset.services}
    assert len(service_names) == len(dataset.services)
    assert "event-bus" in service_names
    statuses = {svc.status for svc in dataset.services}
    assert {"healthy", "degraded", "outage", "maintenance"}.issubset(statuses)
    for svc in dataset.services:
        assert svc.owner_team
        assert svc.latency_p95_ms >= 0
        assert 0 <= svc.error_rate_pct <= 100
        assert 0 <= svc.uptime_24h_pct <= 100

    # Eval scenarios span required operational categories
    scenario_ids = {sc.scenario_id for sc in dataset.eval_scenarios}
    assert len(scenario_ids) == len(dataset.eval_scenarios)
    categories = {sc.category for sc in dataset.eval_scenarios}
    assert {
        "diagnostics",
        "incident_escalation",
        "clarification",
        "fault_handling",
        "limits",
    }.issubset(categories)

    # HuggingFace Dataset Card declares YAML frontmatter with configs/splits
    card_path = DEFAULT_DATASET_DIR / "README.md"
    assert card_path.is_file()
    card_text = card_path.read_text(encoding="utf-8")
    assert card_text.startswith("---\n")
    frontmatter = card_text.split("---", 2)[1]
    assert "configs:" in frontmatter
    for split_name in ("knowledge_base", "services", "eval_scenarios"):
        assert f"config_name: {split_name}" in frontmatter
        assert f"{split_name}.jsonl" in frontmatter


async def test_seeder_loads_from_hf_when_available_and_falls_back_offline_idempotently(
    tmp_path: Path,
) -> None:
    # Prepare a custom fake HF cache directory to verify HF loading takes precedence
    hf_kb = tmp_path / "knowledge_base.jsonl"
    hf_services = tmp_path / "services.jsonl"
    hf_scenarios = tmp_path / "eval_scenarios.jsonl"

    hf_kb.write_text(
        json.dumps(
            {
                "doc_id": "hf-kb-001",
                "title": "HF Payments Latency Runbook",
                "service": "payments-api",
                "category": "runbook",
                "tags": ["payments", "latency"],
                "content": "Rollback payments-api if p95 latency exceeds 2000ms.",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hf_services.write_text(
        json.dumps(
            {
                "service_name": "payments-api",
                "status": "outage",
                "owner_team": "payments-platform",
                "latency_p95_ms": 4900.0,
                "error_rate_pct": 33.0,
                "uptime_24h_pct": 94.0,
                "dependencies": ["payments-db"],
                "recent_deployments": [
                    {
                        "version": "v9.9.9",
                        "deployed_at": "2026-01-01T00:00:00Z",
                        "deployed_by": "ci-bot",
                        "summary": "HF test deployment",
                    }
                ],
                "notes": "Loaded from HF stub",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hf_scenarios.write_text(
        json.dumps(
            {
                "scenario_id": "hf-sc-001",
                "category": "diagnostics",
                "objective": "Investigate payments-api",
                "expected_tools": ["get_service_status"],
                "expected_outcome": "COMPLETED",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    captured_tokens: list[str | None] = []

    def _fake_hf_download(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        token: str | None = None,
    ) -> str:
        assert repo_id == "acme/ops-dataset"
        assert repo_type == "dataset"
        captured_tokens.append(token)
        return str(tmp_path / filename)

    hf_storage = InMemoryStorageBundle()
    hf_settings = Settings(
        storage_backend="memory",
        hf_dataset_repo="acme/ops-dataset",
        hf_token="   ",
        seed_on_startup=True,
    )
    hf_result = await seed_storage(
        hf_storage,
        settings=hf_settings,
        hf_downloader=_fake_hf_download,
    )
    assert captured_tokens == [None, None, None], "Blank HF_TOKEN must normalize to None"
    assert hf_result.source == "huggingface"
    assert hf_result.repo_id == "acme/ops-dataset"
    assert hf_result.knowledge_base_count == 1
    assert hf_result.services_count == 1
    svc = await hf_storage.get_service("payments-api")
    assert svc is not None
    assert svc.notes == "Loaded from HF stub"

    # Offline/error fallback seamlessly loads bundled local JSONL
    def _failing_hf_download(**_kwargs: object) -> str:
        raise ConnectionError("Offline: HuggingFace Hub unreachable")

    local_storage = InMemoryStorageBundle()
    first_seed = await seed_storage(
        local_storage,
        settings=hf_settings,
        hf_downloader=_failing_hf_download,
    )
    assert first_seed.source == "local"
    assert 25 <= first_seed.knowledge_base_count <= 35
    assert 15 <= first_seed.services_count <= 20

    # Running seed_storage a second time is idempotent (same counts, no duplicates)
    second_seed = await seed_storage(
        local_storage,
        settings=hf_settings,
        hf_downloader=_failing_hf_download,
    )
    assert second_seed.source == "local"
    assert second_seed.knowledge_base_count == first_seed.knowledge_base_count
    assert second_seed.services_count == first_seed.services_count
    assert len(await local_storage.list_services()) == first_seed.services_count


def test_publish_hf_dataset_validates_inputs_and_uploads_via_hf_api() -> None:
    import pytest
    from scripts.publish_hf_dataset import publish_dataset

    class _FakeHfApi:
        def __init__(self) -> None:
            self.created: list[dict[str, object]] = []
            self.uploaded: list[dict[str, object]] = []

        def create_repo(
            self,
            *,
            repo_id: str,
            token: str | None = None,
            private: bool = False,
            repo_type: str = "dataset",
            exist_ok: bool = True,
        ) -> str:
            self.created.append(
                {
                    "repo_id": repo_id,
                    "token": token,
                    "private": private,
                    "repo_type": repo_type,
                    "exist_ok": exist_ok,
                }
            )
            return f"https://huggingface.co/datasets/{repo_id}"

        def upload_folder(
            self,
            *,
            repo_id: str,
            folder_path: str,
            repo_type: str = "dataset",
            token: str | None = None,
            commit_message: str | None = None,
        ) -> str:
            self.uploaded.append(
                {
                    "repo_id": repo_id,
                    "folder_path": folder_path,
                    "repo_type": repo_type,
                    "token": token,
                    "commit_message": commit_message,
                }
            )
            return "https://huggingface.co/datasets/acme/ops-dataset/commit/abc123"

    fake_api = _FakeHfApi()
    with pytest.raises(ValueError, match="HF_TOKEN"):
        publish_dataset(
            repo_id="acme/ops-dataset",
            token="",
            dataset_dir=DEFAULT_DATASET_DIR,
            api=fake_api,
        )

    with pytest.raises(ValueError, match="repo_id"):
        publish_dataset(
            repo_id="",
            token="hf_test_token",
            dataset_dir=DEFAULT_DATASET_DIR,
            api=fake_api,
        )

    url = publish_dataset(
        repo_id="acme/ops-dataset",
        token="hf_test_token",
        dataset_dir=DEFAULT_DATASET_DIR,
        private=False,
        api=fake_api,
    )
    assert url == "https://huggingface.co/datasets/acme/ops-dataset"
    assert len(fake_api.created) == 1
    assert fake_api.created[0]["repo_type"] == "dataset"
    assert fake_api.created[0]["exist_ok"] is True
    assert len(fake_api.uploaded) == 1
    assert fake_api.uploaded[0]["repo_id"] == "acme/ops-dataset"
    assert fake_api.uploaded[0]["repo_type"] == "dataset"
    assert Path(str(fake_api.uploaded[0]["folder_path"])) == DEFAULT_DATASET_DIR


async def test_diagnostic_run_executes_read_tools_and_records_validated_traces(
    harness: HarnessTestClient,
) -> None:
    def _synthesize_from_tool_results(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        status_payload = json.loads(str(tool_msgs[0].content))
        kb_payload = json.loads(str(tool_msgs[1].content))
        assert status_payload["found"] is True
        assert status_payload["status"] == "outage"
        assert kb_payload["total_hits"] >= 1
        top_title = kb_payload["hits"][0]["title"]
        return ModelResponse(
            reasoning="Correlated payments-api outage telemetry with the latency rollback runbook.",
            content=(
                f"payments-api is in {status_payload['status']} "
                f"(p95={status_payload['latency_p95_ms']}ms, "
                f"error_rate={status_payload['error_rate_pct']}%). "
                f"Per runbook '{top_title}', roll back v4.18.2 immediately."
            ),
            usage=TokenUsage(input_tokens=110, output_tokens=45, total_tokens=155),
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning=(
                "Inspect live payments-api telemetry and consult the connection-pool runbook."
            ),
            content="",
            tool_calls=[
                ToolCallSpec(
                    id="call_status_1",
                    name="get_service_status",
                    args={"service_name": "payments-api"},
                ),
                ToolCallSpec(
                    id="call_kb_1",
                    name="search_knowledge_base",
                    args={"query": "payments-api connection pool latency", "limit": 3},
                ),
            ],
            usage=TokenUsage(input_tokens=80, output_tokens=30, total_tokens=110),
        ),
        _synthesize_from_tool_results,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={
            "objective": "Investigate elevated latency and errors on payments-api and check runbook"
        },
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run_resp = await harness.http.get(f"/api/v1/runs/{run_id}")
    assert run_resp.status_code == 200
    run = run_resp.json()
    assert run["status"] == "COMPLETED"
    assert run["step_count"] == 2
    assert run["usage"]["llm_calls"] == 2
    assert run["usage"]["tool_calls"] == 2
    assert run["usage"]["total_tokens"] == 265
    assert "payments-api is in outage" in run["final_response"]
    assert "4850.0ms" in run["final_response"]
    assert "Connection Pool Exhaustion" in run["final_response"]
    assert (
        run["latest_reasoning"]
        == "Correlated payments-api outage telemetry with the latency rollback runbook."
    )

    trace_resp = await harness.http.get(f"/api/v1/runs/{run_id}/trace")
    assert trace_resp.status_code == 200
    events = trace_resp.json()["events"]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert [e["event_type"] for e in events] == [
        "run_started",
        "llm_call",
        "tool_call",
        "tool_call",
        "llm_call",
        "run_completed",
    ]

    status_trace = events[2]
    assert status_trace["step"] == 1
    assert status_trace["tool_name"] == "get_service_status"
    assert status_trace["input_payload"] == {"service_name": "payments-api"}
    assert status_trace["output_payload"]["found"] is True
    assert status_trace["output_payload"]["status"] == "outage"
    assert status_trace["output_payload"]["latency_p95_ms"] == 4850.0
    assert status_trace["output_payload"]["error_rate_pct"] == 34.5
    assert status_trace["duration_ms"] >= 0

    kb_trace = events[3]
    assert kb_trace["step"] == 1
    assert kb_trace["tool_name"] == "search_knowledge_base"
    assert kb_trace["input_payload"] == {
        "query": "payments-api connection pool latency",
        "limit": 3,
    }
    assert kb_trace["output_payload"]["total_hits"] >= 1
    assert kb_trace["output_payload"]["hits"][0]["doc_id"] == "kb-rb-payments-api-latency"
    assert kb_trace["output_payload"]["hits"][0]["relevance_score"] > 0
    assert kb_trace["duration_ms"] >= 0


async def test_unknown_service_returns_structured_not_found_and_case_insensitive_lookup_works(
    harness: HarnessTestClient,
) -> None:
    def _respond_after_lookup(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        unknown_payload = json.loads(str(tool_msgs[0].content))
        known_payload = json.loads(str(tool_msgs[1].content))
        assert unknown_payload["found"] is False
        assert unknown_payload["status"] == "not_found"
        assert "payments-api" in unknown_payload["available_services"]
        assert known_payload["found"] is True
        assert known_payload["service_name"] == "payments-api"
        return ModelResponse(
            reasoning="Confirmed quantum-billing-v9 is unknown and verified payments-api status.",
            content="Service 'quantum-billing-v9' was not found; payments-api is in outage.",
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Check requested unknown service and verify case-insensitive lookup.",
            tool_calls=[
                ToolCallSpec(
                    id="call_unknown_1",
                    name="get_service_status",
                    args={"service_name": "quantum-billing-v9"},
                ),
                ToolCallSpec(
                    id="call_known_2",
                    name="get_service_status",
                    args={"service_name": "  Payments-API  "},
                ),
            ],
        ),
        _respond_after_lookup,
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Check status of quantum-billing-v9 and Payments-API"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert "quantum-billing-v9" in run["final_response"]

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_events) == 2
    assert tool_events[0]["output_payload"]["found"] is False
    assert tool_events[0]["output_payload"]["status"] == "not_found"
    assert "quantum-billing-v9" in tool_events[0]["output_payload"]["error"]
    assert "auth-service" in tool_events[0]["output_payload"]["available_services"]
    assert tool_events[1]["input_payload"] == {"service_name": "Payments-API"}
    assert tool_events[1]["output_payload"]["found"] is True
    assert tool_events[1]["output_payload"]["service_name"] == "payments-api"


async def test_search_knowledge_base_ranks_severity_policies_and_handles_no_matches(
    harness: HarnessTestClient,
) -> None:
    harness.model.queue_turns(
        ModelResponse(
            reasoning="Look up SEV1 escalation criteria and test an unmatched query.",
            tool_calls=[
                ToolCallSpec(
                    id="call_sev1",
                    name="search_knowledge_base",
                    args={"query": "SEV1 critical incident escalation", "limit": 5},
                ),
                ToolCallSpec(
                    id="call_empty",
                    name="search_knowledge_base",
                    args={"query": "zzzznonexistentkeywordxyz", "limit": 3},
                ),
            ],
        ),
        ModelResponse(
            reasoning="Retrieved SEV1 escalation policy and verified zero hits for unknown topic.",
            content="Per SEV1 policy, Tier-0 outages require immediate escalation and approval.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Summarize our SEV1 escalation policy"},
    )
    run_id = submit.json()["run_id"]
    await harness.drain_worker()

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    tool_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(tool_events) == 2

    sev1_out = tool_events[0]["output_payload"]
    assert sev1_out["total_hits"] >= 1
    assert sev1_out["hits"][0]["doc_id"] == "kb-policy-sev1"
    scores = [hit["relevance_score"] for hit in sev1_out["hits"]]
    assert scores == sorted(scores, reverse=True)

    empty_out = tool_events[1]["output_payload"]
    assert empty_out["total_hits"] == 0
    assert empty_out["hits"] == []


async def test_invalid_tool_inputs_and_unknown_tool_emit_validation_errors_and_recover(
    harness: HarnessTestClient,
) -> None:
    def _turn_two_after_errors(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 3
        for msg in tool_msgs:
            obs = json.loads(str(msg.content))
            assert obs["ok"] is False
            assert obs["error"]["code"] == "TOOL_VALIDATION_ERROR"
        return ModelResponse(
            reasoning="Retrying get_service_status with valid schema arguments.",
            tool_calls=[
                ToolCallSpec(
                    id="call_retry_valid",
                    name="get_service_status",
                    args={"service_name": "auth-service"},
                )
            ],
        )

    harness.model.queue_turns(
        ModelResponse(
            reasoning="Attempt tool calls with invalid arguments and an unknown tool.",
            tool_calls=[
                ToolCallSpec(
                    id="call_bad_extra",
                    name="get_service_status",
                    args={"service_name": "auth-service", "unexpected_flag": True},
                ),
                ToolCallSpec(
                    id="call_bad_blank",
                    name="search_knowledge_base",
                    args={"query": "   ", "limit": True},
                ),
                ToolCallSpec(
                    id="call_unknown_tool",
                    name="drop_database",
                    args={"target": "prod"},
                ),
            ],
        ),
        _turn_two_after_errors,
        ModelResponse(
            reasoning="Recovered from validation errors and verified auth-service is healthy.",
            content="auth-service is healthy with 42ms p95 latency.",
        ),
    )

    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Verify auth-service health"},
    )
    run_id = submit.json()["run_id"]
    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["step_count"] == 3
    assert run["usage"]["tool_calls"] == 4

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert len(error_events) == 3
    assert error_events[0]["tool_name"] == "get_service_status"
    assert error_events[0]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert error_events[0]["error"]["details"]["stage"] == "input"

    assert error_events[1]["tool_name"] == "search_knowledge_base"
    assert error_events[1]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert error_events[1]["error"]["details"]["stage"] == "input"

    assert error_events[2]["tool_name"] == "drop_database"
    assert error_events[2]["error"]["code"] == "TOOL_VALIDATION_ERROR"
    assert error_events[2]["error"]["details"]["stage"] == "lookup"

    success_events = [e for e in events if e["event_type"] == "tool_call"]
    assert len(success_events) == 1
    assert success_events[0]["tool_name"] == "get_service_status"
    assert success_events[0]["output_payload"]["status"] == "healthy"


async def test_malformed_tool_outputs_are_rejected_by_output_schema_validation(
    harness_factory: HarnessFactory,
) -> None:
    from ops_harness.domain.models import ServiceStatusRecord

    # Seed a corrupted service record (negative latency & unknown status) to test real
    # storage-sourced corruption alongside debug_faults malformed_output injection.
    storage = InMemoryStorageBundle()
    client = await harness_factory(storage=storage)
    await storage.upsert_services(
        [
            ServiceStatusRecord(
                service_name="corrupted-telemetry-svc",
                status="exploded",
                owner_team="chaos-team",
                latency_p95_ms=-125.0,
                error_rate_pct=150.0,
                uptime_24h_pct=99.0,
            )
        ]
    )

    def _summarize_validation_failures(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        for msg in tool_msgs:
            obs = json.loads(str(msg.content))
            assert obs["ok"] is False
            assert obs["error"]["code"] == "TOOL_VALIDATION_ERROR"
            assert obs["error"]["details"]["stage"] == "output"
        return ModelResponse(
            reasoning="Both tool outputs failed schema validation; reporting safely to operator.",
            content="Telemetry validation failed for requested sources; unable to trust raw data.",
        )

    client.model.queue_turns(
        ModelResponse(
            reasoning="Inspect corrupted-telemetry-svc and search runbooks.",
            tool_calls=[
                ToolCallSpec(
                    id="call_corrupt_svc",
                    name="get_service_status",
                    args={"service_name": "corrupted-telemetry-svc"},
                ),
                ToolCallSpec(
                    id="call_fault_kb",
                    name="search_knowledge_base",
                    args={"query": "payments-api"},
                ),
            ],
        ),
        _summarize_validation_failures,
    )

    submit = await client.http.post(
        "/api/v1/runs",
        json={
            "objective": "Inspect corrupted-telemetry-svc and payments-api runbook",
            "debug_faults": {
                "search_knowledge_base": {"mode": "malformed_output"},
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
    assert "Telemetry validation failed" in run["final_response"]

    events = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    error_events = [e for e in events if e["event_type"] == "tool_error"]
    assert len(error_events) == 2
    for err_evt in error_events:
        assert err_evt["error"]["code"] == "TOOL_VALIDATION_ERROR"
        assert err_evt["error"]["details"]["stage"] == "output"
        assert len(err_evt["error"]["details"]["validation_errors"]) >= 1


async def test_default_mock_adapter_runs_diagnostic_read_tools_without_queued_turns(
    harness: HarnessTestClient,
) -> None:
    submit = await harness.http.post(
        "/api/v1/runs",
        json={"objective": "Investigate high latency on payments-api"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await harness.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == "COMPLETED"

    run = (await harness.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run["status"] == "COMPLETED"
    assert run["usage"]["tool_calls"] == 2
    assert "payments-api" in run["final_response"]
    assert "outage" in run["final_response"].lower()

    events = (await harness.http.get(f"/api/v1/runs/{run_id}/trace")).json()["events"]
    called_tools = [e["tool_name"] for e in events if e["event_type"] == "tool_call"]
    assert called_tools == ["get_service_status", "search_knowledge_base"]


async def test_startup_seeding_is_idempotent_across_restarts(
    harness_factory: HarnessFactory,
) -> None:
    client = await harness_factory()
    first = client.container.last_seed_result
    assert first is not None
    assert first.source == "local"
    kb_before = len(await client.container.storage.list_knowledge_docs())
    svc_before = len(await client.container.storage.list_services())
    assert kb_before == first.knowledge_base_count
    assert svc_before == first.services_count

    # Simulate restart calling startup() again against same storage
    await client.container.startup()
    assert len(await client.container.storage.list_knowledge_docs()) == kb_before
    assert len(await client.container.storage.list_services()) == svc_before





