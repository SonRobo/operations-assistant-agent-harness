"""Postman collection replay, technical report, README, and env-var parity tests."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from dotenv import dotenv_values

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from tests.conftest import HarnessTestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
POSTMAN_COLLECTION_PATH = REPO_ROOT / "postman" / "operations_assistant.postman_collection.json"
POSTMAN_ENV_PATH = REPO_ROOT / "postman" / "local.postman_environment.json"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"
REPORT_PATH = REPO_ROOT / "docs" / "REPORT.md"
README_PATH = REPO_ROOT / "README.md"

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b")),
    ("google_oauth", re.compile(r"\bya29\.[0-9A-Za-z_-]{16,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b")),
    ("hf_real_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("private_key_block", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
)


def _assert_no_secrets(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for label, pattern in SECRET_PATTERNS:
        match = pattern.search(text)
        assert match is None, f"{path.relative_to(REPO_ROOT)} leaked {label}: {match.group(0)!r}"


def _iter_postman_requests(items: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Flatten nested Postman folder items into (breadcrumb_name, item) tuples."""
    flattened: list[tuple[str, dict[str, Any]]] = []

    def _walk(nodes: list[dict[str, Any]], prefix: str) -> None:
        for node in nodes:
            name = str(node.get("name", ""))
            full_name = f"{prefix} / {name}" if prefix else name
            if "item" in node and isinstance(node["item"], list):
                _walk(node["item"], full_name)
            elif "request" in node:
                flattened.append((full_name, node))

    _walk(items, "")
    return flattened


def _resolve_vars(template: str, variables: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        assert key in variables, f"Undefined Postman variable '{{{{{key}}}}}' in {template!r}"
        return variables[key]

    return re.sub(r"\{\{([^}]+)\}\}", _replace, template)


def _build_request_path(request_obj: dict[str, Any], variables: dict[str, str]) -> str:
    url = request_obj["url"]
    if isinstance(url, str):
        resolved = _resolve_vars(url, variables)
    else:
        raw = url.get("raw")
        if isinstance(raw, str) and raw:
            resolved = _resolve_vars(raw, variables)
        else:
            path_parts = [_resolve_vars(str(seg), variables) for seg in url.get("path", [])]
            resolved = "/" + "/".join(part.strip("/") for part in path_parts if part)
            enabled_params = [
                (
                    _resolve_vars(str(q["key"]), variables),
                    _resolve_vars(str(q.get("value", "")), variables),
                )
                for q in url.get("query", [])
                if not q.get("disabled", False)
            ]
            if enabled_params:
                resolved = f"{resolved}?{urlencode(enabled_params)}"

    base_url = variables.get("base_url", "").rstrip("/")
    if base_url and resolved.startswith(base_url):
        resolved = resolved[len(base_url) :]
    if not resolved.startswith("/"):
        resolved = "/" + resolved
    return resolved


def _extract_test_script(item: dict[str, Any]) -> str:
    lines: list[str] = []
    for event in item.get("event", []):
        if event.get("listen") == "test":
            script = event.get("script", {})
            exec_lines = script.get("exec", [])
            if isinstance(exec_lines, list):
                lines.extend(str(line) for line in exec_lines)
            elif isinstance(exec_lines, str):
                lines.append(exec_lines)
    return "\n".join(lines)


def _parse_expected_status_from_script(script_text: str) -> int | None:
    match = re.search(r"to\.have\.status\((\d{3})\)", script_text)
    if match:
        return int(match.group(1))
    return None


def test_postman_collection_and_environment_follow_v2_1_schema_and_cover_all_endpoints() -> None:
    assert POSTMAN_COLLECTION_PATH.is_file(), "Postman collection file must exist"
    assert POSTMAN_ENV_PATH.is_file(), "Postman environment file must exist"

    _assert_no_secrets(POSTMAN_COLLECTION_PATH)
    _assert_no_secrets(POSTMAN_ENV_PATH)

    collection = json.loads(POSTMAN_COLLECTION_PATH.read_text(encoding="utf-8"))
    env = json.loads(POSTMAN_ENV_PATH.read_text(encoding="utf-8"))

    # Postman Collection v2.1.0 contract
    info = collection.get("info", {})
    assert info.get("schema") == (
        "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
    )
    assert info.get("name"), "Collection info.name must be non-empty"

    top_folders = [folder.get("name", "") for folder in collection.get("item", [])]
    expected_prefixes = (
        "01 -",
        "02 -",
        "03 -",
        "04 -",
        "05 -",
        "06 -",
    )
    assert len(top_folders) >= 6
    for prefix in expected_prefixes:
        assert any(name.startswith(prefix) for name in top_folders), (
            f"Missing required Postman demo folder starting with {prefix!r}; got {top_folders}"
        )

    # Postman Environment contract
    assert env.get("_postman_variable_scope") == "environment"
    env_vars = {entry["key"]: entry["value"] for entry in env.get("values", [])}
    assert env_vars.get("base_url") == "http://localhost:8000"
    for required_var in ("run_id", "approval_id", "thread_id", "job_id", "incident_id"):
        assert required_var in env_vars, f"Environment missing variable {required_var!r}"

    # Every API route registered on the FastAPI app must be covered by at least one request
    app = create_app(
        settings=Settings(
            storage_backend="memory",
            llm_provider="mock",
            opik_enabled=False,
            seed_on_startup=False,
        )
    )
    registered_api_routes: set[tuple[str, str]] = set()
    for path, path_item in app.openapi().get("paths", {}).items():
        if isinstance(path, str) and path.startswith("/api/v1/"):
            for method_name in path_item:
                method_upper = str(method_name).upper()
                if method_upper in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                    registered_api_routes.add((method_upper, path))
    assert registered_api_routes, "Expected registered /api/v1/ routes from FastAPI OpenAPI schema"

    requests = _iter_postman_requests(collection["item"])
    assert len(requests) >= 20

    covered_routes: set[tuple[str, str]] = set()
    captures_run_id = False
    captures_approval_id = False
    for full_name, item in requests:
        req = item["request"]
        method = str(req["method"]).upper()
        script = _extract_test_script(item)
        assert script.strip(), f"Postman request {full_name!r} must include a test script"
        assert _parse_expected_status_from_script(script) in {200, 202}, (
            f"Postman request {full_name!r} test script must assert HTTP 200 or 202"
        )
        if "run_id" in script and "environment.set" in script:
            captures_run_id = True
        if "approval_id" in script and "environment.set" in script:
            captures_approval_id = True

        # Normalize {{run_id}} etc. back to FastAPI path templates for route coverage check
        raw_path = _build_request_path(
            req,
            {
                **env_vars,
                "run_id": "{run_id}",
                "approval_id": "{approval_id}",
                "incident_id": "{incident_id}",
            },
        )
        normalized_path = raw_path.split("?", 1)[0]
        covered_routes.add((method, normalized_path))

    assert captures_run_id, "Collection scripts must auto-save run_id"
    assert captures_approval_id, "Collection scripts must auto-save approval_id"

    missing_routes = registered_api_routes - covered_routes
    assert not missing_routes, (
        f"Postman collection does not cover all FastAPI routes: {sorted(missing_routes)}"
    )


async def test_postman_collection_replays_every_folder_end_to_end_against_live_app(
    harness_factory: Callable[..., Awaitable[HarnessTestClient]],
) -> None:
    """Replay every request in the Postman collection through HarnessTestClient (HTTP + Worker)."""
    collection = json.loads(POSTMAN_COLLECTION_PATH.read_text(encoding="utf-8"))
    env = json.loads(POSTMAN_ENV_PATH.read_text(encoding="utf-8"))

    # Use fast backoff in test replay so fault-injection demos execute quickly and deterministically
    harness = await harness_factory(
        settings=Settings(
            storage_backend="memory",
            llm_provider="mock",
            opik_enabled=False,
            seed_on_startup=True,
            tool_retry_base_delay_seconds=0.01,
        )
    )

    variables: dict[str, str] = {entry["key"]: str(entry["value"]) for entry in env["values"]}
    observed_outcomes: dict[str, dict[str, Any]] = {}

    async def _replay_request(
        breadcrumb: str,
        item: dict[str, Any],
        *,
        drain_after_post: bool = True,
    ) -> dict[str, Any]:
        req = item["request"]
        method = str(req["method"]).upper()
        path = _build_request_path(req, variables)
        script = _extract_test_script(item)
        expected_status = _parse_expected_status_from_script(script)
        assert expected_status is not None, f"Missing status assertion in {breadcrumb}"

        json_body: Any = None
        body_obj = req.get("body")
        if isinstance(body_obj, dict) and body_obj.get("mode") == "raw":
            raw_body = str(body_obj.get("raw", "")).strip()
            if raw_body:
                resolved_body = _resolve_vars(raw_body, variables)
                json_body = json.loads(resolved_body)

        resp = await harness.http.request(method, path, json=json_body)
        assert resp.status_code == expected_status, (
            f"{breadcrumb} ({method} {path}) expected HTTP {expected_status}, "
            f"got {resp.status_code}: {resp.text}"
        )
        content_type = resp.headers.get("content-type", "")
        if content_type.startswith("text/event-stream"):
            assert "event: run_status" in resp.text
            assert "event: stream_end" in resp.text
            payload: dict[str, Any] = {"_sse": resp.text}
            observed_outcomes[breadcrumb] = payload
            return payload

        payload = resp.json()

        # Mirror Postman test script variable capture
        if method == "POST" and path == "/api/v1/runs":
            variables["run_id"] = payload["run_id"]
            variables["thread_id"] = payload["thread_id"]
            variables["job_id"] = payload["job_id"]
            variables["approval_id"] = ""
        elif method == "POST" and path.endswith("/approval"):
            variables["approval_id"] = payload["approval_id"]
            variables["job_id"] = payload["job_id"]
        elif method == "POST" and path.endswith("/input"):
            variables["job_id"] = payload["job_id"]
        elif method == "GET" and payload.get("pending_approval_id"):
            variables["approval_id"] = str(payload["pending_approval_id"])
        elif method == "GET" and path.startswith("/api/v1/incidents") and payload.get("items"):
            variables["incident_id"] = str(payload["items"][0]["incident_id"])

        if drain_after_post and method == "POST" and expected_status == 202:
            await harness.drain_worker()

        observed_outcomes[breadcrumb] = payload
        return payload

    folders = collection["item"]
    assert len(folders) == 6

    # --- Folder 01: Health & Discovery ---
    for name, item in _iter_postman_requests([folders[0]]):
        payload = await _replay_request(name, item)
        if name.endswith("Health Check"):
            assert payload["status"] == "ok"
            assert payload["storage_connected"] is True

    # --- Folder 02: Diagnostic Happy Path & Trace ---
    f2_last_run: dict[str, Any] = {}
    f2_trace: dict[str, Any] = {}
    for name, item in _iter_postman_requests([folders[1]]):
        payload = await _replay_request(name, item)
        if "events" in payload:
            f2_trace = payload
        elif "final_response" in payload:
            f2_last_run = payload
    assert f2_last_run["status"] == "COMPLETED"
    assert f2_last_run["latest_reasoning"]
    assert "auth-service" in (f2_last_run["final_response"] or "")
    f2_event_types = {ev["event_type"] for ev in f2_trace["events"]}
    assert {"run_started", "llm_call", "tool_call", "run_completed"}.issubset(f2_event_types)

    # --- Folder 03: Incident Approval Gate (Approve / Reject / Edit) ---
    f3_subfolders = folders[2]["item"]
    assert len(f3_subfolders) == 3

    # 3A: Approve flow
    approve_run_id = ""
    approve_final: dict[str, Any] = {}
    approve_incidents: dict[str, Any] = {}
    approve_approvals: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f3_subfolders[0]]):
        payload = await _replay_request(name, item)
        if item["request"]["method"] == "POST" and item["request"]["url"]["raw"].endswith(
            "/api/v1/runs"
        ):
            approve_run_id = payload["run_id"]
        elif "items" in payload and "/incidents" in item["request"]["url"]["raw"]:
            approve_incidents = payload
        elif "items" in payload and "/approvals" in item["request"]["url"]["raw"]:
            approve_approvals = payload
        elif "final_response" in payload:
            approve_final = payload
    assert approve_final["status"] == "COMPLETED"
    assert approve_incidents["count"] == 1
    assert approve_incidents["items"][0]["run_id"] == approve_run_id
    assert approve_incidents["items"][0]["severity"] == "SEV1"
    assert approve_approvals["count"] == 1
    assert approve_approvals["items"][0]["status"] == "APPROVED"

    # 3B: Reject flow
    reject_run_id = ""
    reject_final: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f3_subfolders[1]]):
        payload = await _replay_request(name, item)
        if item["request"]["method"] == "POST" and item["request"]["url"]["raw"].endswith(
            "/api/v1/runs"
        ):
            reject_run_id = payload["run_id"]
        elif "final_response" in payload:
            reject_final = payload
    assert reject_final["status"] == "COMPLETED"
    assert "rejected" in (reject_final["final_response"] or "").lower()
    reject_inc_resp = await harness.http.get(f"/api/v1/incidents?run_id={reject_run_id}")
    assert reject_inc_resp.status_code == 200
    assert reject_inc_resp.json()["count"] == 0

    # 3C: Edit flow
    edit_final: dict[str, Any] = {}
    edit_incidents: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f3_subfolders[2]]):
        payload = await _replay_request(name, item)
        if "items" in payload and "/incidents" in item["request"]["url"]["raw"]:
            edit_incidents = payload
        elif "final_response" in payload:
            edit_final = payload
    assert edit_final["status"] == "COMPLETED"
    assert edit_incidents["count"] == 1
    assert edit_incidents["items"][0]["severity"] == "SEV2"
    assert "OOMKilled" in edit_incidents["items"][0]["title"]

    # --- Folder 04: Ask-Back Clarification & Multi-Turn Follow-Up ---
    f4_seen_waiting_input = False
    f4_thread_ids: set[str] = set()
    f4_final: dict[str, Any] = {}
    f4_trace: dict[str, Any] = {}
    for name, item in _iter_postman_requests([folders[3]]):
        payload = await _replay_request(name, item)
        if "thread_id" in payload:
            f4_thread_ids.add(payload["thread_id"])
        if payload.get("status") == "WAITING_INPUT":
            f4_seen_waiting_input = True
            assert payload["pending_question"] is not None
            assert payload["pending_question"]["question"]
        if "events" in payload:
            f4_trace = payload
        elif "final_response" in payload:
            f4_final = payload
    assert f4_seen_waiting_input is True
    assert len(f4_thread_ids) == 1, "Follow-up turn must stay on the same thread_id"
    assert f4_final["status"] == "COMPLETED"
    assert "payments-api" in (f4_final["final_response"] or "")
    f4_events = [ev["event_type"] for ev in f4_trace["events"]]
    assert "input_requested" in f4_events
    assert f4_events.count("input_received") >= 2

    # --- Folder 05: Fault Injection & Resilience Demos ---
    f5_subfolders = folders[4]["item"]
    assert len(f5_subfolders) == 4
    fault_traces: list[list[dict[str, Any]]] = []
    for sub in f5_subfolders:
        sub_run: dict[str, Any] = {}
        sub_trace: list[dict[str, Any]] = []
        for name, item in _iter_postman_requests([sub]):
            payload = await _replay_request(name, item)
            if "events" in payload:
                sub_trace = payload["events"]
            elif "final_response" in payload:
                sub_run = payload
        assert sub_run["status"] == "COMPLETED", f"Fault demo {sub['name']} should recover/complete"
        fault_traces.append(sub_trace)

    # 5A transient_error: retried and recovered via tool_call
    assert any(ev["event_type"] == "tool_retry" for ev in fault_traces[0])
    assert any(
        ev["event_type"] == "tool_call" and ev.get("tool_name") == "get_service_status"
        for ev in fault_traces[0]
    )
    # 5B timeout: retried then recorded tool_error
    assert any(ev["event_type"] == "tool_retry" for ev in fault_traces[1])
    assert any(
        ev["event_type"] == "tool_error"
        and ev.get("error", {}).get("code") == "TOOL_EXECUTION_ERROR"
        for ev in fault_traces[1]
    )
    # 5C permanent_error: zero retries, immediate tool_error
    assert not any(ev["event_type"] == "tool_retry" for ev in fault_traces[2])
    assert any(
        ev["event_type"] == "tool_error"
        and ev.get("error", {}).get("code") == "TOOL_EXECUTION_ERROR"
        for ev in fault_traces[2]
    )
    # 5D malformed_output: strict Pydantic output validation failure
    assert any(
        ev["event_type"] == "tool_error"
        and ev.get("error", {}).get("code") == "TOOL_VALIDATION_ERROR"
        for ev in fault_traces[3]
    )

    # --- Folder 06: Execution Limits & Cancellation ---
    f6_subfolders = folders[5]["item"]
    assert len(f6_subfolders) == 3

    # 6A: max_steps
    max_steps_run: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f6_subfolders[0]]):
        payload = await _replay_request(name, item)
        if "final_response" in payload:
            max_steps_run = payload
    assert max_steps_run["status"] == "MAX_STEPS_EXCEEDED"
    assert max_steps_run["error"]["code"] == "MAX_STEPS_EXCEEDED"

    # 6B: max_duration_seconds
    duration_run: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f6_subfolders[1]]):
        payload = await _replay_request(name, item)
        if "final_response" in payload:
            duration_run = payload
    assert duration_run["status"] == "TIMED_OUT"
    assert duration_run["error"]["code"] == "TIMED_OUT"

    # 6C: Cancellation
    cancel_response: dict[str, Any] = {}
    cancel_final: dict[str, Any] = {}
    for name, item in _iter_postman_requests([f6_subfolders[2]]):
        payload = await _replay_request(name, item)
        if "cancelled_approvals" in payload:
            cancel_response = payload
        elif "final_response" in payload:
            cancel_final = payload
    assert cancel_response["status"] == "CANCELLED"
    assert cancel_response["cancelled_approvals"] == 1
    assert cancel_final["status"] == "CANCELLED"


def _assert_relative_markdown_links_exist(md_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    # Strip fenced code blocks before checking links
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", stripped):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        file_part = target.split("#", 1)[0]
        if not file_part:
            continue
        resolved = (md_path.parent / file_part).resolve()
        assert resolved.exists(), (
            f"Broken relative link {target!r} in {md_path.relative_to(REPO_ROOT)} "
            f"(resolved to {resolved})"
        )


def test_technical_report_covers_architecture_stategraph_erd_env_vars_and_limitations() -> None:
    assert REPORT_PATH.is_file(), "docs/REPORT.md must exist"
    _assert_no_secrets(REPORT_PATH)
    _assert_no_secrets(ENV_EXAMPLE_PATH)
    _assert_relative_markdown_links_exist(REPORT_PATH)

    report = REPORT_PATH.read_text(encoding="utf-8")

    # Every Settings environment variable must be documented in BOTH .env.example and docs/REPORT.md
    expected_env_vars = {field.upper() for field in Settings.model_fields}
    env_example_keys = {key.upper() for key in dotenv_values(ENV_EXAMPLE_PATH)}
    missing_in_env_example = expected_env_vars - env_example_keys
    assert not missing_in_env_example, (
        f".env.example missing Settings vars: {sorted(missing_in_env_example)}"
    )

    missing_in_report = {var for var in expected_env_vars if var not in report}
    assert not missing_in_report, (
        f"docs/REPORT.md missing Settings env vars: {sorted(missing_in_report)}"
    )

    # Required Mermaid diagrams
    mermaid_blocks = re.findall(r"```mermaid\s*(.*?)```", report, flags=re.DOTALL)
    assert len(mermaid_blocks) >= 4, "docs/REPORT.md must include at least 4 Mermaid diagrams"
    combined_mermaid = "\n".join(mermaid_blocks)
    assert "flowchart LR" in combined_mermaid, "Missing system topology flowchart LR diagram"
    assert (
        "flowchart TD" in combined_mermaid or "stateDiagram-v2" in combined_mermaid
    ), "Missing LangGraph state machine diagram"
    assert "erDiagram" in combined_mermaid, "Missing MongoDB erDiagram"
    assert "sequenceDiagram" in combined_mermaid, "Missing async HITL sequenceDiagram"

    # Every actual LangGraph node in HarnessOrchestrator must be documented accurately
    for node_name in (
        "check_limits",
        "call_llm",
        "recover_malformed",
        "execute_read_tools",
        "ask_user_gate",
        "approval_and_incident_gate",
    ):
        assert node_name in report, f"docs/REPORT.md missing LangGraph node {node_name!r}"

    # Rationale for explicit StateGraph over deepagents
    assert "StateGraph" in report
    assert "deepagents" in report

    # Every actual MongoDB collection + key integrity concepts
    for collection_name in (
        "runs",
        "jobs",
        "execution_traces",
        "trace_counters",
        "approvals",
        "incidents",
        "knowledge_base",
        "services",
        "checkpoints",
        "checkpoint_writes",
        "idempotency_key",
        "lease_expires_at",
    ):
        assert collection_name in report, (
            f"docs/REPORT.md missing MongoDB collection/concept {collection_name!r}"
        )

    # Required sections & deliverables coverage
    lowered = report.lower()
    for required_term in (
        "technology stack",
        "environment variables",
        "limitations",
        "future improvements",
        "chatanthropicvertex",
        "opik",
        "huggingface",
        "debug_faults",
    ):
        assert required_term in lowered, f"docs/REPORT.md missing section/topic {required_term!r}"


def test_readme_covers_setup_docker_local_tests_postman_opik_and_hf_without_secrets() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    _assert_no_secrets(README_PATH)
    _assert_relative_markdown_links_exist(README_PATH)

    readme = README_PATH.read_text(encoding="utf-8")

    # Key deliverable links and exact verified commands/modules
    required_snippets = (
        "docs/REPORT.md",
        "postman/operations_assistant.postman_collection.json",
        "postman/local.postman_environment.json",
        "dataset/README.md",
        ".env.example",
        "LLM_PROVIDER=mock",
        "LLM_PROVIDER=openai",
        "LLM_PROVIDER=anthropic_vertex",
        "docker compose up --build",
        "uv run python -m ops_harness.api.main",
        "uv run python -m ops_harness.worker.main",
        "uv run python scripts/seed_db.py",
        "uv run pytest",
        "-m integration",
        "uv run ruff check .",
        "uv run mypy src",
        "OPIK_ENABLED",
        "OPIK_URL_OVERRIDE",
        "scripts/publish_hf_dataset.py",
        "HF_DATASET_REPO",
    )
    for snippet in required_snippets:
        assert snippet in readme, f"README.md is missing required reference/command: {snippet!r}"

    # Verify documented scripts and module entrypoints actually exist on disk
    for rel_path in (
        "scripts/seed_db.py",
        "scripts/publish_hf_dataset.py",
        "src/ops_harness/api/main.py",
        "src/ops_harness/worker/main.py",
        "docker-compose.yml",
        ".env.example",
    ):
        assert (REPO_ROOT / rel_path).is_file(), f"Documented file missing: {rel_path}"


