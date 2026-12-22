"""Container contracts, MongoDB storage hardening, and live MongoDB integration tests."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
import yaml
from dotenv import dotenv_values
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pymongo import AsyncMongoClient
from pymongo.errors import DuplicateKeyError

from ops_harness.api.app import create_app
from ops_harness.config import Settings
from ops_harness.domain.enums import ApprovalStatus, JobStatus, RunStatus, Severity
from ops_harness.domain.models import ApprovalRecord, IncidentRecord, utc_now
from ops_harness.llm.base import ModelResponse, TokenUsage, ToolCallSpec
from ops_harness.llm.scripted import ScriptedModelAdapter
from ops_harness.runtime import AppContainer, build_container
from ops_harness.storage.mongo import MongoStorageBundle
from ops_harness.tools.incident_tool import CREATE_INCIDENT_TOOL_NAME
from ops_harness.tools.registry import ToolExecutionContext
from ops_harness.worker.runner import Worker
from tests.conftest import HarnessTestClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_env_example_documents_all_settings_fields_safely_and_gitignore_protects_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_example_path = REPO_ROOT / ".env.example"
    assert env_example_path.is_file(), ".env.example must exist at repo root"

    raw_text = env_example_path.read_text(encoding="utf-8")
    parsed = dotenv_values(env_example_path)
    parsed_upper = {key.upper() for key in parsed}

    expected_env_vars = {field_name.upper() for field_name in Settings.model_fields}
    missing = expected_env_vars - parsed_upper
    assert not missing, f".env.example is missing Settings env vars: {sorted(missing)}"

    # Clear any host shell overrides so Settings reads strictly from .env.example
    for env_key in expected_env_vars:
        monkeypatch.delenv(env_key, raising=False)

    loaded = Settings(_env_file=env_example_path)  # type: ignore[call-arg]
    assert loaded.storage_backend == "mongo"
    assert loaded.llm_provider == "mock"
    assert loaded.opik_enabled is False
    assert loaded.seed_on_startup is True

    # Secret hygiene: no real tokens or API keys in .env.example
    secret_prefixes = ("sk-ant-", "sk-proj-", "hf_", "AIza", "ya29.", "ghp_", "xoxb-")
    for key, value in parsed.items():
        if not value:
            continue
        for prefix in secret_prefixes:
            assert not value.startswith(prefix), (
                f".env.example contains a suspicious secret-like value for {key}"
            )
    assert "BEGIN PRIVATE KEY" not in raw_text

    # .gitignore must ignore .env and .env.* while allowing .env.example
    for ignored_name in (".env", ".env.local", ".env.production", ".venv/", ".worktrees/"):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", ignored_name],
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, f".gitignore must ignore {ignored_name}"

    proc_example = subprocess.run(
        ["git", "check-ignore", "-q", ".env.example"],
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc_example.returncode != 0, ".gitignore must NOT ignore .env.example"


def test_dockerfile_dockerignore_and_compose_stack_contracts() -> None:
    dockerfile_path = REPO_ROOT / "Dockerfile"
    dockerignore_path = REPO_ROOT / ".dockerignore"
    compose_path = REPO_ROOT / "docker-compose.yml"

    assert dockerfile_path.is_file(), "Dockerfile must exist at repo root"
    assert dockerignore_path.is_file(), ".dockerignore must exist at repo root"
    assert compose_path.is_file(), "docker-compose.yml must exist at repo root"

    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    assert "python:3.12" in dockerfile_text
    assert "uv" in dockerfile_text
    assert "ghcr.io/astral-sh/uv:latest" not in dockerfile_text, (
        "Dockerfile must pin the uv image tag instead of :latest"
    )
    assert "pyproject.toml" in dockerfile_text and "uv.lock" in dockerfile_text
    assert "src" in dockerfile_text
    assert "dataset" in dockerfile_text
    assert "scripts" in dockerfile_text
    assert "ops_harness.api.main" in dockerfile_text

    dockerignore_lines = {
        line.strip()
        for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_pattern in (".git", ".venv", ".env", "infra"):
        assert required_pattern in dockerignore_lines, (
            f".dockerignore must exclude {required_pattern}"
        )

    compose_raw = compose_path.read_text(encoding="utf-8")
    compose_data: dict[str, Any] = yaml.safe_load(compose_raw)
    services = compose_data["services"]

    expected_core_services = {"mongo", "api", "worker", "frontend"}
    expected_opik_services = {
        "opik-mysql",
        "opik-redis",
        "opik-zookeeper",
        "opik-clickhouse-init",
        "opik-clickhouse",
        "opik-minio-init",
        "opik-minio",
        "opik-mc",
        "opik-backend",
        "opik-frontend",
    }
    assert set(services.keys()) == expected_core_services | expected_opik_services

    # Portable named volumes only (no ~/opik host bind mounts) and no pull_policy: always
    assert "~/opik" not in compose_raw
    for svc_name, svc_cfg in services.items():
        assert svc_cfg.get("pull_policy") != "always", (
            f"Service {svc_name} must not set pull_policy: always"
        )

    declared_volumes = set((compose_data.get("volumes") or {}).keys())
    for required_vol in (
        "mongo_data",
        "opik_mysql_data",
        "opik_redis_data",
        "opik_zookeeper_data",
        "opik_clickhouse_config",
        "opik_clickhouse_data",
        "opik_clickhouse_logs",
        "opik_minio_data",
    ):
        assert required_vol in declared_volumes, (
            f"docker-compose.yml must declare named volume {required_vol}"
        )

    # MongoDB service contract
    mongo = services["mongo"]
    assert str(mongo["image"]).startswith("mongo:7")
    assert any("27017" in str(port) for port in mongo.get("ports", []))
    assert mongo.get("volumes"), "mongo service must mount a persistent volume"
    assert any(
        "/data/db" in str(vol) for vol in mongo["volumes"]
    ), "mongo volume must persist /data/db"
    mongo_hc_test = " ".join(str(part) for part in mongo["healthcheck"]["test"])
    assert "mongosh" in mongo_hc_test and "ping" in mongo_hc_test

    # API service contract (wired to bundled Opik without blocking startup on Opik)
    api = services["api"]
    assert set(api["depends_on"].keys()) == {"mongo"}
    assert api["depends_on"]["mongo"]["condition"] == "service_healthy"
    assert any("8000" in str(port) for port in api.get("ports", []))
    api_env = api.get("environment", {})
    assert "mongodb://mongo:27017" in str(api_env.get("MONGODB_URI", ""))
    assert "OPENAI_API_KEY" in api_env
    assert "OPENAI_MODEL" in api_env
    assert "OPENAI_BASE_URL" in api_env
    assert "DOCKER_OPIK_ENABLED:-true" in str(api_env.get("OPIK_ENABLED", ""))
    assert (
        str(api_env.get("OPIK_URL_OVERRIDE", ""))
        == "${DOCKER_OPIK_URL_OVERRIDE-http://opik-frontend:5173/api}"
    )
    assert "ops-assistant-harness" in str(api_env.get("OPIK_PROJECT_NAME", ""))
    api_hc_test = " ".join(str(part) for part in api["healthcheck"]["test"])
    assert "/api/v1/health" in api_hc_test

    # Worker service contract (wired to bundled Opik without blocking startup on Opik)
    worker = services["worker"]
    assert set(worker["depends_on"].keys()) == {"mongo"}
    assert worker["depends_on"]["mongo"]["condition"] == "service_healthy"
    assert api.get("image") and worker.get("image") == api.get("image"), (
        "api and worker should share a single named image tag so compose builds once"
    )
    worker_cmd = (
        " ".join(worker["command"])
        if isinstance(worker.get("command"), list)
        else str(worker.get("command", ""))
    )
    assert "ops_harness.worker.main" in worker_cmd
    worker_env = worker.get("environment", {})
    assert "mongodb://mongo:27017" in str(worker_env.get("MONGODB_URI", ""))
    assert "OPENAI_API_KEY" in worker_env
    assert "OPENAI_MODEL" in worker_env
    assert "OPENAI_BASE_URL" in worker_env
    assert "DOCKER_OPIK_ENABLED:-true" in str(worker_env.get("OPIK_ENABLED", ""))
    assert (
        str(worker_env.get("OPIK_URL_OVERRIDE", ""))
        == "${DOCKER_OPIK_URL_OVERRIDE-http://opik-frontend:5173/api}"
    )

    # Frontend service contract
    frontend = services["frontend"]
    assert frontend.get("image") == "ops-assistant-frontend:local"
    assert frontend["depends_on"]["api"]["condition"] == "service_healthy"
    assert any("3000" in str(port) for port in frontend.get("ports", []))
    frontend_dockerfile = REPO_ROOT / "frontend" / "Dockerfile"
    frontend_nginx = REPO_ROOT / "frontend" / "nginx.conf"
    assert frontend_dockerfile.is_file(), "frontend/Dockerfile must exist"
    assert frontend_nginx.is_file(), "frontend/nginx.conf must exist"
    nginx_text = frontend_nginx.read_text(encoding="utf-8")
    assert "proxy_buffering off" in nginx_text
    assert "http://api:8000/api/" in nginx_text

    # Bundled self-hosted Opik stack contracts
    opik_mysql = services["opik-mysql"]
    assert str(opik_mysql["image"]).startswith("mysql:8.4")
    assert "healthcheck" in opik_mysql

    opik_redis = services["opik-redis"]
    assert str(opik_redis["image"]).startswith("redis:7.2")
    assert "--requirepass opik" in str(opik_redis.get("command", ""))
    assert "healthcheck" in opik_redis

    opik_zk = services["opik-zookeeper"]
    assert str(opik_zk["image"]).startswith("zookeeper:3.9")
    assert "-Xmx256m" in str(opik_zk.get("environment", {}).get("JVMFLAGS", ""))
    assert "healthcheck" in opik_zk

    opik_ch = services["opik-clickhouse"]
    assert str(opik_ch["image"]).startswith("clickhouse/clickhouse-server:26")
    assert opik_ch["depends_on"]["opik-zookeeper"]["condition"] == "service_healthy"
    assert opik_ch["depends_on"]["opik-clickhouse-init"]["condition"] == (
        "service_completed_successfully"
    )
    assert "healthcheck" in opik_ch

    opik_minio = services["opik-minio"]
    assert "image-minio" in str(opik_minio["image"])
    assert opik_minio["depends_on"]["opik-minio-init"]["condition"] == (
        "service_completed_successfully"
    )
    assert "healthcheck" in opik_minio

    opik_backend = services["opik-backend"]
    assert "ghcr.io/comet-ml/opik/opik-backend:" in str(opik_backend["image"])
    backend_env = opik_backend.get("environment", {})
    assert "opik-mysql:3306" in str(backend_env.get("STATE_DB_URL", ""))
    assert backend_env.get("ANALYTICS_DB_HOST") == "opik-clickhouse"
    assert "opik-clickhouse:8123" in str(backend_env.get("ANALYTICS_DB_MIGRATIONS_URL", ""))
    assert "opik-redis:6379" in str(backend_env.get("REDIS_URL", ""))
    assert backend_env.get("S3_URL") == "http://opik-minio:9000"
    assert str(backend_env.get("TOGGLE_OPIK_AI_ENABLED")).lower() == "false"
    assert str(backend_env.get("TOGGLE_WELCOME_WIZARD_ENABLED")).lower() == "false"
    assert "-Xmx1024m" in str(backend_env.get("JAVA_OPTS", ""))
    backend_hc = " ".join(str(part) for part in opik_backend["healthcheck"]["test"])
    assert "/health-check" in backend_hc
    for dep in ("opik-mysql", "opik-clickhouse", "opik-redis", "opik-minio"):
        assert opik_backend["depends_on"][dep]["condition"] == "service_healthy"

    opik_frontend = services["opik-frontend"]
    assert "ghcr.io/comet-ml/opik/opik-frontend:" in str(opik_frontend["image"])
    assert any("5173" in str(port) for port in opik_frontend.get("ports", []))
    assert opik_frontend["depends_on"]["opik-backend"]["condition"] == "service_healthy"
    frontend_hc = " ".join(str(part) for part in opik_frontend["healthcheck"]["test"])
    assert "/health" in frontend_hc

    # Vendored infra/opik config files exist and are valid
    opik_dir = REPO_ROOT / "infra" / "opik"
    ch_additional = opik_dir / "clickhouse_config" / "additional_config.xml"
    ch_mem = opik_dir / "clickhouse_config" / "memory_limits.xml"
    ch_dist = opik_dir / "clickhouse_config" / "users.d" / "distributed_insert_queue.xml"
    ch_time = opik_dir / "clickhouse_config" / "users.d" / "enable_time_type.xml"
    opik_nginx = opik_dir / "nginx_default_local.conf"

    for cfg_path in (ch_additional, ch_mem, ch_dist, ch_time, opik_nginx):
        assert cfg_path.is_file(), f"Missing vendored Opik config: {cfg_path}"

    additional_root = ET.fromstring(ch_additional.read_text(encoding="utf-8"))
    zk_host = additional_root.find("./zookeeper/node/host")
    assert zk_host is not None and zk_host.text == "opik-zookeeper"
    replica_host = additional_root.find("./remote_servers/cluster/shard/replica/host")
    assert replica_host is not None and replica_host.text == "opik-clickhouse"

    mem_root = ET.fromstring(ch_mem.read_text(encoding="utf-8"))
    ratio_el = mem_root.find("./max_server_memory_usage_to_ram_ratio")
    assert ratio_el is not None and ratio_el.text is not None
    assert 0.1 <= float(ratio_el.text) <= 0.5

    ET.fromstring(ch_dist.read_text(encoding="utf-8"))
    ET.fromstring(ch_time.read_text(encoding="utf-8"))

    opik_nginx_text = opik_nginx.read_text(encoding="utf-8")
    assert "server opik-backend:8080 resolve;" in opik_nginx_text
    assert "server backend:8080 resolve;" not in opik_nginx_text

    # If docker CLI is available, verify `docker compose config` validates cleanly
    if shutil.which("docker") is not None:
        proc = subprocess.run(
            ["docker", "compose", "config", "--quiet"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"docker compose config failed: {proc.stderr}"


async def test_mongo_storage_ensure_indexes_and_timeout_defaults() -> None:
    from pymongo import ASCENDING, DESCENDING, TEXT

    from ops_harness.storage.mongo import MongoStorageBundle

    recorded: dict[str, list[tuple[list[tuple[str, Any]], dict[str, Any]]]] = {}

    class _RecordingCollection:
        def __init__(self, name: str) -> None:
            self._name = name
            recorded[name] = []

        async def create_index(
            self,
            keys: list[tuple[str, Any]],
            **kwargs: Any,
        ) -> str:
            recorded[self._name].append((list(keys), dict(kwargs)))
            return f"{self._name}_idx_{len(recorded[self._name])}"

    bundle = object.__new__(MongoStorageBundle)
    bundle._db = {  # type: ignore[assignment]
        name: _RecordingCollection(name)
        for name in (
            "runs",
            "jobs",
            "execution_traces",
            "approvals",
            "incidents",
            "knowledge_base",
            "services",
        )
    }

    await bundle.ensure_indexes()

    assert ([("status", ASCENDING), ("created_at", DESCENDING)], {}) in recorded["runs"]
    assert ([("thread_id", ASCENDING)], {}) in recorded["runs"]
    assert (
        [("status", ASCENDING), ("lease_expires_at", ASCENDING), ("created_at", ASCENDING)],
        {},
    ) in recorded["jobs"]
    assert ([("run_id", ASCENDING)], {}) in recorded["jobs"]
    assert ([("run_id", ASCENDING), ("seq", ASCENDING)], {"unique": True}) in recorded[
        "execution_traces"
    ]
    assert ([("idempotency_key", ASCENDING)], {"unique": True}) in recorded["approvals"]
    assert ([("idempotency_key", ASCENDING)], {"unique": True}) in recorded["incidents"]
    assert ([("service_name", ASCENDING)], {"unique": True}) in recorded["services"]

    kb_indexes = recorded["knowledge_base"]
    assert len(kb_indexes) == 1
    kb_keys, kb_opts = kb_indexes[0]
    assert kb_keys == [
        ("title", TEXT),
        ("tags", TEXT),
        ("service", TEXT),
        ("category", TEXT),
        ("content", TEXT),
    ]
    assert kb_opts.get("name") == "kb_text_search"

    # Default client timeout is bounded (5s) while honoring explicit URI overrides
    default_bundle = MongoStorageBundle(uri="mongodb://127.0.0.1:27017", db_name="ops_test")
    override_bundle = MongoStorageBundle(
        uri="mongodb://127.0.0.1:27017/?serverSelectionTimeoutMS=1234",
        db_name="ops_test",
    )
    try:
        assert default_bundle._client.options.server_selection_timeout == 5.0
        assert override_bundle._client.options.server_selection_timeout == 1.234
    finally:
        await default_bundle.close()
        await override_bundle.close()


async def test_mongo_storage_serializes_nested_models_and_recovers_concurrent_upserts() -> None:
    from datetime import UTC, datetime

    import bson
    from pymongo.errors import DuplicateKeyError

    from ops_harness.domain.enums import FaultMode, RunStatus
    from ops_harness.domain.models import (
        FaultRule,
        KnowledgeBaseDoc,
        RunConfig,
        RunRecord,
        ServiceStatusRecord,
    )
    from ops_harness.storage.mongo import MongoStorageBundle

    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    captured_sets: list[dict[str, Any]] = []

    class _FakeRunsCollection:
        async def find_one_and_update(
            self,
            filter_doc: dict[str, Any],
            update_doc: dict[str, Any],
            *,
            return_document: Any,
        ) -> dict[str, Any]:
            del filter_doc, return_document
            set_payload = update_doc["$set"]
            # Must be strictly BSON-encodable with plain string enums and preserved datetime
            encoded = bson.encode(set_payload)
            assert encoded
            captured_sets.append(set_payload)
            run = RunRecord(
                run_id="run_ser_1",
                objective="test",
                status=RunStatus.RUNNING,
                config=RunConfig(
                    max_steps=5,
                    max_duration_seconds=30.0,
                    tool_timeout_seconds=5.0,
                ),
            )
            doc = run.model_dump(mode="python")
            doc["_id"] = run.run_id
            return doc

    class _RacingUpsertCollection:
        def __init__(self) -> None:
            self.attempts = 0

        async def replace_one(
            self,
            filter_doc: dict[str, Any],
            replacement: dict[str, Any],
            *,
            upsert: bool = False,
        ) -> None:
            del filter_doc, upsert
            bson.encode(replacement)
            self.attempts += 1
            if self.attempts == 1:
                raise DuplicateKeyError("E11000 concurrent upsert race")

    class _RacingCounterCollection:
        def __init__(self) -> None:
            self.attempts = 0

        async def find_one_and_update(
            self,
            filter_doc: dict[str, Any],
            update_doc: dict[str, Any],
            *,
            upsert: bool = False,
            return_document: Any = None,
        ) -> dict[str, Any]:
            del filter_doc, update_doc, upsert, return_document
            self.attempts += 1
            if self.attempts == 1:
                raise DuplicateKeyError("E11000 concurrent counter upsert race")
            return {"_id": "run_ser_1", "seq": 1}

    kb_col = _RacingUpsertCollection()
    svc_col = _RacingUpsertCollection()
    counter_col = _RacingCounterCollection()

    bundle = object.__new__(MongoStorageBundle)
    bundle._db = {  # type: ignore[assignment]
        "runs": _FakeRunsCollection(),
        "knowledge_base": kb_col,
        "services": svc_col,
        "trace_counters": counter_col,
    }

    updated = await bundle.update_run(
        "run_ser_1",
        status=RunStatus.RUNNING,
        debug_faults={"get_service_status": FaultRule(mode=FaultMode.TIMEOUT, delay_seconds=0.1)},
        updated_at=now,
    )
    assert updated is not None
    assert len(captured_sets) == 1
    assert type(captured_sets[0]["status"]) is str
    assert captured_sets[0]["status"] == "RUNNING"
    assert isinstance(captured_sets[0]["debug_faults"]["get_service_status"], dict)
    assert type(captured_sets[0]["debug_faults"]["get_service_status"]["mode"]) is str
    assert captured_sets[0]["updated_at"] == now

    # Concurrent DuplicateKeyError on first upsert must retry once cleanly
    kb_count = await bundle.upsert_knowledge_docs(
        [
            KnowledgeBaseDoc(
                doc_id="kb_race_1",
                title="Race test",
                category="runbook",
                content="Check connection pool",
            )
        ]
    )
    assert kb_count == 1
    assert kb_col.attempts == 2

    svc_count = await bundle.upsert_services(
        [
            ServiceStatusRecord(
                service_name="payments-api",
                status="healthy",
                owner_team="payments",
                latency_p95_ms=25.0,
                error_rate_pct=0.05,
                uptime_24h_pct=99.99,
            )
        ]
    )
    assert svc_count == 1
    assert svc_col.attempts == 2

    seq = await bundle.next_trace_seq("run_ser_1")
    assert seq == 1
    assert counter_col.attempts == 2


async def test_checkpointer_cleanup_on_init_error_and_app_lifespan_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops_harness.api.app import create_app
    from ops_harness.storage import checkpointer as cp_mod

    closed_clients: list[bool] = []

    class _FakeSyncClient:
        def __init__(self, uri: str, **kwargs: Any) -> None:
            self.uri = uri
            self.kwargs = kwargs

        def close(self) -> None:
            closed_clients.append(True)

    class _FailingMongoDBSaver:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            raise RuntimeError("MongoDB unavailable during checkpointer init")

    monkeypatch.setattr(cp_mod, "MongoClient", _FakeSyncClient)
    import langgraph.checkpoint.mongodb as lg_mongo

    monkeypatch.setattr(lg_mongo, "MongoDBSaver", _FailingMongoDBSaver)

    # build_checkpointer MUST be lazy and not connect synchronously
    handle = cp_mod.build_checkpointer(
        Settings(storage_backend="mongo", mongodb_uri="mongodb://127.0.0.1:27017")
    )
    assert closed_clients == []

    # Initializing during startup/ensure_indexes propagates the error and closes sync MongoClient
    with pytest.raises(RuntimeError, match="MongoDB unavailable"):
        await handle.ensure_indexes()
    assert closed_clients == [True], "sync MongoClient must be closed if MongoDBSaver init fails"

    # create_app(settings=...) with unreachable MongoDB starts degraded and serves 503 /health
    unreachable_settings = Settings(
        storage_backend="mongo",
        mongodb_uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=50&connectTimeoutMS=50",
        mongodb_db_name="ops_unreachable_test",
        llm_provider="mock",
        opik_enabled=False,
        seed_on_startup=True,
        _env_file=None,  # type: ignore[call-arg]
    )
    degraded_app = create_app(settings=unreachable_settings)
    async with (
        degraded_app.router.lifespan_context(degraded_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=degraded_app),
            base_url="http://test",
        ) as http_client,
    ):
        health = await http_client.get("/api/v1/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded"
        assert health.json()["storage_connected"] is False

    # create_app(settings=...) must run startup (indexes + seeding) and shutdown via lifespan
    mem_settings = Settings(
        storage_backend="memory",
        llm_provider="mock",
        opik_enabled=False,
        seed_on_startup=True,
    )
    app = create_app(settings=mem_settings)
    assert hasattr(app.state.container.checkpointer_handle, "ensure_indexes")
    async with app.router.lifespan_context(app):
        assert app.state.container.last_seed_result is not None
        assert app.state.container.last_seed_result.knowledge_base_count >= 25
        assert app.state.container.last_seed_result.services_count >= 15


async def test_seed_db_script_runs_without_instantiating_llm_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import seed_db

    monkeypatch.setenv("STORAGE_BACKEND", "memory")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic_vertex")
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)

    # Would raise ConfigurationError if seed_db eagerly built the LLM adapter via build_container
    await seed_db._run()


async def test_mongo_storage_job_guards_lease_matched_count_and_weighted_regex_fallback() -> None:
    from dataclasses import dataclass as _dc

    from ops_harness.domain.errors import ErrorCode, ErrorDetail
    from ops_harness.domain.models import KnowledgeBaseDoc

    @_dc
    class _UpdateResult:
        matched_count: int
        modified_count: int

    captured_job_filters: list[dict[str, Any]] = []

    class _FakeJobsCol:
        async def update_one(
            self,
            filter_doc: dict[str, Any],
            update_doc: dict[str, Any],
        ) -> _UpdateResult:
            del filter_doc, update_doc
            # Matched active lease even though modified_count == 0 (same timestamp)
            return _UpdateResult(matched_count=1, modified_count=0)

        async def find_one_and_update(
            self,
            filter_doc: dict[str, Any],
            update_doc: dict[str, Any],
            *,
            return_document: Any,
        ) -> dict[str, Any] | None:
            del update_doc, return_document
            captured_job_filters.append(filter_doc)
            return None

    class _FakeCursor:
        def __init__(self, docs: list[dict[str, Any]]) -> None:
            self._docs = docs

        def sort(self, *_args: Any, **_kwargs: Any) -> _FakeCursor:
            return self

        def limit(self, _n: int) -> _FakeCursor:
            return self

        async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
            return self._docs if length is None else self._docs[:length]

    class _FakeKbCol:
        def find(
            self,
            filter_doc: dict[str, Any],
            projection: dict[str, Any] | None = None,
        ) -> _FakeCursor:
            del projection
            if "$text" in filter_doc:
                return _FakeCursor([])
            now = utc_now()
            return _FakeCursor(
                [
                    {
                        "_id": "doc_b",
                        "doc_id": "doc_b",
                        "title": "General note",
                        "service": "other",
                        "category": "note",
                        "tags": [],
                        "content": "Mentions payments-api briefly.",
                        "updated_at": now,
                    },
                    {
                        "_id": "doc_a",
                        "doc_id": "doc_a",
                        "title": "payments-api outage runbook",
                        "service": "payments-api",
                        "category": "runbook",
                        "tags": ["payments-api"],
                        "content": "Detailed payments-api remediation.",
                        "updated_at": now,
                    },
                    {
                        "_id": "doc_c",
                        "doc_id": "doc_c",
                        "title": "General note",
                        "service": "other",
                        "category": "note",
                        "tags": [],
                        "content": "Mentions payments-api briefly.",
                        "updated_at": now,
                    },
                ]
            )

    bundle = object.__new__(MongoStorageBundle)
    bundle._db = {  # type: ignore[assignment]
        "jobs": _FakeJobsCol(),
        "knowledge_base": _FakeKbCol(),
    }

    assert await bundle.renew_job_lease("job_1", "worker-1", lease_seconds=60) is True

    await bundle.complete_job("job_1", "worker-1")
    await bundle.cancel_job("job_1", "worker-1")
    await bundle.fail_job(
        "job_1",
        "worker-1",
        ErrorDetail(code=ErrorCode.INTERNAL_ERROR, message="boom"),
    )
    assert len(captured_job_filters) == 3
    for flt in captured_job_filters:
        assert flt["status"] == JobStatus.PROCESSING.value

    ranked = await bundle.search_knowledge_base("payments-api", limit=3)
    assert [doc.doc_id for doc, _ in ranked] == ["doc_a", "doc_b", "doc_c"]
    assert isinstance(ranked[0][0], KnowledgeBaseDoc)
    assert ranked[0][1] > ranked[1][1]
    assert ranked[1][1] == ranked[2][1]


# ==============================================================================
# Live MongoDB Integration Suite (@pytest.mark.integration)
# ==============================================================================

_MONGO_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


async def _require_live_mongodb_uri() -> str:
    uri = (
        os.getenv("TEST_MONGODB_URI")
        or os.getenv("MONGODB_URI")
        or "mongodb://127.0.0.1:27017"
    )
    cached = _MONGO_PROBE_CACHE.get(uri)
    if cached is not None:
        reachable, reason = cached
        if not reachable:
            pytest.skip(reason)
        return uri

    probe = MongoStorageBundle(uri=uri, db_name="admin", server_selection_timeout_ms=1500)
    try:
        reachable = await probe.ping()
    finally:
        await probe.close()

    if not reachable:
        reason = (
            f"Live MongoDB is unreachable at {uri}. "
            "Start Docker/MongoDB (e.g. `docker compose up -d mongo`) to run integration tests."
        )
        _MONGO_PROBE_CACHE[uri] = (False, reason)
        pytest.skip(reason)

    _MONGO_PROBE_CACHE[uri] = (True, "")
    return uri


@dataclass
class LiveMongoSession:
    """Isolated real-MongoDB test session supporting full AppContainer restarts."""

    uri: str
    db_name: str
    _active: list[tuple[httpx.AsyncClient, AppContainer]] = field(default_factory=list)

    async def spawn_client(
        self,
        *,
        model: ScriptedModelAdapter | None = None,
        seed_on_startup: bool = True,
        worker_lease_seconds: int = 60,
    ) -> HarnessTestClient:
        settings = Settings(
            storage_backend="mongo",
            mongodb_uri=self.uri,
            mongodb_db_name=self.db_name,
            llm_provider="mock",
            opik_enabled=False,
            seed_on_startup=seed_on_startup,
            worker_lease_seconds=worker_lease_seconds,
        )
        effective_model = model or ScriptedModelAdapter()
        container = build_container(settings, model_adapter=effective_model)
        await container.startup()
        app = create_app(container=container)
        http_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        )
        self._active.append((http_client, container))
        return HarnessTestClient(http=http_client, container=container, model=effective_model)

    async def shutdown_client(self, client: HarnessTestClient) -> None:
        """Close HTTP client and shut down container to simulate a full process restart."""
        self._active = [pair for pair in self._active if pair[1] is not client.container]
        await client.http.aclose()
        await client.container.shutdown()

    async def cleanup(self) -> None:
        for http_client, container in reversed(self._active):
            await http_client.aclose()
            await container.shutdown()
        self._active.clear()
        cleanup_client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            self.uri,
            tz_aware=True,
            serverSelectionTimeoutMS=5000,
        )
        try:
            await cleanup_client.drop_database(self.db_name)
        finally:
            await cleanup_client.close()


@pytest.fixture
async def mongo_session() -> AsyncIterator[LiveMongoSession]:
    uri = await _require_live_mongodb_uri()
    session = LiveMongoSession(uri=uri, db_name=f"ops_harness_it_{uuid4().hex[:12]}")
    try:
        yield session
    finally:
        await session.cleanup()


async def _collection_indexes(
    storage: MongoStorageBundle,
    collection_name: str,
) -> list[dict[str, Any]]:
    cursor = await storage._db[collection_name].list_indexes()
    return [dict(idx) for idx in await cursor.to_list(length=None)]


def _has_index(
    indexes: list[dict[str, Any]],
    key_spec: list[tuple[str, Any]],
    *,
    unique: bool | None = None,
) -> bool:
    for idx in indexes:
        if list(idx["key"].items()) == key_spec and (
            unique is None or bool(idx.get("unique", False)) is unique
        ):
            return True
    return False


@pytest.mark.integration
async def test_mongo_integration_indexes_health_and_idempotent_seeding(
    mongo_session: LiveMongoSession,
) -> None:
    client = await mongo_session.spawn_client(seed_on_startup=True)
    storage = client.container.storage
    assert isinstance(storage, MongoStorageBundle)

    health = await client.http.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "storage_backend": "mongo",
        "storage_connected": True,
        "llm_provider": "mock",
    }

    runs_idx = await _collection_indexes(storage, "runs")
    assert _has_index(runs_idx, [("status", 1), ("created_at", -1)])
    assert _has_index(runs_idx, [("thread_id", 1)])

    jobs_idx = await _collection_indexes(storage, "jobs")
    assert _has_index(jobs_idx, [("status", 1), ("lease_expires_at", 1), ("created_at", 1)])
    assert _has_index(jobs_idx, [("run_id", 1)])

    traces_idx = await _collection_indexes(storage, "execution_traces")
    assert _has_index(traces_idx, [("run_id", 1), ("seq", 1)], unique=True)

    approvals_idx = await _collection_indexes(storage, "approvals")
    assert _has_index(approvals_idx, [("idempotency_key", 1)], unique=True)
    assert _has_index(approvals_idx, [("run_id", 1), ("status", 1)])

    incidents_idx = await _collection_indexes(storage, "incidents")
    assert _has_index(incidents_idx, [("idempotency_key", 1)], unique=True)
    assert _has_index(incidents_idx, [("run_id", 1)])

    kb_idx = await _collection_indexes(storage, "knowledge_base")
    assert any(idx.get("name") == "kb_text_search" for idx in kb_idx)

    services_idx = await _collection_indexes(storage, "services")
    assert _has_index(services_idx, [("service_name", 1)], unique=True)

    checkpoints_idx = await _collection_indexes(storage, "checkpoints")
    assert _has_index(
        checkpoints_idx,
        [("thread_id", 1), ("checkpoint_ns", 1), ("checkpoint_id", -1)],
        unique=True,
    )
    writes_idx = await _collection_indexes(storage, "checkpoint_writes")
    assert _has_index(
        writes_idx,
        [
            ("thread_id", 1),
            ("checkpoint_ns", 1),
            ("checkpoint_id", -1),
            ("task_id", 1),
            ("idx", 1),
        ],
        unique=True,
    )

    initial_kb_count = len(await storage.list_knowledge_docs())
    initial_svc_count = len(await storage.list_services())
    assert initial_kb_count >= 25
    assert initial_svc_count >= 15

    # Restarting a fresh container and re-running startup must be strictly idempotent
    await mongo_session.shutdown_client(client)
    restarted = await mongo_session.spawn_client(seed_on_startup=True)
    await restarted.container.startup()
    assert len(await restarted.container.storage.list_knowledge_docs()) == initial_kb_count
    assert len(await restarted.container.storage.list_services()) == initial_svc_count


@pytest.mark.integration
async def test_mongo_integration_text_search_and_service_lookup_end_to_end(
    mongo_session: LiveMongoSession,
) -> None:
    def _synthesize(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        by_name = {m.name: json.loads(str(m.content)) for m in tool_msgs}
        svc = by_name["get_service_status"]
        kb = by_name["search_knowledge_base"]
        assert svc["found"] is True
        assert svc["service_name"] == "payments-api"
        assert kb["total_hits"] >= 1
        assert kb["hits"][0]["relevance_score"] > 0
        return ModelResponse(
            reasoning="Combined live MongoDB service telemetry and $text runbook search.",
            content=(
                f"payments-api status={svc['status']}; "
                f"top runbook={kb['hits'][0]['doc_id']}."
            ),
            usage=TokenUsage(input_tokens=80, output_tokens=25, total_tokens=105),
        )

    model = ScriptedModelAdapter(
        turns=[
            ModelResponse(
                reasoning="Checking payments-api status and SEV1 escalation policy in MongoDB.",
                tool_calls=[
                    ToolCallSpec(
                        id="call_mongo_svc_1",
                        name="get_service_status",
                        args={"service_name": "PAYMENTS-API"},
                    ),
                    ToolCallSpec(
                        id="call_mongo_kb_1",
                        name="search_knowledge_base",
                        args={"query": "SEV1 incident severity escalation policy"},
                    ),
                ],
                usage=TokenUsage(input_tokens=50, output_tokens=30, total_tokens=80),
            ),
            _synthesize,
        ]
    )
    client = await mongo_session.spawn_client(model=model)

    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Diagnose payments-api and check severity escalation runbooks"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    jobs = await client.drain_worker()
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.COMPLETED

    run_body = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run_body["status"] == RunStatus.COMPLETED.value
    assert "payments-api status=" in run_body["final_response"]

    trace_body = (await client.http.get(f"/api/v1/runs/{run_id}/trace")).json()
    seqs = [ev["seq"] for ev in trace_body["events"]]
    assert seqs == list(range(1, len(seqs) + 1))
    event_types = [ev["event_type"] for ev in trace_body["events"]]
    assert "run_started" in event_types
    assert "tool_call" in event_types
    assert "run_completed" in event_types


@pytest.mark.integration
async def test_mongo_integration_atomic_job_claiming_and_stale_lease_reclamation(
    mongo_session: LiveMongoSession,
) -> None:
    client = await mongo_session.spawn_client()
    storage = client.container.storage

    # 1. Atomic concurrent claiming across multiple workers on 6 queued runs
    queued_job_ids: set[str] = set()
    for idx in range(6):
        resp = await client.http.post(
            "/api/v1/runs",
            json={"objective": f"Check billing-api health batch {idx}"},
        )
        assert resp.status_code == 202
        queued_job_ids.add(resp.json()["job_id"])

    async def _claim_loop(worker_id: str) -> list[str]:
        claimed: list[str] = []
        while True:
            job = await storage.claim_next_job(worker_id, lease_seconds=60)
            if job is None:
                break
            assert job.attempts == 1
            claimed.append(job.job_id)
        return claimed

    results = await asyncio.gather(
        _claim_loop("worker-a"),
        _claim_loop("worker-b"),
        _claim_loop("worker-c"),
        _claim_loop("worker-d"),
    )
    all_claimed = [jid for batch in results for jid in batch]
    assert len(all_claimed) == len(queued_job_ids)
    assert set(all_claimed) == queued_job_ids

    # Complete the claimed batch so the queue is clean before testing lease reclamation
    for worker_idx, batch in enumerate(results):
        worker_name = f"worker-{chr(ord('a') + worker_idx)}"
        for jid in batch:
            await storage.complete_job(jid, worker_name)

    # 2. Stale lease reclamation after worker crash
    client.model.queue_turns(
        ModelResponse(
            reasoning="Completed run after stale worker lease was reclaimed.",
            content="billing-api verified after stale-lease recovery.",
            usage=TokenUsage(input_tokens=30, output_tokens=15, total_tokens=45),
        )
    )
    submit = await client.http.post(
        "/api/v1/runs",
        json={"objective": "Verify billing-api after simulated worker crash"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]
    job_id = submit.json()["job_id"]

    t0 = utc_now()
    stale_claim = await storage.claim_next_job("worker-crashed", lease_seconds=30, now=t0)
    assert stale_claim is not None
    assert stale_claim.job_id == job_id
    assert stale_claim.attempts == 1

    recovery_worker = Worker(
        storage=storage,
        orchestrator=client.container.orchestrator,
        worker_id="worker-recovery",
        lease_seconds=60,
    )
    # Before lease expiry, job must NOT be reclaimed
    not_yet = await recovery_worker.process_next_job(now=t0 + timedelta(seconds=10))
    assert not_yet is None

    # After lease expiry, recovery worker atomically reclaims and completes the job
    reclaimed = await recovery_worker.process_next_job(now=t0 + timedelta(seconds=45))
    assert reclaimed is not None
    assert reclaimed.job_id == job_id
    assert reclaimed.worker_id == "worker-recovery"
    assert reclaimed.attempts == 2
    assert reclaimed.status == JobStatus.COMPLETED

    run_final = (await client.http.get(f"/api/v1/runs/{run_id}")).json()
    assert run_final["status"] == RunStatus.COMPLETED.value
    assert "stale-lease recovery" in run_final["final_response"]


@pytest.mark.integration
async def test_mongo_integration_approval_pause_resume_durability_across_restarts(
    mongo_session: LiveMongoSession,
) -> None:
    async def _start_and_pause_approval(
        objective: str,
        call_id: str,
        proposed_args: dict[str, Any],
    ) -> tuple[str, str, str]:
        c1 = await mongo_session.spawn_client(
            model=ScriptedModelAdapter(
                turns=[
                    ModelResponse(
                        reasoning="Confirmed outage; requesting approval to create incident.",
                        tool_calls=[
                            ToolCallSpec(
                                id=call_id,
                                name=CREATE_INCIDENT_TOOL_NAME,
                                args=proposed_args,
                            )
                        ],
                        usage=TokenUsage(input_tokens=60, output_tokens=30, total_tokens=90),
                    )
                ]
            )
        )
        submit = await c1.http.post("/api/v1/runs", json={"objective": objective})
        assert submit.status_code == 202
        run_id = submit.json()["run_id"]
        thread_id = submit.json()["thread_id"]
        jobs = await c1.drain_worker()
        assert len(jobs) == 1
        assert jobs[0].status == JobStatus.COMPLETED

        paused = (await c1.http.get(f"/api/v1/runs/{run_id}")).json()
        assert paused["status"] == RunStatus.WAITING_APPROVAL.value
        approval_id = paused["pending_approval_id"]
        assert approval_id is not None

        storage = c1.container.storage
        assert isinstance(storage, MongoStorageBundle)
        cp_count = await storage._db["checkpoints"].count_documents({"thread_id": thread_id})
        assert cp_count >= 1, "MongoDBSaver must persist checkpoint documents in MongoDB"

        # Tear down Container #1 completely to prove durability across process restart
        await mongo_session.shutdown_client(c1)
        return run_id, thread_id, approval_id

    # --- 1. APPROVE across full AppContainer restart ---
    run_app, _thr_app, apr_app = await _start_and_pause_approval(
        "Escalate payments-api outage (approve flow)",
        "call_mongo_approve_1",
        {
            "title": "payments-api production outage",
            "description": "34.5% 5xx error rate on checkout payments.",
            "severity": "SEV1",
        },
    )

    def _after_approve(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["incident_id"].startswith("inc_")
        assert obs["severity"] == "SEV1"
        return ModelResponse(
            reasoning="Approved incident created from persisted MongoDB checkpoint.",
            content=f"Incident {obs['incident_id']} created (SEV1).",
            usage=TokenUsage(input_tokens=70, output_tokens=20, total_tokens=90),
        )

    c_approve = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(turns=[_after_approve]),
        seed_on_startup=False,
    )
    resp_app = await c_approve.http.post(
        f"/api/v1/runs/{run_app}/approval",
        json={"decision": "approve", "reviewer": "ic@example.com", "note": "Verified outage"},
    )
    assert resp_app.status_code == 202
    assert len(await c_approve.drain_worker()) == 1
    final_app = (await c_approve.http.get(f"/api/v1/runs/{run_app}")).json()
    assert final_app["status"] == RunStatus.COMPLETED.value
    inc_app = (await c_approve.http.get("/api/v1/incidents", params={"run_id": run_app})).json()
    assert inc_app["count"] == 1
    assert inc_app["items"][0]["approval_id"] == apr_app
    assert inc_app["items"][0]["severity"] == "SEV1"
    await mongo_session.shutdown_client(c_approve)

    # --- 2. REJECT with feedback across full AppContainer restart ---
    run_rej, _thr_rej, apr_rej = await _start_and_pause_approval(
        "Escalate search-indexer degradation (reject flow)",
        "call_mongo_reject_1",
        {
            "title": "search-indexer elevated lag",
            "description": "Indexing lag reached 90 seconds.",
            "severity": "SEV2",
        },
    )

    def _after_reject(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["approved"] is False
        assert "Planned backfill" in obs["reason"]
        return ModelResponse(
            reasoning="Reviewer rejected incident due to planned backfill; closing cleanly.",
            content="No incident created: reviewer noted planned backfill window.",
            usage=TokenUsage(input_tokens=65, output_tokens=20, total_tokens=85),
        )

    c_reject = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(turns=[_after_reject]),
        seed_on_startup=False,
    )
    resp_rej = await c_reject.http.post(
        f"/api/v1/runs/{run_rej}/approval",
        json={
            "decision": "reject",
            "reviewer": "ic@example.com",
            "note": "Planned backfill in progress",
        },
    )
    assert resp_rej.status_code == 202
    assert len(await c_reject.drain_worker()) == 1
    final_rej = (await c_reject.http.get(f"/api/v1/runs/{run_rej}")).json()
    assert final_rej["status"] == RunStatus.COMPLETED.value
    inc_rej = (await c_reject.http.get("/api/v1/incidents", params={"run_id": run_rej})).json()
    assert inc_rej["count"] == 0
    apr_rej_list = (await c_reject.http.get("/api/v1/approvals", params={"run_id": run_rej})).json()
    assert apr_rej_list["items"][0]["approval_id"] == apr_rej
    assert apr_rej_list["items"][0]["status"] == ApprovalStatus.REJECTED.value
    await mongo_session.shutdown_client(c_reject)

    # --- 3. EDIT args across full AppContainer restart ---
    run_edit, _thr_edit, _apr_edit = await _start_and_pause_approval(
        "Escalate checkout-service latency (edit flow)",
        "call_mongo_edit_1",
        {
            "title": "checkout-service slow",
            "description": "Elevated p95 latency observed.",
            "severity": "SEV1",
        },
    )

    def _after_edit(messages: Sequence[BaseMessage]) -> ModelResponse:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        obs = json.loads(str(tool_msgs[0].content))
        assert obs["severity"] == "SEV2"
        assert obs["title"] == "checkout-service degraded latency (EU)"
        return ModelResponse(
            reasoning="Edited incident created after restart.",
            content=f"Created edited {obs['severity']} incident {obs['incident_id']}.",
            usage=TokenUsage(input_tokens=65, output_tokens=20, total_tokens=85),
        )

    c_edit = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(turns=[_after_edit]),
        seed_on_startup=False,
    )
    resp_edit = await c_edit.http.post(
        f"/api/v1/runs/{run_edit}/approval",
        json={
            "decision": "edit",
            "reviewer": "ic@example.com",
            "note": "Scoped to EU region only -> SEV2",
            "edited_args": {
                "title": "checkout-service degraded latency (EU)",
                "severity": "SEV2",
            },
        },
    )
    assert resp_edit.status_code == 202
    assert len(await c_edit.drain_worker()) == 1
    final_edit = (await c_edit.http.get(f"/api/v1/runs/{run_edit}")).json()
    assert final_edit["status"] == RunStatus.COMPLETED.value
    inc_edit = (await c_edit.http.get("/api/v1/incidents", params={"run_id": run_edit})).json()
    assert inc_edit["count"] == 1
    assert inc_edit["items"][0]["severity"] == "SEV2"
    assert inc_edit["items"][0]["title"] == "checkout-service degraded latency (EU)"


@pytest.mark.integration
async def test_mongo_integration_ask_back_and_followup_continue_across_restarts(
    mongo_session: LiveMongoSession,
) -> None:
    # Step 1: Container #1 pauses in WAITING_INPUT
    c1 = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(
            turns=[
                ModelResponse(
                    reasoning="Objective is ambiguous; asking operator which service is affected.",
                    tool_calls=[
                        ToolCallSpec(
                            id="call_mongo_ask_1",
                            name="ask_user",
                            args={
                                "question": "Which service should I inspect?",
                                "context": "Multiple services exist in the catalog.",
                                "suggested_options": ["payments-api", "billing-api"],
                            },
                        )
                    ],
                    usage=TokenUsage(input_tokens=45, output_tokens=20, total_tokens=65),
                )
            ]
        )
    )
    submit = await c1.http.post(
        "/api/v1/runs",
        json={"objective": "Things seem slow right now, please investigate"},
    )
    assert submit.status_code == 202
    run_id = submit.json()["run_id"]

    assert len(await c1.drain_worker()) == 1
    paused = (await c1.http.get(f"/api/v1/runs/{run_id}")).json()
    assert paused["status"] == RunStatus.WAITING_INPUT.value
    assert paused["pending_question"]["question"] == "Which service should I inspect?"
    await mongo_session.shutdown_client(c1)

    # Step 2: Brand-new Container #2 resumes WAITING_INPUT via MongoDB checkpoint
    def _after_clarification(messages: Sequence[BaseMessage]) -> ModelResponse:
        ask_msgs = [m for m in messages if isinstance(m, ToolMessage) and m.name == "ask_user"]
        assert len(ask_msgs) == 1
        obs = json.loads(str(ask_msgs[0].content))
        assert obs["answer"] == "Check payments-api first"
        return ModelResponse(
            reasoning="Operator clarified payments-api; concluding turn 1.",
            content="Investigated payments-api as requested after clarification.",
            usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85),
        )

    c2 = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(turns=[_after_clarification]),
        seed_on_startup=False,
    )
    reply_resp = await c2.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "Check payments-api first"},
    )
    assert reply_resp.status_code == 202
    assert reply_resp.json()["job_type"] == "RESUME_INPUT"
    assert len(await c2.drain_worker()) == 1

    completed_turn1 = (await c2.http.get(f"/api/v1/runs/{run_id}")).json()
    assert completed_turn1["status"] == RunStatus.COMPLETED.value
    assert completed_turn1["pending_question"] is None
    await mongo_session.shutdown_client(c2)

    # Step 3: Brand-new Container #3 executes CONTINUE_RUN with full persisted history
    def _after_followup(messages: Sequence[BaseMessage]) -> ModelResponse:
        human_contents = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        ai_contents = [str(m.content) for m in messages if isinstance(m, AIMessage)]
        assert any("Things seem slow right now" in text for text in human_contents)
        assert any("next mitigation step" in text for text in human_contents)
        assert any("Investigated payments-api" in text for text in ai_contents)
        return ModelResponse(
            reasoning="Retained complete prior thread history from MongoDB checkpoint.",
            content="Follow-up: roll back payments-api v4.18.2 and monitor p95 latency.",
            usage=TokenUsage(input_tokens=90, output_tokens=30, total_tokens=120),
        )

    c3 = await mongo_session.spawn_client(
        model=ScriptedModelAdapter(turns=[_after_followup]),
        seed_on_startup=False,
    )
    followup_resp = await c3.http.post(
        f"/api/v1/runs/{run_id}/input",
        json={"message": "What is the next mitigation step?"},
    )
    assert followup_resp.status_code == 202
    assert followup_resp.json()["job_type"] == "CONTINUE_RUN"
    assert len(await c3.drain_worker()) == 1

    completed_turn2 = (await c3.http.get(f"/api/v1/runs/{run_id}")).json()
    assert completed_turn2["status"] == RunStatus.COMPLETED.value
    assert "roll back payments-api" in completed_turn2["final_response"]


@pytest.mark.integration
async def test_mongo_integration_unique_idempotency_key_deduplication(
    mongo_session: LiveMongoSession,
) -> None:
    client = await mongo_session.spawn_client(seed_on_startup=False)
    storage = client.container.storage
    assert isinstance(storage, MongoStorageBundle)

    idem_key = "idem_inc_mongo_unique_test_001"
    apr1 = ApprovalRecord(
        run_id="run_idem_1",
        thread_id="thr_idem_1",
        tool_call_id="tc_1",
        tool_name=CREATE_INCIDENT_TOOL_NAME,
        proposed_args={
            "title": "Database failover",
            "description": "Primary DB failover triggered.",
            "severity": "SEV1",
        },
        final_args={
            "title": "Database failover",
            "description": "Primary DB failover triggered.",
            "severity": "SEV1",
        },
        idempotency_key=idem_key,
        status=ApprovalStatus.APPROVED,
    )
    persisted_apr1 = await storage.create_approval(apr1)

    # Real MongoDB unique index must reject raw duplicate idempotency_key inserts
    with pytest.raises(DuplicateKeyError):
        await storage.approvals.insert_one(
            {
                "_id": "apr_raw_duplicate",
                "approval_id": "apr_raw_duplicate",
                "run_id": "run_idem_1",
                "thread_id": "thr_idem_1",
                "tool_name": CREATE_INCIDENT_TOOL_NAME,
                "proposed_args": apr1.proposed_args,
                "idempotency_key": idem_key,
                "status": ApprovalStatus.PENDING.value,
                "created_at": utc_now(),
            }
        )

    # Repository create_approval deduplicates cleanly via the unique index
    apr_dup = ApprovalRecord(
        run_id="run_idem_1",
        thread_id="thr_idem_1",
        tool_call_id="tc_1",
        tool_name=CREATE_INCIDENT_TOOL_NAME,
        proposed_args=apr1.proposed_args,
        idempotency_key=idem_key,
        status=ApprovalStatus.PENDING,
    )
    persisted_apr_dup = await storage.create_approval(apr_dup)
    assert persisted_apr_dup.approval_id == persisted_apr1.approval_id
    assert await storage.approvals.count_documents({"idempotency_key": idem_key}) == 1

    # Tool execution seam + real MongoDB unique index deduplicate incident writes
    ctx = ToolExecutionContext(
        run_id="run_idem_1",
        job_id="job_idem_1",
        thread_id="thr_idem_1",
        step=1,
        tool_call_id="tc_1",
        timeout_seconds=10.0,
        approval_id=persisted_apr1.approval_id,
    )
    first_exec = await client.container.tool_executor.execute(
        CREATE_INCIDENT_TOOL_NAME,
        {
            "title": "Database failover",
            "description": "Primary DB failover triggered.",
            "severity": "SEV1",
        },
        ctx,
    )
    assert first_exec.ok is True
    assert first_exec.output is not None
    assert first_exec.output["deduplicated"] is False
    first_incident_id = first_exec.output["incident_id"]

    # Raw duplicate insert into MongoDB incidents collection raises DuplicateKeyError
    with pytest.raises(DuplicateKeyError):
        await storage.incidents.insert_one(
            {
                "_id": "inc_raw_duplicate",
                "incident_id": "inc_raw_duplicate",
                "run_id": "run_idem_1",
                "approval_id": persisted_apr1.approval_id,
                "idempotency_key": idem_key,
                "title": "Database failover",
                "description": "Primary DB failover triggered.",
                "severity": Severity.SEV1.value,
                "status": "OPEN",
                "created_at": utc_now(),
            }
        )

    # Direct storage.create_incident duplicate returns original record
    inc_dup = await storage.create_incident(
        IncidentRecord(
            run_id="run_idem_1",
            approval_id=persisted_apr1.approval_id,
            idempotency_key=idem_key,
            title="Database failover",
            description="Primary DB failover triggered.",
            severity=Severity.SEV1,
        )
    )
    assert inc_dup.incident_id == first_incident_id

    # Replaying create_incident through the tool seam returns deduplicated=True, count==1
    replay_exec = await client.container.tool_executor.execute(
        CREATE_INCIDENT_TOOL_NAME,
        {
            "title": "Database failover",
            "description": "Primary DB failover triggered.",
            "severity": "SEV1",
        },
        ctx,
    )
    assert replay_exec.ok is True
    assert replay_exec.output is not None
    assert replay_exec.output["incident_id"] == first_incident_id
    assert replay_exec.output["deduplicated"] is True
    assert await storage.incidents.count_documents({"idempotency_key": idem_key}) == 1
