# Operations Assistant Agent Harness

An asynchronous, fault-tolerant **AI Operations Assistant Agent Harness** built with **FastAPI**, an explicit **LangGraph `StateGraph`**, and **MongoDB**.

Operators submit investigation objectives over HTTP (`202 Accepted`), while an independent background worker process claims jobs atomically from MongoDB, drives a checkpointed LangGraph state machine, validates every tool input and output with Pydantic v2, retries transient read-only failures with exponential backoff, self-corrects malformed LLM responses, enforces step/duration/doom-loop guardrails, and pauses safely via native LangGraph interrupts whenever human clarification or incident approval is required.

### Key Submission Deliverables

- **Technical Report & Slides**: [`docs/REPORT.md`](docs/REPORT.md) (with high-DPI architecture diagrams in [`docs/diagrams/`](docs/diagrams/)) and widescreen presentation deck ([`docs/PRESENTATION.pdf`](docs/PRESENTATION.pdf) / [`docs/PRESENTATION.pptx`](docs/PRESENTATION.pptx)) — system topology, explicit `StateGraph` vs. LangChain/`deepagents` rationale, MongoDB ERD & indexes, async HITL sequence diagrams, tech stack, full environment variable reference, limitations, and future improvements.
- **2x-Speed Live Demo Videos**: [`docs/demos/`](docs/demos/) — 4 HD 2x-speed MP4 walkthroughs recorded live against `claude-sonnet-5-5` showcasing the UI, pre-deploy/maintenance follow-ups, outage approval & Tickets editing, ask-back clarification & rejection, runbook lookup, transient fault-injection retry recovery, and Self-Hosted Opik traces.
- **Postman Collection & Local Environment**: [`postman/operations_assistant.postman_collection.json`](postman/operations_assistant.postman_collection.json) and [`postman/local.postman_environment.json`](postman/local.postman_environment.json) — 6 end-to-end demo folders with auto-capture scripts for `run_id`, `approval_id`, and `incident_id`, covering SSE `/stream` and `PATCH /api/v1/incidents/{incident_id}`.
- **React Web UI (`frontend/`)**: Two-pane ChatGPT/Claude-style **Chats** & **Tickets** UI (`http://localhost:3000` via Docker Compose) featuring a collapsible date-grouped chat history sidebar, live streamed tool-activity disclosures, formatted Markdown answers & tables, inline ask-back reply & incident approval/edit/reject, `Chat | Trace` toggle, direct `Opik ↗` link, and a Master–Detail Tickets view with one-click status switching & inline adjustment via `PATCH /api/v1/incidents/{incident_id}`.
- **Self-Hosted Comet Opik Tracing (`http://localhost:5173`)**: Bundled directly in [`docker-compose.yml`](docker-compose.yml) (with ClickHouse, MySQL, Redis, ZooKeeper, MinIO, Opik Backend, and Opik Frontend tuned for local Docker RAM) so live LangGraph spans, LLM messages, tool payloads, and the visual agent graph appear automatically when runs execute.
- **Mock Dataset & HuggingFace Hub**: Public dataset at [huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset](https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset) (card in [`dataset/README.md`](dataset/README.md)) — 30 ops runbooks/policies (`knowledge_base.jsonl`), 19 microservices (`services.jsonl`), and 20 evaluation scenarios (`eval_scenarios.jsonl`), plus one-command publishing via [`scripts/publish_hf_dataset.py`](scripts/publish_hf_dataset.py).

---

## Architecture at a Glance

- **FastAPI API (`api`)**: Accepts runs (`POST /api/v1/runs` → `202 Accepted`), human approvals (`POST /api/v1/runs/{run_id}/approval`), operator clarifications & multi-turn follow-ups (`POST /api/v1/runs/{run_id}/input`), and cancellations (`POST /api/v1/runs/{run_id}/cancel`); exposes run status, ordered execution traces, approvals, incidents, and health views.
- **Background Worker (`worker`)**: Polls MongoDB `jobs`, atomically claims queued or lease-expired jobs (`find_one_and_update`), renews active leases via heartbeat, and drives [`HarnessOrchestrator`](src/ops_harness/graph/orchestrator.py).
- **Explicit LangGraph `StateGraph`**: `check_limits` → `call_llm` → `recover_malformed` | `execute_read_tools` | `ask_user_gate` (`WAITING_INPUT`) | `approval_and_incident_gate` (`WAITING_APPROVAL`), persisted in MongoDB `checkpoints` / `checkpoint_writes`.
- **Tools**:
  - `search_knowledge_base(query, limit)` — read-only, retryable with exponential backoff, strict Pydantic I/O.
  - `get_service_status(service_name)` — read-only, retryable with exponential backoff, strict Pydantic I/O.
  - `create_incident(title, description, severity)` — side-effecting, **zero blind retries**, gated by human approval (`approve` / `reject` / `edit`), re-verified at the tool seam, deduplicated via unique `idempotency_key`.
  - `ask_user(question, context, suggested_options)` — internal clarification tool pausing in `WAITING_INPUT`.

---

## API Quick Reference

Interactive Swagger / OpenAPI docs are available at `http://localhost:8000/docs` once running.

| Method & Endpoint | Status | Purpose |
| --- | --- | --- |
| `GET /api/v1/health` | `200` / `503` | Service readiness, storage connectivity, active `llm_provider` |
| `POST /api/v1/runs` | `202` | Submit an objective with optional `config` overrides and `debug_faults` |
| `GET /api/v1/runs` | `200` | List runs newest-first (optional `?status=` & `?limit=`) |
| `GET /api/v1/runs/{run_id}` | `200` | Poll lifecycle status, reasoning, final response, pending approval/question, usage |
| `GET /api/v1/runs/{run_id}/trace` | `200` | Retrieve ordered step-by-step audit trace events |
| `GET /api/v1/runs/{run_id}/stream` | `200` (SSE) | Stream real-time `run_status`, `trace_event` (with `after_seq`/`Last-Event-ID`), and `stream_end` events |
| `POST /api/v1/runs/{run_id}/approval` | `202` | `approve`, `reject` (with `note`), or `edit` (with `edited_args`) a pending incident |
| `POST /api/v1/runs/{run_id}/input` | `202` | Answer `WAITING_INPUT` (`RESUME_INPUT`) or continue a `COMPLETED` thread (`CONTINUE_RUN`) |
| `POST /api/v1/runs/{run_id}/cancel` | `200` | Cancel a queued, running, or paused run plus pending jobs/approvals |
| `GET /api/v1/approvals` | `200` | List approval audit records (optional `?run_id=`, `?status=`, `?limit=`) |
| `GET /api/v1/incidents` | `200` | List created incidents (optional `?run_id=`, `?severity=`, `?status=`, `?limit=`) |
| `GET /api/v1/incidents/{incident_id}` | `200` | Retrieve a single created incident ticket |
| `PATCH /api/v1/incidents/{incident_id}` | `200` | Adjust an incident ticket (`title`, `description`, `severity`, `status`, `notes`) |

---

## 1. Prerequisites

- **Docker & Docker Compose** (recommended for running the full `mongo` + `api` + `worker` + `frontend` stack)
- **Python 3.12** and **[`uv`](https://docs.astral.sh/uv/)** (for running tests, linters, scripts, or local host processes)
- **Node.js 22+** *(optional, only needed if running the React frontend outside Docker)*

---

## 2. Configure Environment (`.env`)

Copy the checked-in template [`.env.example`](.env.example) to a local gitignored `.env` file:

```bash
cp .env.example .env
```

> **Secret Hygiene**: Never commit `.env` or real tokens (`OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `OPIK_API_KEY`, `HF_TOKEN`) to git. `.gitignore` excludes `.env` and `.env.*` while tracking `.env.example`.

### Option A — Zero-Key Deterministic Mock Mode (Default)

Works immediately with zero external credentials — ideal for evaluating all API workflows, Postman demos, and fault injection offline:

```dotenv
LLM_PROVIDER=mock
STORAGE_BACKEND=mongo
MONGODB_URI=mongodb://localhost:27017
SEED_ON_STARTUP=true
```

### Option B — Live Claude on Vertex AI (`ChatAnthropicVertex`)

Set `LLM_PROVIDER=anthropic_vertex` and provide your Vertex AI settings (either via a custom gateway bearer token or GCP Application Default Credentials):

```dotenv
LLM_PROVIDER=anthropic_vertex
ANTHROPIC_MODEL=claude-sonnet-4-5@20250929
ANTHROPIC_VERTEX_PROJECT_ID=<your-gcp-project-id>
CLOUD_ML_REGION=global
# Optional custom gateway endpoint and bearer token (leave blank for GCP ADC):
ANTHROPIC_VERTEX_BASE_URL=https://<your-vertex-gateway-host>
ANTHROPIC_AUTH_TOKEN=<your-vertex-auth-token>
```

### Option C — OpenAI or OpenAI-Compatible API (`ChatOpenAI`)

Set `LLM_PROVIDER=openai` to target either the official OpenAI API or any OpenAI-compatible gateway:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=<your-openai-api-key>
OPENAI_MODEL=gpt-4o-mini
# Leave blank for official OpenAI API, or set an OpenAI-compatible gateway URL:
OPENAI_BASE_URL=
```

To use an **OpenAI-compatible endpoint** (such as OpenRouter `https://openrouter.ai/api/v1`, LiteLLM, vLLM, or local Ollama `http://localhost:11434/v1`), set `OPENAI_BASE_URL` and the corresponding `OPENAI_MODEL`. Custom `OPENAI_BASE_URL` endpoints also work when `OPENAI_API_KEY` is left blank (useful for keyless local servers like Ollama or vLLM).

See the full environment variable reference tables in [`docs/REPORT.md`](docs/REPORT.md#8-environment-variables-reference) (41 `Settings` variables, 6 Docker Compose / integration-test overrides, plus 5 optional Opik Compose overrides).

---

## 3. Run With Docker Compose (Recommended)

Build and launch the complete stack — `mongo`, `api` (port `8000`), `worker`, the React `frontend` UI (port `3000`, proxying `/api/` with unbuffered SSE streaming), and the bundled self-hosted **Opik** observability stack (port `5173`):

```bash
docker compose up --build
```

Once healthy:
- **React Operations UI**: open `http://localhost:3000` (Chat with History + Live Streamed Agent Activity + Master–Detail Tickets Management)
- **Self-Hosted Opik Traces UI**: open `http://localhost:5173` (select project `ops-assistant-harness` → **Logs → Traces** to inspect live LangGraph spans, LLM messages, tool calls, and the interactive agent graph)
- **FastAPI Swagger / OpenAPI**: open `http://localhost:8000/docs`

*(If you only want the lightweight app stack without Opik, run `docker compose up --build mongo api worker frontend`.)*

Inside Docker Compose, `MONGODB_URI` is automatically wired to `mongodb://mongo:27017` while your host `.env` can keep `mongodb://localhost:27017`. On startup, MongoDB indexes are ensured and `knowledge_base` + `services` are seeded idempotently.

Verify health:

```bash
curl -s http://localhost:8000/api/v1/health | python3 -m json.tool
```

Stop the stack (`-v` also resets persisted MongoDB data):

```bash
docker compose down
```

---

## 4. Run Locally With `uv`

Install dependencies (including dev tools):

```bash
uv sync --dev
```

Start MongoDB (for example via Docker Compose) so the separate API and Worker processes share durable storage:

```bash
docker compose up -d mongo
```

*(Optional)* Run the idempotent dataset seeder manually at any time:

```bash
uv run python scripts/seed_db.py
```

Start the FastAPI API, standalone Worker, and (optionally) local Vite frontend dev server in separate terminals:

```bash
# Terminal 1 — FastAPI HTTP API (http://localhost:8000)
uv run python -m ops_harness.api.main

# Terminal 2 — Background Worker Process
uv run python -m ops_harness.worker.main

# Terminal 3 (optional) — React Frontend Dev Server
# Note: Docker Opik also uses port 5173 by default; pass --port 3000 (or set OPIK_PORT) when running both
cd frontend && npm install && npm run dev -- --port 3000
```

Or rebuild just the production frontend container (`npx tsc --noEmit && npm run build` inside `node:22-alpine` → `nginx:alpine`):

```bash
docker compose build frontend
```

---

## Using & Testing the Mock Knowledge Base Tool (`search_knowledge_base`)

> **Why `search_knowledge_base` Is Keyword-Based (Mock Tool Scope):**
> `search_knowledge_base` runs weighted MongoDB `$text` search with token/regex matching over the 30 synthetic documents seeded from [`dataset/knowledge_base.jsonl`](dataset/knowledge_base.jsonl). A full production retrieval pipeline — document chunking, embedding generation, vector store indexing, category pre-filtering, and cross-encoder reranking — is intentionally out of scope for these mock tools (see [`docs/REPORT.md`](docs/REPORT.md#11-limitations--future-improvements) for the production retrieval design).

### Verified Keywords to Try (Hits)

All queries below are verified in [`tests/test_10_openai_and_kb_miss.py`](tests/test_10_openai_and_kb_miss.py) to return the expected top-ranked document:

| Example Keyword Query | Top Matched `doc_id` | Category | Document Title |
| --- | --- | --- | --- |
| `payments-api rollback` | `kb-rb-payments-api-latency` | `runbook` | payments-api Connection Pool Exhaustion and High Latency Runbook |
| `SEV1 severity` | `kb-policy-sev1` | `policy` | SEV1 Critical Incident Severity Policy and Escalation Criteria |
| `notification-dispatcher TLS` | `kb-rb-notification-outage` | `runbook` | notification-dispatcher TLS Handshake Failure and Outage Runbook |
| `search-indexer OOM` | `kb-rb-search-indexer-oom` | `runbook` | search-indexer OOM CrashLoop and Shard Rebalance Runbook |
| `inventory-service lock` | `kb-rb-inventory-locks` | `runbook` | inventory-service SKU Reservation Lock Contention Runbook |
| `checkout-service timeout` | `kb-rb-checkout-degradation` | `runbook` | checkout-service Upstream Timeout and Thread Pool Saturation Runbook |
| `analytics-pipeline maintenance` | `kb-rb-analytics-maintenance` | `runbook` | analytics-pipeline Scheduled Maintenance and Compaction Guide |
| `api-gateway 504` | `kb-rb-api-gateway-504` | `runbook` | api-gateway 504 Gateway Timeout and Route Isolation Runbook |
| `webhook-relay dlq` | `kb-rb-webhook-dlq` | `runbook` | webhook-relay Dead-Letter Queue Backlog and Replay Runbook |
| `fraud-scoring-service cache` | `kb-rb-fraud-scoring-cache` | `runbook` | fraud-scoring-service Feature Store Cache Miss Runbook |

### Monitored Services for `get_service_status`

19 synthetic services seeded from [`dataset/services.jsonl`](dataset/services.jsonl):

- **Outage (3):** `payments-api`, `notification-dispatcher`, `search-indexer`
- **Degraded (5):** `checkout-service`, `inventory-service`, `api-gateway`, `fraud-scoring-service`, `webhook-relay`
- **Maintenance (2):** `analytics-pipeline`, `reporting-export-service`
- **Healthy (9):** `auth-service`, `billing-api`, `catalog-service`, `cart-service`, `pricing-engine`, `user-profile-service`, `ledger-service`, `redis-cache`, `event-bus`

### Verified Failure / KB-Miss Prompts to Try

These prompts exercise grounded zero-hit handling (`total_hits: 0`) so the assistant transparently reports missing documentation/telemetry with zero hallucinated runbooks or tickets:

- `"How do we rotate Kafka mTLS certificates on kafka-broker-eu?"` (`eval-diag-06`) — `search_knowledge_base` returns `total_hits: 0`; the assistant states the procedure is not in the internal knowledge base and opens zero incidents.
- `"Check recommendation-engine status and find its Kubernetes multi-region failover runbook."` (`eval-diag-07`) — `get_service_status` returns `found: false` along with `available_services`, and `search_knowledge_base` returns `total_hits: 0`; the assistant reports both gaps transparently without fabricating steps or tickets.

---

## 5. Run Tests & Quality Checks

The automated suite comprises **158 tests across `tests/test_01_lifecycle.py` through `tests/test_10_openai_and_kb_miss.py`**, covering:

- **Success & Core Workflows (`test_01`, `test_02`, `test_04`, `test_08`, `test_09`)**: `202 Accepted` async queueing, diagnostic read tools, multi-turn `ask_user` / `CONTINUE_RUN` memory, live replay of all 6 Postman collection folders, SSE `/stream` replay, and `PATCH /api/v1/incidents/{incident_id}` ticket edits.
- **Approval Gates & Side-Effect Safety (`test_03`)**: Human `approve`, `reject` with feedback, `edit` with re-validation, mixed read/write batch isolation, tool-seam unapproved-bypass blocking, and unique `idempotency_key` deduplication.
- **Tool Failure, Retry, Timeout & Corrupt-Output Handling (`test_02`, `test_05`)**: Read-only exponential backoff retry recovery (`transient_error`), per-tool timeout exhaustion, fail-fast `permanent_error`, and strict Pydantic v2 input/output schema validation (`TOOL_VALIDATION_ERROR`).
- **KB-Miss & Unknown-Service Failure Cases (`test_02`, `test_10`)**: Grounded zero-hit KB fallback (`eval-diag-06`), combined unknown-service + KB-miss reporting (`eval-diag-07`), and verified hit/miss keyword checks against the seeded KB.
- **OpenAI & Vertex LLM Error, Truncation, Refusal & Context Recovery (`test_05`, `test_06`, `test_10`)**: `OpenAIModelAdapter` (`ChatOpenAI`) and `VertexAnthropicModelAdapter` (`ChatAnthropicVertex`) config validation, secret hygiene, `max_retries=0`, transient `429`/`5xx` backoff retries, `length`/`max_tokens` truncation & `content_filter`/`refusal` recovery, malformed tool-call self-correction, `MAX_CONTEXT_TOKENS` sliding-window trimming, and Opik callback forwarding.
- **Execution Limits, Cancellation & Worker Resilience (`test_04`, `test_05`)**: Server-enforced hard caps, `max_steps` (`MAX_STEPS_EXCEEDED`), `max_duration_seconds` (`TIMED_OUT`), duplicate-call doom-loop detection (`LOOP_DETECTED`), active/paused run cancellation, and stale-lease reclamation.
- **Live MongoDB Integration (`test_07`, `test_09`, `test_10`)**: Real PyMongo indexes, weighted `$text` search (including synonym recall & KB-miss parity), atomic job claiming, stale-lease reclaim, unique `idempotency_key` deduplication, SSE/ticket persistence, and `MongoDBSaver` checkpoint survival across restarts.

### Unit & Behavioral Tests (Zero Docker Required)

All behavioral tests drive the real FastAPI HTTP interface + deterministic `Worker.process_next_job()` drain over in-memory storage, including full live replay of every Postman collection folder:

```bash
uv run pytest -v -m "not integration"
```

Running `uv run pytest -v` executes the full suite and automatically skips `@pytest.mark.integration` tests if MongoDB is not reachable locally.

### Live MongoDB Integration Tests

Start MongoDB and execute the integration suite verifying real PyMongo indexes, `$text` search, atomic job claiming, stale-lease reclamation, unique `idempotency_key` deduplication, and `MongoDBSaver` checkpoint persistence across restarts:

```bash
docker compose up -d mongo
uv run pytest -v -m integration
```

*(Override the target MongoDB instance with `TEST_MONGODB_URI=mongodb://127.0.0.1:27017` if needed.)*

### Lint & Static Type Checks

```bash
uv run ruff check .
uv run mypy src
```

---

## 6. Import & Run the Postman Collection

1. Start the stack (`docker compose up --build`, works out of the box with `LLM_PROVIDER=mock`, `LLM_PROVIDER=openai`, or `LLM_PROVIDER=anthropic_vertex`).
2. In Postman, click **Import** and import both files:
   - [`postman/operations_assistant.postman_collection.json`](postman/operations_assistant.postman_collection.json)
   - [`postman/local.postman_environment.json`](postman/local.postman_environment.json)
3. Select the **Operations Assistant — Local** environment (`base_url = http://localhost:8000`).
4. Execute the six demo folders in order — test scripts automatically capture `run_id`, `thread_id`, `job_id`, `approval_id`, and `incident_id` and assert HTTP `202` / `200` status codes:
   - `01 - Health & Discovery`: health check + list runs, approvals, and incidents.
   - `02 - Diagnostic Happy Path & Trace`: `auth-service` investigation, ordered trace inspection, and live SSE stream (`GET /api/v1/runs/{run_id}/stream`).
   - `03 - Incident Approval Gate (Approve / Reject / Edit)`: `payments-api` approve + ticket inspection (`GET /api/v1/incidents/{incident_id}`) & operator adjustment (`PATCH /api/v1/incidents/{incident_id}`), `inventory-service` reject with feedback note, and `search-indexer` edit payload (`SEV2`) + incident/approval audit views.
   - `04 - Ask-Back Clarification & Multi-Turn Follow-Up`: ambiguous prompt → `WAITING_INPUT` → reply (`RESUME_INPUT`) → follow-up instruction on the same `thread_id` (`CONTINUE_RUN`).
   - `05 - Fault Injection & Resilience Demos`: `transient_error` retry recovery, `timeout`, `permanent_error` (fail-fast), and `malformed_output` (strict output validation).
   - `06 - Execution Limits & Cancellation`: `max_steps` (`MAX_STEPS_EXCEEDED`), `max_duration_seconds` (`TIMED_OUT`), and active/paused run cancellation (`CANCELLED`).

---

## 7. Optional Comet Opik Tracing

Opik tracing is disabled by default (`OPIK_ENABLED=false`) and operates as a safe no-op when disabled or in tests.

### Comet Cloud

```dotenv
OPIK_ENABLED=true
OPIK_API_KEY=<your-opik-api-key>
OPIK_WORKSPACE=<your-opik-workspace>
OPIK_PROJECT_NAME=ops-assistant-harness
OPIK_URL_OVERRIDE=
```

### Self-Hosted Open-Source Opik (Bundled in Docker Compose)

`docker compose up --build` starts a self-hosted Opik stack on **`http://localhost:5173`** and automatically wires `api` and `worker` with `OPIK_ENABLED=true` and `OPIK_URL_OVERRIDE=http://opik-frontend:5173/api` (override via `DOCKER_OPIK_ENABLED=false`, `OPIK_PORT`, or set `DOCKER_OPIK_URL_OVERRIDE=` empty to target Comet Cloud from Docker Compose). For local host-run `uv` processes targeting Docker Opik, set:

```dotenv
OPIK_ENABLED=true
OPIK_URL_OVERRIDE=http://localhost:5173/api
OPIK_PROJECT_NAME=ops-assistant-harness
OPIK_API_KEY=
OPIK_WORKSPACE=
```

When enabled, each LangGraph run attaches `OpikTracer` tagged with `ops-harness`, `job_type`, and `provider`, correlated by `run_id`, `job_id`, and `thread_id`, and flushes safely on completion.

---

## 8. Mock Dataset & HuggingFace Hub Publishing

The public mock dataset is published on HuggingFace Hub at **[https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset](https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset)** and also bundled locally under [`dataset/`](dataset/README.md) so the harness works offline with zero configuration. To re-publish or mirror it to your own HuggingFace Hub dataset repository:

```bash
HF_TOKEN=<your-hf-write-token> \
HF_DATASET_REPO=SonRobo/ops-assistant-mock-dataset \
  uv run python scripts/publish_hf_dataset.py
```

The script validates every row across all three JSONL splits (`knowledge_base.jsonl`, `services.jsonl`, `eval_scenarios.jsonl`) and verifies `dataset/README.md` before uploading.

Set `HF_DATASET_REPO=SonRobo/ops-assistant-mock-dataset` in `.env` so startup seeding and `uv run python scripts/seed_db.py` pull directly from HuggingFace Hub (falling back seamlessly to the local bundled JSONL files whenever offline).
