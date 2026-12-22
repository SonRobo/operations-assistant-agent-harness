# Operations Assistant Agent Harness — Technical Report

> **Companion Deliverables:** [Presentation Deck (PDF)](./PRESENTATION.pdf) · [PowerPoint (PPTX)](./PRESENTATION.pptx) · [Postman Collection](../postman/operations_assistant.postman_collection.json) & [Local Environment](../postman/local.postman_environment.json) · [Setup & Run Guide](../README.md) · [Public HuggingFace Dataset](https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset) ([Card](../dataset/README.md)) · [2x Live Demo Videos](./demos/)

## 1. Executive Summary & Design Philosophy

The **Operations Assistant Agent Harness** is an asynchronous, fault-tolerant execution harness for an AI operations assistant that investigates service telemetry, consults internal runbooks and SEV1–SEV4 severity policies, asks clarifying questions when operator prompts are underspecified, and escalates confirmed outages into incident tickets behind a strict human-in-the-loop (HITL) approval gate.

Rather than letting an LLM drive operational tools in an opaque, request-bound loop, the harness is built around five core engineering principles:

1. **Decoupled Asynchronous Execution (`202 Accepted` + Worker Queue)**: HTTP requests never block on multi-step LLM reasoning or human approvals. The FastAPI API writes durable run/job records to MongoDB and returns `202 Accepted`; an independent background worker process atomically claims jobs with lease heartbeats and stale-lease recovery.
2. **Explicit State Machine Over Black-Box Agents**: Execution is orchestrated by an explicit **LangGraph `StateGraph`** backed by durable MongoDB checkpointing (`MongoDBSaver`), making every limit check, malformed-response recovery step, read-before-side-effect isolation, and native human interrupt (`interrupt()` / `Command(resume=...)`) transparent and auditable.
3. **Defense-in-Depth Validation & Safety Controls**: Every tool enforces strict Pydantic v2 **input and output** schemas (`extra="forbid"`). Read-only tools enforce per-call timeouts and exponential backoff retries; side-effecting `create_incident` disables blind retries, re-verifies an `APPROVED` record at the tool seam itself, and deduplicates writes via an approval-bound `idempotency_key`.
4. **Full Observability by Default**: Both `api` and `worker` emit structured JSON logs correlated by `component`, `run_id`, `job_id`, `thread_id`, and `step`; every run builds a queryable ordered audit trail in MongoDB `execution_traces`; and optional **Comet Opik** tracing (`OpikTracer`) attaches cleanly to LangGraph runs with zero overhead when disabled.
5. **Deterministic Reproducibility**: A bundled multi-split mock dataset (publishable to HuggingFace Hub with automatic offline local fallback), per-run `debug_faults` fault injection, and a zero-key deterministic `mock` LLM adapter allow evaluators and CI to verify every happy path, approval branch, clarification flow, failure mode, and guardrail deterministically.

---

## 2. System Architecture & Process Topology

Docker Compose runs four core application services (`mongo`, `api`, `worker`, and `frontend`) alongside a bundled minimal self-hosted **Comet Opik** stack (`opik-frontend` on port `5173`, `opik-backend`, ClickHouse, MySQL, Redis, ZooKeeper, and MinIO) with no external message broker required for agent jobs. Both `api` and `worker` share the `ops_harness` Python package and wire dependencies through [`AppContainer`](../src/ops_harness/runtime.py), while `frontend` serves the React SPA on port `3000` via Nginx and reverse-proxies `/api/` (including unbuffered SSE `/stream`) to `api:8000`.

![System Architecture & Process Topology](./diagrams/01_system_architecture.png)

```mermaid
flowchart LR
    Operator["Operator Browser"] -->|"HTTP / SSE (port 3000)"| Frontend["React UI + Nginx (host :3000 -> frontend:80)"]
    Operator -->|"Inspect traces (port 5173)"| OpikUI["Self-Hosted Opik UI (opik-frontend:5173)"]
    Frontend -->|"/api/v1/* + SSE /stream"| API["FastAPI API Service (api:8000)"]
    Client["Postman / API Client / Swagger UI"] -->|"HTTP JSON & SSE /stream (202 / 200)"| API
    API -->|"CRUD runs/incidents, enqueue jobs, read & stream traces"| Mongo[("MongoDB 7 (mongo:27017)")]
    Worker["Background Worker Process (worker)"] <-->|"Atomic find_one_and_update claim + lease heartbeat"| Mongo
    Worker -->|"Drives thread_id"| Graph["LangGraph StateGraph (HarnessOrchestrator)"]
    Graph <-->|"Checkpoints & interrupt() resume"| Mongo
    Graph -->|"ModelAdapter (max_retries=0)"| LLM["ChatAnthropicVertex / ChatOpenAI / Mock ScriptedModelAdapter"]
    Graph -->|"ToolExecutor (Pydantic I/O + timeouts + retries + debug_faults)"| Tools["Ops Tools (get_service_status, search_knowledge_base, create_incident, ask_user)"]
    Tools <-->|"Read KB/services, write incidents"| Mongo
    Graph -.->|"OpikTracer callbacks (OPIK_ENABLED=true)"| OpikUI
    OpikUI -->|"Backend API + ClickHouse / MySQL / Redis / MinIO"| OpikBackend["opik-backend:8080"]
    HF["HuggingFace Hub Dataset (HF_DATASET_REPO) / Local JSONL Fallback"] -->|"Startup & on-demand idempotent seed"| Mongo
```

### Runtime Components

| Component | Entrypoint / Module | Responsibility |
| --- | --- | --- |
| **React Web UI (`frontend`)** | [`frontend/`](../frontend/src/App.tsx) / [`nginx.conf`](../frontend/nginx.conf) | Two-pane ChatGPT/Claude-style web interface (`http://localhost:3000`) providing **Chats** (collapsible date-grouped history, real-time SSE `/stream` tool disclosures, formatted Markdown & tables, inline ask-back reply, inline incident approval/edit/reject, follow-ups, and `Chat | Trace` toggle) and **Tickets** (`PATCH /api/v1/incidents/{incident_id}`). |
| **HTTP API (`api`)** | [`ops_harness.api.main`](../src/ops_harness/api/main.py) / [`create_app`](../src/ops_harness/api/app.py) | Validates request/response schemas (Pydantic v2), enforces server-side hard caps and legal state transitions (`409 Conflict` / `404 Not Found`), enqueues jobs, streams incremental SSE `/stream` updates, and serves runs, traces, approvals, incidents, and health views. |
| **Background Worker (`worker`)** | [`ops_harness.worker.main`](../src/ops_harness/worker/main.py) / [`Worker`](../src/ops_harness/worker/runner.py) | Polls MongoDB `jobs`, atomically claims `QUEUED` or expired `PROCESSING` jobs, renews active leases on a background heartbeat task, and delegates execution to `HarnessOrchestrator`. |
| **Harness Orchestrator** | [`HarnessOrchestrator`](../src/ops_harness/graph/orchestrator.py) | Compiles and invokes the explicit LangGraph `StateGraph`, manages `START_RUN`, `RESUME_APPROVAL`, `RESUME_INPUT`, and `CONTINUE_RUN` jobs, persists run transitions, and flushes optional Opik traces. |
| **Tool Registry & Executor** | [`ToolExecutor`](../src/ops_harness/tools/registry.py), [`invoke_with_faults`](../src/ops_harness/tools/faults.py) | Enforces strict input/output validation, per-call timeouts, read-only exponential backoff retries, side-effect non-retryable guards, and per-run fault injection. |
| **LLM Adapters** | [`VertexAnthropicModelAdapter`](../src/ops_harness/llm/vertex.py), [`OpenAIModelAdapter`](../src/ops_harness/llm/openai_compat.py), [`ScriptedModelAdapter`](../src/ops_harness/llm/scripted.py) | Uniform `ModelAdapter` interface supporting live Claude on Vertex AI (`ChatAnthropicVertex`, `max_retries=0`), OpenAI & OpenAI-compatible endpoints (`ChatOpenAI`, `max_retries=0`), and deterministic offline mock execution (`LLM_PROVIDER=mock`). |
| **Storage & Checkpointer** | [`MongoStorageBundle`](../src/ops_harness/storage/mongo.py), [`build_checkpointer`](../src/ops_harness/storage/checkpointer.py) | Async PyMongo persistence for all operational collections + `MongoDBSaver` checkpointing in production, with in-memory `InMemoryStorageBundle` + `MemorySaver` for fast zero-Docker unit tests. |

---

## 3. Explicit LangGraph `StateGraph` Design

### 3.1 Why Explicit LangGraph `StateGraph` Over LangChain `create_agent` & `deepagents`

The LangChain ecosystem offers three abstraction layers — **LangGraph (`StateGraph`)** as the low-level stateful runtime, **LangChain (`create_agent`)** as a ReAct loop configurable via middleware (`HumanInTheLoopMiddleware`, `ToolRetryMiddleware`, `ModelCallLimitMiddleware`, `SummarizationMiddleware`), and **`deepagents` (`create_deep_agent`)** as an opinionated prebuilt harness for long-horizon coding/research agents (bundling filesystem tools, `write_todos`, subagents, `SummarizationMiddleware`, and `interrupt_on` HITL).

This harness deliberately builds directly on an explicit **LangGraph `StateGraph`** ([`src/ops_harness/graph/orchestrator.py`](../src/ops_harness/graph/orchestrator.py)) for three engineering reasons:

1. **Right-Sized Scope Without Tool Bloat (vs. `deepagents`)**: `deepagents` excels for open-ended coding or research tasks that need workspace filesystem tools (`ls`/`read_file`/`write_file`/`grep`), task planning (`write_todos`), and delegated subagents. For a focused 3-tool SRE assistant (`get_service_status`, `search_knowledge_base`, `create_incident`), bundling ~8–10 extra tools inflates system-prompt tokens and distracts tool selection unless explicitly stripped back out.
2. **Explicit Control Flow Over Nested Middleware (vs. LangChain `create_agent`)**: While plain LangChain middleware can cover basic step limits, retries, and generic HITL pauses, our operations harness enforces tightly coupled, domain-specific invariants — **bidirectional Pydantic v2 tool *output* validation**, **asymmetric retry policy** (read-only backoff clamped to wall-clock `deadline_at`, zero blind retries on `create_incident`, independent tool-seam `APPROVED` re-check), **provider refusal & `max_tokens`/`length` truncation self-healing**, **normalized doom-loop breaking (`LOOP_DETECTED`)**, **mixed-batch read-before-write deferral**, **cooperative mid-run cancellation**, and **MongoDB-synced `approvals` / monotonic `execution_traces` (`seq` for SSE)**. Implementing all of these via stacked `before_model` / `wrap_model_call` / `wrap_tool_call` middleware scatters control flow across opaque hooks; modeling them as six explicit nodes keeps every branch auditable, testable, and visible in Opik's execution graph.
3. **Full Runtime Benefits With Zero Unused Abstractions**: Using `StateGraph` directly preserves LangGraph's core durability primitives — `MongoDBSaver` checkpointing, native `interrupt()` / `Command(resume=...)` across worker restarts, and `thread_id` multi-turn persistence — while keeping the entire control plane transparent in ~60 lines of graph wiring.

### 3.2 Graph Topology & Transitions

The compiled `StateGraph[AgentGraphState]` contains six explicit nodes matching [`HarnessOrchestrator._compile_graph`](../src/ops_harness/graph/orchestrator.py) 1-for-1:

![Explicit LangGraph StateGraph Execution Loop & Guardrails](./diagrams/02_agent_stategraph_flow.png)

```mermaid
flowchart TD
    StartNode(("START")) --> CheckLimits["check_limits\n(cancel, deadline_at, max_steps)"]
    CheckLimits -->|"within limits"| CallLLM["call_llm\n(ModelAdapter, reasoning, validation, doom-loop)"]
    CheckLimits -->|"CANCELLED / TIMED_OUT / MAX_STEPS_EXCEEDED"| EndNode(("END"))

    CallLLM -->|"malformed response or invalid tool args"| RecoverMalformed["recover_malformed\n(llm_malformed trace + corrective reprompt)"]
    CallLLM -->|"has read-only tool calls"| ExecuteRead["execute_read_tools\n(Pydantic I/O + timeout + backoff retries)"]
    CallLLM -->|"ask_user call(s) (no read calls)"| AskUserGate["ask_user_gate\n(WAITING_INPUT + interrupt / Command resume)"]
    CallLLM -->|"only create_incident call(s)"| ApprovalGate["approval_and_incident_gate\n(WAITING_APPROVAL + interrupt / Command resume)"]
    CallLLM -->|"final answer OR LOOP_DETECTED / TIMED_OUT"| EndNode

    RecoverMalformed -->|"attempt <= max_malformed_retries"| CheckLimits
    RecoverMalformed -->|"retries exhausted -> FAILED (MALFORMED_LLM_RESPONSE) or CANCELLED"| EndNode

    ExecuteRead -->|"deferred ask_user call(s)"| AskUserGate
    ExecuteRead -->|"deferred create_incident call(s)"| ApprovalGate
    ExecuteRead -->|"all calls completed"| CheckLimits
    ExecuteRead -->|"cancelled or TIMED_OUT mid-batch"| EndNode

    AskUserGate -->|"more ask_user calls"| AskUserGate
    AskUserGate -->|"deferred create_incident call(s)"| ApprovalGate
    AskUserGate -->|"operator replied -> ToolMessage"| CheckLimits
    AskUserGate -->|"cancelled / terminal"| EndNode

    ApprovalGate -->|"more create_incident calls"| ApprovalGate
    ApprovalGate -->|"approved/edited executed OR rejected feedback"| CheckLimits
    ApprovalGate -->|"cancelled / terminal"| EndNode
```

### 3.3 Persisted Graph State & Run Lifecycle

[`AgentGraphState`](../src/ops_harness/graph/state.py) stores `messages` (LangGraph `add_messages` reducer), `run_id`, `job_id`, `thread_id`, `step_count`, `max_steps`, `tool_timeout_seconds`, `started_at`, `deadline_at`, `malformed_retry_count`, `max_malformed_retries`, `malformed_feedback`, `tool_call_history`, `pending_tool_calls`, `turn_reasoning`, `latest_reasoning`, `final_response`, `status`, `error`, `usage`, and `debug_faults`.

Runs transition across nine canonical [`RunStatus`](../src/ops_harness/domain/enums.py) states:
- **Active / Queued**: `QUEUED`, `RUNNING`
- **Human-in-the-Loop Paused**: `WAITING_APPROVAL`, `WAITING_INPUT`
- **Terminal**: `COMPLETED` (continuable via `POST /api/v1/runs/{run_id}/input` → `CONTINUE_RUN`), `FAILED`, `TIMED_OUT`, `MAX_STEPS_EXCEEDED`, `CANCELLED`

Invalid state transitions (for example approving a run not in `WAITING_APPROVAL`, submitting input while `RUNNING`, or cancelling an already `COMPLETED` run) are rejected atomically with **`409 Conflict`** (`INVALID_STATE_TRANSITION`).

---

## 4. MongoDB Database Design & ERD

All operational records and LangGraph checkpoints reside in a single MongoDB database (`MONGODB_DB_NAME`, default `ops_harness`). Operational collections use `pymongo.AsyncMongoClient` ([`MongoStorageBundle`](../src/ops_harness/storage/mongo.py)), while LangGraph checkpoint collections (`checkpoints`, `checkpoint_writes`) use `langgraph-checkpoint-mongodb`'s `MongoDBSaver` with a dedicated synchronous `pymongo.MongoClient` ([`build_checkpointer`](../src/ops_harness/storage/checkpointer.py)), since `langgraph-checkpoint-mongodb==0.5.x` delegates async checkpoint operations through an executor over a sync client.

### 4.1 Entity-Relationship Diagram

![MongoDB 10-Collection Data Model & Integrity Architecture](./diagrams/04_mongodb_erd.png)

```mermaid
erDiagram
    runs ||--o{ jobs : "enqueues"
    runs ||--o{ execution_traces : "emits"
    runs ||--|| trace_counters : "allocates_seq"
    runs ||--o{ approvals : "gates"
    runs ||--o{ incidents : "creates"
    approvals ||--o| incidents : "authorizes_1_to_1"
    runs ||--o{ checkpoints : "persists_thread_id"
    checkpoints ||--o{ checkpoint_writes : "records_pending_writes"

    runs {
        string _id PK "run_id"
        string thread_id "LangGraph thread identifier"
        string objective
        string status "QUEUED|RUNNING|WAITING_APPROVAL|WAITING_INPUT|COMPLETED|FAILED|TIMED_OUT|MAX_STEPS_EXCEEDED|CANCELLED"
        object config "max_steps, max_duration_seconds, tool_timeout_seconds"
        object debug_faults
        string latest_reasoning
        string final_response
        string pending_approval_id FK
        object pending_question
        int step_count
        object usage "tokens, llm_calls, tool_calls, total_latency_ms"
        object error
        datetime created_at
        datetime updated_at
        datetime completed_at
    }

    jobs {
        string _id PK "job_id"
        string run_id FK
        string job_type "START_RUN|RESUME_APPROVAL|RESUME_INPUT|CONTINUE_RUN"
        object payload
        string status "QUEUED|PROCESSING|COMPLETED|FAILED|CANCELLED"
        string worker_id
        datetime locked_at
        datetime lease_expires_at
        int attempts
        object error
        datetime created_at
        datetime updated_at
    }

    execution_traces {
        string _id PK "trace_id"
        string run_id FK
        string job_id FK
        int seq UK "monotonic per run_id"
        int step
        string event_type
        datetime timestamp
        float duration_ms
        string reasoning
        string tool_name
        object input_payload
        object output_payload
        int attempt
        object usage
        object error
    }

    trace_counters {
        string _id PK "run_id"
        int seq "atomic $inc counter"
    }

    approvals {
        string _id PK "approval_id"
        string run_id FK
        string thread_id
        string tool_call_id
        string tool_name
        object proposed_args
        object edited_args
        object final_args
        string idempotency_key UK "idem_inc_<sha256[:24]>"
        string reasoning
        string status "PENDING|APPROVED|REJECTED|CANCELLED"
        string reviewer
        string decision_note
        datetime created_at
        datetime decided_at
    }

    incidents {
        string _id PK "incident_id"
        string run_id FK
        string approval_id FK
        string idempotency_key UK "matches approval.idempotency_key"
        string title
        string description
        string severity "SEV1|SEV2|SEV3|SEV4"
        string status "OPEN|ACKNOWLEDGED|MITIGATED|RESOLVED"
        string notes
        datetime created_at
        datetime updated_at
    }

    knowledge_base {
        string _id PK "doc_id"
        string title
        string service
        string category
        array tags
        string content
        datetime updated_at
    }

    services {
        string _id PK "lowercased service_name"
        string service_name UK
        string status "healthy|degraded|outage|maintenance"
        string owner_team
        float latency_p95_ms
        float error_rate_pct
        float uptime_24h_pct
        array dependencies
        array recent_deployments
        string notes
        datetime updated_at
    }

    checkpoints {
        string thread_id
        string checkpoint_ns
        string checkpoint_id
        string parent_checkpoint_id
        binary checkpoint
        binary metadata
    }

    checkpoint_writes {
        string thread_id
        string checkpoint_ns
        string checkpoint_id
        string task_id
        int idx
        string channel
        binary value
    }
```

### 4.2 Collections & Indexes Reference

All indexes are created idempotently on process startup via [`MongoStorageBundle.ensure_indexes`](../src/ops_harness/storage/mongo.py) and [`CheckpointerHandle.ensure_indexes`](../src/ops_harness/storage/checkpointer.py):

| Collection | Primary Key (`_id`) | Indexes | Purpose & Integrity Guarantee |
| --- | --- | --- | --- |
| `runs` | `run_id` (`run_<hex>`) | `(status, created_at DESC)`, `(thread_id)` | Durable run state, fast status-filtered newest-first listing, atomic status transitions (`update_run_if_status`). |
| `jobs` | `job_id` (`job_<hex>`) | `(status, lease_expires_at, created_at)`, `(run_id)` | Atomic FIFO queue claiming and stale-lease reclamation without an external broker. |
| `execution_traces` | `trace_id` (`trc_<hex>`) | `(run_id, seq)` **unique** | Strictly ordered audit log per run across multiple worker jobs/resumes. |
| `trace_counters` | `run_id` | Default `_id` unique | Atomic `$inc` sequence generator (with `DuplicateKeyError` concurrent upsert retry) guaranteeing gap-free unique `seq` numbers. |
| `approvals` | `approval_id` (`apr_<hex>`) | `(idempotency_key)` **unique**, `(run_id, status)` | Exactly one approval record per gated tool call even when LangGraph re-executes pre-interrupt code on `Command(resume=...)`. |
| `incidents` | `incident_id` (`inc_<hex>`) | `(idempotency_key)` **unique**, `(run_id)` | Strictly at-most-once incident creation bound to the approval's `idempotency_key`. |
| `knowledge_base` | `doc_id` | Weighted text index `kb_text_search` (`title: 10, service: 8, tags: 6, category: 4, content: 2`) | Relevance-ranked full-text runbook/policy search with regex fallback for hyphenated identifiers (e.g. `payments-api`). |
| `services` | lowercased `service_name` | `(service_name)` **unique** | Case-insensitive live service telemetry lookup. |
| `checkpoints` | MongoDB ObjectId | `(thread_id, checkpoint_ns, checkpoint_id DESC)` **unique** | LangGraph `MongoDBSaver` durable thread snapshots across pauses and restarts. |
| `checkpoint_writes` | MongoDB ObjectId | `(thread_id, checkpoint_ns, checkpoint_id DESC, task_id, idx)` **unique** | LangGraph `MongoDBSaver` in-flight node write log for fault-tolerant resume. |

### 4.3 Concurrency, Leasing & Idempotency Mechanics

- **Atomic Job Claiming & Stale-Lease Recovery**: [`claim_next_job`](../src/ops_harness/storage/mongo.py) executes a single atomic `find_one_and_update` matching `{"$or": [{"status": "QUEUED"}, {"status": "PROCESSING", "lease_expires_at": {"$lte": now}}]}` sorted by `created_at ASC`, setting `status="PROCESSING"`, `worker_id`, `locked_at`, `lease_expires_at = now + WORKER_LEASE_SECONDS`, and `$inc: {"attempts": 1}`. Active workers renew their lease every `WORKER_HEARTBEAT_SECONDS`. If a worker crashes mid-run, another worker automatically reclaims the job once its lease expires.
- **Deterministic Approval & Incident Idempotency**: [`build_incident_idempotency_key`](../src/ops_harness/tools/incident_tool.py) hashes `(run_id, thread_id, tool_name, call_id)` plus `job_id` (when present) with SHA-256 (`idem_inc_<24-hex>`), falling back to `step:{step}:{canonical_args}` for `call_id` when `tool_call_id` is absent. Both `approvals.idempotency_key` and `incidents.idempotency_key` carry unique indexes, and both `create_approval` and `create_incident` catch `DuplicateKeyError` and return the existing record — making graph resume re-execution and crash-reclaimed worker replays completely idempotent while keeping follow-up `CONTINUE_RUN` incident proposals distinct.

---

## 5. Asynchronous Human-in-the-Loop Sequence Flows

![Async Human-in-the-Loop (HITL) Execution & Resume Flows](./diagrams/03_hitl_approval_sequence.png)

```mermaid
sequenceDiagram
    autonumber
    actor Operator
    participant API as FastAPI API
    participant Mongo as MongoDB (runs, jobs, approvals, incidents, checkpoints)
    participant Worker as Background Worker + LangGraph
    participant LLM as ModelAdapter

    Note over Operator,LLM: Flow A — Outage Escalation & Human Approval Gate (Approve / Reject / Edit)
    Operator->>API: POST /api/v1/runs {objective: "Investigate payments-api outage & create incident"}
    API->>Mongo: Insert Run(QUEUED) + Job(START_RUN, QUEUED)
    API-->>Operator: 202 Accepted {run_id, job_id, thread_id}

    Worker->>Mongo: find_one_and_update claim Job(PROCESSING, lease_expires_at)
    Worker->>LLM: Turn 1 (check_limits -> call_llm)
    LLM-->>Worker: Tool calls: get_service_status("payments-api"), search_knowledge_base(...)
    Worker->>Mongo: execute_read_tools + append execution_traces
    Worker->>LLM: Turn 2 (observations)
    LLM-->>Worker: Tool call: create_incident(title, description, severity="SEV1")
    Worker->>Mongo: approval_and_incident_gate: validate input, insert Approval(PENDING, idempotency_key), Run(WAITING_APPROVAL)
    Worker->>Mongo: LangGraph interrupt() saves checkpoint; mark Job(COMPLETED)

    Operator->>API: GET /api/v1/runs/{run_id}
    API-->>Operator: 200 OK {status: "WAITING_APPROVAL", pending_approval: {approval_id, proposed_args}}

    Operator->>API: POST /api/v1/runs/{run_id}/approval {decision: "approve" | "reject" | "edit", edited_args?, note?}
    API->>Mongo: Validate edit args; atomic Run(WAITING_APPROVAL -> QUEUED); insert Job(RESUME_APPROVAL)
    API-->>Operator: 202 Accepted {run_id, job_id, approval_id, decision}

    Worker->>Mongo: Claim Job(RESUME_APPROVAL); invoke graph with Command(resume=decision)
    alt decision is approve or edit
        Worker->>Mongo: Mark Approval(APPROVED, final_args); ToolExecutor re-verifies APPROVED + inserts Incident(idempotency_key)
    else decision is reject
        Worker->>Mongo: Mark Approval(REJECTED, note); return structured rejection ToolMessage (zero incidents created)
    end
    Worker->>LLM: Final turn (incident result or rejection feedback)
    LLM-->>Worker: Final operational summary + <analysis> rationale
    Worker->>Mongo: Update Run(COMPLETED), trace(run_completed), Job(COMPLETED)

    Note over Operator,LLM: Flow B — Ask-Back Clarification (WAITING_INPUT) & Multi-Turn Follow-Up (CONTINUE_RUN)
    Operator->>API: POST /api/v1/runs {objective: "Things seem slow right now"}
    API-->>Operator: 202 Accepted {run_id, thread_id}
    Worker->>Mongo: ask_user_gate: persist pending_question, Run(WAITING_INPUT), interrupt()
    Operator->>API: POST /api/v1/runs/{run_id}/input {message: "Please check checkout-service."}
    API->>Mongo: Atomic Run(WAITING_INPUT -> QUEUED); insert Job(RESUME_INPUT)
    API-->>Operator: 202 Accepted {job_type: "RESUME_INPUT"}
    Worker->>Mongo: Command(resume=message) -> inspect checkout-service -> Run(COMPLETED)
    Operator->>API: POST /api/v1/runs/{run_id}/input {message: "Also check payments-api."}
    API->>Mongo: Atomic Run(COMPLETED -> QUEUED); insert Job(CONTINUE_RUN, same thread_id)
    API-->>Operator: 202 Accepted {job_type: "CONTINUE_RUN", thread_id}
    Worker->>Mongo: Continue persisted thread_id -> inspect payments-api -> Run(COMPLETED)
```

---

## 6. Tool Validation, Fault Injection & Safety Controls

### 6.1 Registered Tools & Strict Schema Policies

Every tool is registered in [`ToolRegistry`](../src/ops_harness/tools/registry.py) with strict Pydantic v2 `input_model` and `output_model` (`ConfigDict(extra="forbid")`), executed exclusively through [`ToolExecutor`](../src/ops_harness/tools/registry.py):

| Tool Name | Category | Retry Policy | Approval Gate | Validated Input / Output Contract |
| --- | --- | --- | --- | --- |
| `search_knowledge_base` | `read_only` | Up to `TOOL_MAX_RETRIES` with exponential backoff (`base * 2^(attempt-1)`) on transient errors & timeouts | No | Input: `query` (1–500 non-blank), `limit` (1–20 int, rejects bool). Output: `query`, `total_hits == len(hits)`, ranked `KnowledgeBaseHit` list. |
| `get_service_status` | `read_only` | Up to `TOOL_MAX_RETRIES` with exponential backoff on transient errors & timeouts | No | Input: `service_name` (1–120 non-blank). Output: `found`, `status` (`healthy`/`degraded`/`outage`/`maintenance`/`not_found`), telemetry invariants enforced by `@model_validator`, plus `available_services` when not found. |
| `create_incident` | `side_effecting` | **Zero blind retries** (`retryable=False`); relies on `idempotency_key` | **Yes** (`WAITING_APPROVAL` + tool-seam check) | Input: `title` (1–200), `description` (1–4000), `severity` (`SEV1`–`SEV4`). Output: `incident_id`, `run_id`, `approval_id`, `idempotency_key`, `title`, `description`, `severity`, `status`, `created_at`, `deduplicated`. |
| `ask_user` | `human_input` | Not retryable | Handled by `ask_user_gate` (`WAITING_INPUT`) | Input: `question` (1–1000), optional `context`, optional `suggested_options` (≤10). Output: `question`, non-blank `answer`, `context`, `suggested_options`. |

### 6.2 Per-Run Deterministic Fault Injection (`debug_faults`)

`POST /api/v1/runs` accepts an optional `debug_faults` map keyed by tool name (`FaultRule`: `mode`, `fail_times`, `delay_seconds`, `error_message`), intercepted cleanly by [`invoke_with_faults`](../src/ops_harness/tools/faults.py):

| `mode` | Simulated Failure | Expected Harness Behavior |
| --- | --- | --- |
| `transient_error` | Raises `TransientToolError` for the first `fail_times` attempts, then delegates to the real handler. | Read-only tools emit `tool_retry` events with exponential backoff and recover transparently on attempt `fail_times + 1`. |
| `timeout` | Sleeps `delay_seconds` (default `timeout_seconds + 1s`) to exceed per-tool timeout. | Read-only tools retry up to `TOOL_MAX_RETRIES`, then emit `tool_error` (`TOOL_EXECUTION_ERROR`) and feed structured error back to the LLM without crashing the worker. Side-effecting `create_incident` fails fast after attempt 1. |
| `permanent_error` | Raises `PermanentToolError` immediately. | Fails fast on attempt 1 (zero `tool_retry` events), logs `tool_error`, and returns structured failure observation to the LLM. |
| `malformed_output` | Returns a schema-violating JSON dict (`{"corrupted": true, ...}`). | Rejected by `ToolExecutor`'s Pydantic v2 output validation (`TOOL_VALIDATION_ERROR`, `stage="output"`), logged in traces, and surfaced cleanly to the LLM. |

### 6.3 Safety & Guardrail Summary

- **Server-Side Hard Caps**: Per-run `config` overrides (`max_steps`, `max_duration_seconds`, `tool_timeout_seconds`) are silently clamped to `HARD_MAX_STEPS`, `HARD_MAX_DURATION_SECONDS`, and `HARD_TOOL_TIMEOUT_SECONDS` in [`routes_runs.py`](../src/ops_harness/api/routes_runs.py).
- **Malformed LLM Self-Correction**: Unrecognized tool names, invalid tool argument schemas, unclosed `<analysis>` tags (plus backwards-compatible `<reasoning>`/`<thought>`), truncated tag fragments, empty responses, and broken JSON trigger `recover_malformed`, logging `llm_malformed` and injecting corrective guidance up to `MAX_MALFORMED_RETRIES`; exhaustion fails cleanly with `FAILED` (`MALFORMED_LLM_RESPONSE`).
- **Duplicate-Call Doom-Loop Guard**: Calling the exact same `(tool_name, canonical_args)` `DOOM_LOOP_THRESHOLD` times halts immediately with `FAILED` (`LOOP_DETECTED`) and records `limit_reached`.
- **Tool-Seam Approval Enforcement**: Even if code attempted to invoke `_create_incident` directly without traversing `approval_and_incident_gate`, [`incident_tool.py`](../src/ops_harness/tools/incident_tool.py) verifies non-empty `approval_id`, matching `run_id` and `tool_name`, `approval.status == APPROVED`, and exact equality between the approved payload and submitted arguments (`APPROVAL_REQUIRED`).
- **Explicit LLM Timeout, Transient Retry & Context-Window Trimming**: [`VertexAnthropicModelAdapter`](../src/ops_harness/llm/vertex.py) (`ChatAnthropicVertex(..., max_retries=0)`) and [`OpenAIModelAdapter`](../src/ops_harness/llm/openai_compat.py) (`ChatOpenAI(..., max_retries=0)`) disable SDK-hidden retries so all timeouts (`min(llm_timeout_seconds, remaining_run_budget)`), bounded exponential backoff retries on transient provider errors (`408`/`429`/`500`/`502`/`503`/`529`, `LLM_MAX_RETRIES`), truncation/refusal recovery (`stop_reason="max_tokens"` / `"refusal"`, mapped from OpenAI `finish_reason="length"` / `"content_filter"` and modern `message.refusal` / refusal blocks), and sliding-window conversation trimming (`MAX_CONTEXT_TOKENS`, preserving `SystemMessage`, `HumanMessage` boundaries, and atomic `AIMessage` + `ToolMessage` pairs) remain strictly under harness control.
- **Structured Observability**: Every trace event (`run_started`, `llm_call`, `llm_malformed`, `tool_call`, `tool_retry`, `tool_error`, `approval_requested`, `approval_decided`, `input_requested`, `input_received`, `limit_reached`, `run_cancelled`, `run_completed`, `run_failed`) is persisted in MongoDB `execution_traces` and mirrored to JSON logs and optional Comet Opik spans.

---

## 7. Technology Stack

Exact dependency ranges declared in [`pyproject.toml`](../pyproject.toml):

| Layer | Technology | Version Constraint | Role |
| --- | --- | --- | --- |
| **Runtime & Packaging** | Python / `uv` + `hatchling` | `>=3.12,<3.13` | Modern typed async Python runtime with reproducible `uv.lock` builds. |
| **HTTP API** | FastAPI + Uvicorn (`standard`) | `fastapi>=0.115,<1.0`, `uvicorn[standard]>=0.32` | Async REST API, OpenAPI/Swagger UI (`/docs`), lifespan lifecycle management. |
| **Validation & Config** | Pydantic v2 + `pydantic-settings` + `python-dotenv` | `pydantic>=2.10,<3.0`, `pydantic-settings>=2.6`, `python-dotenv>=1.0` | Strict I/O schemas (`extra="forbid"`), domain models, typed `.env` loading. |
| **Agent Orchestration** | LangGraph + `langchain-core` | `langgraph>=1.0`, `langchain-core>=1.0` | Explicit `StateGraph`, message reducers, native `interrupt()` / `Command(resume=...)`. |
| **Database & Checkpointing** | MongoDB 7 + PyMongo + `langgraph-checkpoint-mongodb` | `mongo:7`, `pymongo>=4.18.2`, `langgraph-checkpoint-mongodb>=0.5` | Operational collections, atomic job queue, weighted text search, durable checkpoints. |
| **Production LLMs** | `langchain-google-vertexai` + `anthropic[vertex]`, `langchain-openai` + `httpx` | `langchain-google-vertexai>=3.0`, `anthropic[vertex]>=2.0`, `langchain-openai>=1.0`, `httpx>=0.28` | `ChatAnthropicVertex` for Claude models on Vertex AI / custom gateway; `ChatOpenAI` for OpenAI and OpenAI-compatible APIs (OpenRouter, LiteLLM, vLLM, Ollama); async HTTP transport (`httpx`). |
| **LLM Observability** | Comet Opik | `opik>=2.0` | Optional `OpikTracer` LangGraph callback (Comet Cloud & self-hosted) with no-op fallback. |
| **Mock Dataset Hub** | `huggingface-hub` | `huggingface-hub>=2.0` | Public HuggingFace dataset publishing & HF-first loading with local fallback. |
| **Testing & Quality** | `pytest`, `pytest-asyncio`, `httpx` *(runtime)*, `httpx2`, `pyyaml`, `ruff`, `mypy` | `pytest>=9.0`, `pytest-asyncio>=1.0`, `httpx>=0.28`, `httpx2>=2.0`, `pyyaml>=6.0`, `ruff>=0.15`, `mypy>=2.0` | Single-seam ASGI + worker testing, live MongoDB integration tests, Compose YAML & mocked Vertex/OpenAI transport tests, linting, strict typing. |
| **Frontend UI** | React 19 + TypeScript 5.7 + Vite 6 + Nginx | `node:22-alpine` → `nginx:alpine` | Clean **Chat with History** + **Master–Detail Tickets** UI (`http://localhost:3000`) with live SSE activity stepper, formatted Markdown/tables, and inline ticket adjustment. |
| **Containers** | Docker & Docker Compose | `python:3.12-slim`, `mongo:7`, `nginx:alpine`, Opik OSS stack | App services (`mongo`, `api`, `worker`, `frontend`) plus bundled self-hosted Comet Opik (`opik-frontend` on `:5173`, `opik-backend`, ClickHouse, MySQL, Redis, ZooKeeper, MinIO) tuned for local Docker Desktop RAM. |

---

## 8. Environment Variables Reference

All configuration fields are defined in [`Settings`](../src/ops_harness/config.py) and templated safely in [`.env.example`](../.env.example). **Never commit real credentials** — keep real tokens exclusively in a gitignored local `.env` file.

### 8.1 App, Storage & Worker Settings

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `STORAGE_BACKEND` | `mongo` | No | Persistence backend: `mongo` (Docker/production) or `memory` (single-process offline tests). |
| `MONGODB_URI` | `mongodb://localhost:27017` | When `STORAGE_BACKEND=mongo` | MongoDB connection URI for local host execution. |
| `MONGODB_DB_NAME` | `ops_harness` | No | MongoDB database name storing operational collections and LangGraph checkpoints. |
| `LOG_LEVEL` | `INFO` | No | Structured JSON log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `API_HOST` | `0.0.0.0` | No | Bind host for the Uvicorn FastAPI server. |
| `API_PORT` | `8000` | No | Bind port for the Uvicorn FastAPI server (also maps host port in Docker Compose). |
| `API_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173` | No | Comma-separated browser origins permitted by FastAPI `CORSMiddleware` for frontend requests and SSE streams. |
| `WORKER_POLL_INTERVAL_SECONDS` | `0.5` | No | Idle polling interval (seconds) between MongoDB `jobs` queue checks. |
| `WORKER_LEASE_SECONDS` | `60` | No | Lease duration (seconds) before an unresponsive worker's job is reclaimed. |
| `WORKER_HEARTBEAT_SECONDS` | `15.0` | No | Background heartbeat cadence (seconds) extending an active job's lease. |

### 8.2 Guardrails, Retries & Hard Caps

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `DEFAULT_MAX_STEPS` | `12` | No | Default maximum LLM turns per run when not overridden in `POST /api/v1/runs`. |
| `HARD_MAX_STEPS` | `30` | No | Server-enforced ceiling capping any client-requested `config.max_steps`. |
| `DEFAULT_MAX_DURATION_SECONDS` | `120.0` | No | Default wall-clock budget (seconds) per run/resume turn. |
| `HARD_MAX_DURATION_SECONDS` | `300.0` | No | Server-enforced ceiling capping client-requested `config.max_duration_seconds`. |
| `DEFAULT_TOOL_TIMEOUT_SECONDS` | `10.0` | No | Default per-tool-call timeout (seconds). |
| `HARD_TOOL_TIMEOUT_SECONDS` | `30.0` | No | Server-enforced ceiling capping client-requested `config.tool_timeout_seconds`. |
| `TOOL_MAX_RETRIES` | `2` | No | Retry budget for transient errors/timeouts on `read_only` tools (side effects never retry). |
| `TOOL_RETRY_BASE_DELAY_SECONDS` | `0.25` | No | Base exponential backoff delay (seconds): `base * 2^(attempt - 1)`. |
| `MAX_MALFORMED_RETRIES` | `2` | No | Self-correction reprompt budget before failing with `MALFORMED_LLM_RESPONSE`. |
| `DOOM_LOOP_THRESHOLD` | `3` | No | Repeated identical `(tool_name, canonical_args)` count triggering `LOOP_DETECTED`. |
| `LLM_TIMEOUT_SECONDS` | `45.0` | No | Hard timeout (seconds) per individual LLM invocation. |
| `LLM_MAX_RETRIES` | `2` | No | Bounded retry budget for transient LLM provider errors (HTTP 408/429/500/502/503/529, connection drops). |
| `LLM_RETRY_BASE_DELAY_SECONDS` | `0.5` | No | Base exponential backoff delay (seconds) for transient LLM provider retries, clamped to run deadline. |
| `MAX_CONTEXT_TOKENS` | `16000` | No | Sliding-window token threshold for trimming older conversation turns sent to the LLM while preserving `SystemMessage`, `HumanMessage` boundaries, and atomic tool-call pairs (full history remains in checkpoints). |

### 8.3 LLM Provider (`mock` vs `anthropic_vertex` vs `openai`)

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | `mock` | No | `mock` (zero-key deterministic adapter), `anthropic_vertex` (`ChatAnthropicVertex`), or `openai` (`ChatOpenAI` for OpenAI and OpenAI-compatible APIs). |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-5@20250929` | When `anthropic_vertex` | Vertex AI Claude model identifier. |
| `ANTHROPIC_VERTEX_PROJECT_ID` | *(blank)* | When `anthropic_vertex` | GCP project ID hosting Vertex AI (e.g. `<your-gcp-project-id>`). |
| `CLOUD_ML_REGION` | `global` | When `anthropic_vertex` | Vertex AI location/region (e.g. `global`, `us-east5`, `europe-west1`). |
| `ANTHROPIC_VERTEX_BASE_URL` | *(blank)* | Optional | Custom Vertex AI HTTP(S) gateway base URL (e.g. `https://<your-gateway-host>`). |
| `ANTHROPIC_AUTH_TOKEN` | *(blank)* | Optional | Bearer token for custom gateway (leave blank to use GCP Application Default Credentials). |
| `OPENAI_API_KEY` | *(blank)* | When `openai` (unless `OPENAI_BASE_URL` is set) | OpenAI or OpenAI-compatible API key (`repr=False`); may be left blank for keyless local servers (e.g., Ollama/vLLM) when `OPENAI_BASE_URL` is configured. |
| `OPENAI_MODEL` | `gpt-4o-mini` | When `openai` | OpenAI or OpenAI-compatible model identifier (e.g. `gpt-4o-mini`, `gpt-4.1-mini`, `llama3.2`). |
| `OPENAI_BASE_URL` | *(blank)* | Optional | Optional custom OpenAI-compatible HTTP(S) gateway URL (e.g. `https://openrouter.ai/api/v1` or `http://localhost:11434/v1`). Leave blank for official OpenAI API. |

### 8.4 Optional Comet Opik Observability

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `OPIK_ENABLED` | `false` | No | Set `true` to attach `OpikTracer` to LangGraph runs; safe no-op when `false`. |
| `OPIK_API_KEY` | *(blank)* | For Comet Cloud | Comet Cloud API key (leave blank for local self-hosted Opik). |
| `OPIK_WORKSPACE` | *(blank)* | For Comet Cloud | Comet Cloud workspace slug (leave blank for self-hosted Opik). |
| `OPIK_PROJECT_NAME` | `ops-assistant-harness` | No | Opik project name grouping harness traces. |
| `OPIK_URL_OVERRIDE` | *(blank)* | For Self-Hosted | Self-hosted Opik API URL (e.g. `http://localhost:5173/api`). |

### 8.5 Operational Dataset Seeding, HuggingFace Publishing & Test Overrides

| Variable | Default | Required | Description |
| --- | --- | --- | --- |
| `SEED_ON_STARTUP` | `true` | No | Idempotently seed `knowledge_base` and `services` on API/worker startup. |
| `HF_DATASET_REPO` | *(blank)* | Optional | Public or private HuggingFace dataset repo ID (e.g. `SonRobo/ops-assistant-mock-dataset`). When blank or unreachable, seeds automatically from local `dataset/*.jsonl`. |
| `HF_TOKEN` | *(blank)* | For publishing / private repos | HuggingFace write/read token consumed by [`scripts/publish_hf_dataset.py`](../scripts/publish_hf_dataset.py) or private repo downloads. |
| `DOCKER_MONGODB_URI` *(Compose only)* | `mongodb://mongo:27017` | No | Optional override in [`docker-compose.yml`](../docker-compose.yml) allowing host `.env` to keep `localhost`. |
| `FRONTEND_PORT` *(Compose only)* | `3000` | No | Host port mapped to the Nginx React UI container in [`docker-compose.yml`](../docker-compose.yml). |
| `OPIK_PORT` *(Compose only)* | `5173` | No | Host port mapped to the bundled self-hosted `opik-frontend` UI (`http://localhost:5173`). |
| `DOCKER_OPIK_ENABLED` *(Compose only)* | `true` | No | Enables live Opik tracing inside Docker Compose `api` and `worker` containers (`false` disables). |
| `DOCKER_OPIK_URL_OVERRIDE` *(Compose only)* | `http://opik-frontend:5173/api` | No | Internal Docker URL used by `api` and `worker` to send LangGraph spans to self-hosted Opik. |
| `TEST_MONGODB_URI` *(Integration tests only)* | `mongodb://127.0.0.1:27017` | No | Optional MongoDB URI override used by `@pytest.mark.integration` tests. |

> **Self-Hosted Opik Compose Defaults:** [`docker-compose.yml`](../docker-compose.yml) also supports 5 optional Opik-stack overrides: `OPIK_VERSION` (`latest`), `OPIK_MINIO_ROOT_USER` (`opikminio`), `OPIK_MINIO_ROOT_PASSWORD` (`opikminio123`), `OPIK_USAGE_REPORT_ENABLED` (`false`), and `OPIK_BACKEND_TMPFS_SIZE` (`512m`).

---

## 8.6 HTTP API Surface, Postman Collection & Live 2x Demo Videos

### Postman Collection (54 Requests · 100% Route Coverage)
Import both checked-in Postman v2.1.0 files directly into Postman against `http://localhost:8000` (works with `LLM_PROVIDER=mock`, `LLM_PROVIDER=openai`, and `LLM_PROVIDER=anthropic_vertex`):
- **Collection**: [`postman/operations_assistant.postman_collection.json`](../postman/operations_assistant.postman_collection.json)
- **Local Environment**: [`postman/local.postman_environment.json`](../postman/local.postman_environment.json) (`base_url`, `run_id`, `thread_id`, `job_id`, `approval_id`, `incident_id` auto-captured via Postman test scripts)

| Folder | Coverage |
| --- | --- |
| `01 - Health & Discovery` | `GET /api/v1/health`, `GET /api/v1/runs`, `GET /api/v1/approvals`, `GET /api/v1/incidents` |
| `02 - Diagnostic Happy Path & Trace` | `POST /api/v1/runs` (`auth-service`), `GET /runs/{id}`, `GET /runs/{id}/trace`, SSE `GET /runs/{id}/stream` |
| `03 - Incident Approval Gate` | `3A` Approve (`payments-api` SEV1) + `GET`/`PATCH /api/v1/incidents/{incident_id}`; `3B` Reject with reviewer note (`inventory-service`); `3C` Edit args before approval (`search-indexer` SEV2) |
| `04 - Ask-Back Clarification & Multi-Turn Follow-Up` | Ambiguous prompt → `WAITING_INPUT` → `POST /runs/{id}/input` (`RESUME_INPUT`) → post-completion follow-up (`CONTINUE_RUN` on same `thread_id`) |
| `05 - Fault Injection & Resilience Demos` | `5A` `transient_error` retry recovery; `5B` `timeout` exhaustion; `5C` `permanent_error` fail-fast; `5D` `malformed_output` Pydantic validation rejection |
| `06 - Execution Limits & Cancellation` | `6A` `max_steps` (`MAX_STEPS_EXCEEDED`); `6B` `max_duration_seconds` (`TIMED_OUT`); `6C` `POST /runs/{id}/cancel` (`CANCELLED`) |

### Recorded 2x-Speed Live Demo Videos (`claude-sonnet-5-5` + Self-Hosted Opik)
All four HD (1440×900, H.264 MP4) walkthroughs were recorded live against the running Docker Compose stack and sped up to 2x for crisp presentation:
1. [`01_ui_overview_health_followup_2x.mp4`](./demos/01_ui_overview_health_followup_2x.mp4) — Two-pane UI showcase, pre-deploy `auth-service` check, `analytics-pipeline` planned-maintenance follow-up (`CHG-2026-0310`), and `Chat | Trace` inspector.
2. [`02_outage_approval_and_tickets_2x.mp4`](./demos/02_outage_approval_and_tickets_2x.mp4) — Customer checkout failure (`payments-api` SEV1), inline `Adjust Fields` + `Save Adjustments & Approve`, and Master–Detail Tickets update (`MITIGATED` + operator notes).
3. [`03_askback_clarification_and_reject_2x.mp4`](./demos/03_askback_clarification_and_reject_2x.mp4) — Ambiguous slowdown → friendly `WAITING_INPUT` clarification → `notification-dispatcher` triage → human `Reject` with feedback note (zero duplicate tickets).
4. [`04_runbook_fault_retry_and_opik_2x.mp4`](./demos/04_runbook_fault_retry_and_opik_2x.mp4) — Runbook Q&A, live `transient_error` fault-injection backoff retry recovery via Composer `Options`, and Self-Hosted Opik (`http://localhost:5173`) showing Threads, Traces, `ChatAnthropicVertex` spans, and the interactive Agent Graph.

For complete Docker Compose and local `uv` run/test commands, see [`README.md`](../README.md).

---

## 9. Mock Dataset & HuggingFace Publishing

The synthetic operational dataset is published publicly at **[https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset](https://huggingface.co/datasets/SonRobo/ops-assistant-mock-dataset)** and bundled locally under [`dataset/`](../dataset/README.md) with a complete HuggingFace Dataset Card declaring three JSONL splits:

- **`knowledge_base.jsonl`** (30 documents): SEV1–SEV4 severity policies, service rollback runbooks, architecture dependencies, and triage guides queried by `search_knowledge_base(query)`.
- **`services.jsonl`** (19 microservices): Telemetry snapshots spanning **9 healthy** (including `event-bus`), **5 degraded**, **3 outage** (`payments-api`, `notification-dispatcher`, `search-indexer`), and **2 scheduled maintenance** services queried by `get_service_status(service_name)`.
- **`eval_scenarios.jsonl`** (20 scenarios): Structured evaluation prompts covering `diagnostics` (including `eval-diag-06` for missing KB documentation and `eval-diag-07` for combined unknown-service + KB-miss failure cases), `incident_escalation`, `clarification`, `fault_handling`, and `limits`.

> **Mock Knowledge Base Retrieval Scope:** `search_knowledge_base` uses weighted MongoDB `$text` search with token/regex matching over the 30 synthetic documents in `knowledge_base.jsonl`. A full document ingestion pipeline (chunking, embedding generation, vector indexing, and reranking) is intentionally out of scope for these mock tools. For verified example hit keywords and KB-miss failure prompts, see [`README.md`](../README.md#using--testing-the-mock-knowledge-base-tool-search_knowledge_base) and [`dataset/README.md`](../dataset/README.md#mock-knowledge-base-scope--example-queries).

Startup seeding ([`seed_storage`](../src/ops_harness/dataset/seeder.py)) and on-demand seeding ([`scripts/seed_db.py`](../scripts/seed_db.py)) download from `HF_DATASET_REPO` when configured and fall back transparently to bundled local JSONL when offline. Publishing to a public HuggingFace dataset repository requires a single command via [`scripts/publish_hf_dataset.py`](../scripts/publish_hf_dataset.py), which strictly validates every row against Pydantic schemas before uploading.

---

## 10. Testing Strategy

All behavioral tests exercise the system through a **single top-level seam** ([`HarnessTestClient`](../tests/conftest.py)): real FastAPI HTTP requests via `httpx.ASGITransport` paired with deterministic `Worker.process_next_job()` queue draining. Tests assert strictly on externally observable HTTP contracts, persisted approvals/incidents, and trace events — never on private helper internals.

| Test Suite | Scope | Execution Mode |
| --- | --- | --- |
| [`test_01_lifecycle.py`](../tests/test_01_lifecycle.py) | Health checks, `202` enqueueing, hard config caps, status filtering, atomic worker claiming, JSON log correlation | Zero-Docker (`InMemoryStorageBundle` + `MemorySaver`) |
| [`test_02_dataset_and_read_tools.py`](../tests/test_02_dataset_and_read_tools.py) | Dataset schema/HF fallback/publisher, `get_service_status` & `search_knowledge_base` I/O validation | Zero-Docker |
| [`test_03_approval_gate.py`](../tests/test_03_approval_gate.py) | Approve, reject with feedback, edit with re-validation, mixed-batch isolation, tool-seam bypass block, idempotency | Zero-Docker |
| [`test_04_ask_back_and_cancel.py`](../tests/test_04_ask_back_and_cancel.py) | `ask_user` interrupt (`WAITING_INPUT`), `RESUME_INPUT`, `CONTINUE_RUN` multi-turn memory, cancellation & `409 Conflict` | Zero-Docker |
| [`test_05_resilience_and_faults.py`](../tests/test_05_resilience_and_faults.py) | Transient tool & LLM retry backoff, timeout, permanent fail-fast, malformed tool output, malformed/truncated (`max_tokens`) LLM recovery, sliding-window context trimming (`MAX_CONTEXT_TOKENS`), `max_steps`, `max_duration`, doom-loop, stale-lease reclaim | Zero-Docker |
| [`test_06_vertex_and_opik.py`](../tests/test_06_vertex_and_opik.py) | `ChatAnthropicVertex` config/secret-hygiene/`max_retries=0`/tool-call parsing & `OpikTracer` wiring/flush/no-op | Zero-Docker (mocked HTTP transport) |
| [`test_07_mongo_integration.py`](../tests/test_07_mongo_integration.py) | Dockerfile/Compose/env contracts + `@pytest.mark.integration` live MongoDB indexes, `$text` search, atomic claiming, stale-lease reclaim, unique `idempotency_key`, checkpoint survival across restarts | Unit contracts + Live MongoDB 7 |
| [`test_08_postman_and_docs.py`](../tests/test_08_postman_and_docs.py) | Postman v2.1.0 schema & route coverage, **full live replay of every Postman folder** against FastAPI + Worker, 1-for-1 env var parity, Mermaid & link validation, secret scanning | Zero-Docker |
| [`test_09_streaming_and_ticket_edit.py`](../tests/test_09_streaming_and_ticket_edit.py) | SSE streaming (`GET /api/v1/runs/{run_id}/stream`, `after_seq`/`Last-Event-ID`, pause/terminal close), `GET`/`PATCH /api/v1/incidents/{incident_id}`, CORS preflight | Unit + Live MongoDB 7 |
| [`test_10_openai_and_kb_miss.py`](../tests/test_10_openai_and_kb_miss.py) | `OpenAIModelAdapter` (`ChatOpenAI`) config validation, custom gateway routing, env-leak isolation, secret hygiene, `max_retries=0`, `length` truncation, `content_filter` & modern `message.refusal` recovery, non-object/invalid tool-call self-correction, `429`/`503` retries, `401` fail-fast, per-call timeout, and Opik callback forwarding; KB-miss (`eval-diag-06`), unknown-service (`eval-diag-04`, `eval-diag-07`), policy Q&A, and verified KB keyword/synonym/miss checks (in-memory & live MongoDB) | Zero-Docker (mocked HTTP transport) + Live MongoDB 7 |

### Live Real-LLM (`claude-sonnet-5-5`) & Browser Verification

In addition to the 158 automated tests (unit + live MongoDB integration), the full Docker Compose stack (`mongo`, `api`, `worker`, `frontend`, and bundled self-hosted Opik) was verified live against the custom Vertex AI gateway model **`claude-sonnet-5-5`** (configured via `ANTHROPIC_MODEL` in local `.env`, while `.env.example` defaults `ANTHROPIC_MODEL` to `claude-sonnet-4-5@20250929`) and interactively in the React UI (`http://localhost:3000`) and Opik UI (`http://localhost:5173`):

- **Critical Real-LLM Discovery & Fix**: Live runs initially hit Anthropic Sonnet 5.5's server-side `stop_reason: "refusal"` (`category: "reasoning_extraction"`) triggered by asking for `"step-by-step reasoning inside <reasoning>...</reasoning> tags"`, including a 1-token `"<"` truncation edge case. Switching the prompt to concise `<analysis>...</analysis>` rationale, surfacing `stop_reason="refusal"` explicitly in `VertexAnthropicModelAdapter`, and guarding truncated tag fragments raised live end-to-end scenario pass rate from **0/5 → 5/5** (**16/16 live calls, 0 refusals, 2.3–10.6 ms SSE TTFB**).
- **Real-LLM Behavioral Hardening**: Enriched post-approval `ToolMessage` payloads with explicit `approved: true`, `was_edited`, `reviewer`, `decision_note`, and `status_note` (eliminating post-approval hallucination), isolated per-turn `turn_reasoning` on `ApprovalRecord` (eliminating stale Step-1 text on Step-2 approval cards), and added `event-bus` to `dataset/services.jsonl` (eliminating `not_found` dependency lookups).
- **Live UI & Opik Evidence Captures**: Verified end-to-end across 5 realistic normal-user scenarios (`9/9` Opik traces across `5/5` threads, `0%` error rate) — see screenshots for the [Two-Pane Welcome UI](./diagrams/screenshots/ui_welcome.png), [Live Outage & Approval Chat](./diagrams/screenshots/ui_chat_outage.png), [Tickets Detail & Status Update](./diagrams/screenshots/ui_tickets_detail.png), and [Self-Hosted Opik Trace & Agent Graph](./diagrams/screenshots/opik_trace_detail.png), alongside the 4 recorded 2x demo videos in §8.6.

Static quality gates enforce zero warnings across `uv run ruff check .`, strict `uv run mypy src`, and frontend `npx tsc --noEmit && npm run build`.

---

## 11. Limitations & Future Improvements

### Current Limitations

1. **In-Loop Post-Approval Execution (`create_incident` Coupled to Agent Resume)**: Today, approving an incident enqueues `RESUME_APPROVAL`, replays the LangGraph checkpoint, executes `create_incident`, and runs an extra LLM turn to summarize the ticket. While this satisfies the assessment's approval-gated tool loop and handles operator rejections cleanly, in production it adds avoidable post-approval latency, token spend, and an extra LLM failure surface after the human already clicked **Accept**.
2. **No Role-Based Authorization or Tool-Permission Scoping**: Every caller receives the same bound toolset (`self._tools`) and `POST /api/v1/runs/{run_id}/approval` accepts an unverified caller-supplied `reviewer` string. The system does not yet distinguish who may only diagnose/propose incidents from who is authorized to approve and create them, nor enforce requester ≠ approver separation of duties for `SEV1`/`SEV2` tickets.
3. **Knowledge-Base Retrieval Design (`limit` Exposed to LLM, Flat Lexical Search & Full-Doc Payloads)**: `search_knowledge_base` currently exposes `limit` (`1..20`) to the LLM, runs a flat weighted `$text` + regex query across the whole KB without pre-filtering by `category` or `service`, and returns the entire `content` of every hit — risking context dilution, noisy cross-category matches, and lower recall on paraphrased operational symptoms.
4. **Sliding-Window Context Trimming Instead of Semantic Context Management**: `call_llm` enforces `MAX_CONTEXT_TOKENS` via a latest-turns sliding window (preserving `SystemMessage`, `HumanMessage` boundaries, and atomic tool-call pairs while keeping full history in MongoDB checkpoints), but evicted turns are dropped rather than summarized into persistent episodic memory, and `check_limits` does not yet enforce a cumulative per-run token/USD cost cap.
5. **Heuristic Final-Answer Validation, Exact-Match Loop Detection & Untrusted Tool-Output Surface**: While tool calls enforce strict Pydantic v2 validation and `stop_reason="max_tokens"` / `"refusal"` route through `recover_malformed`, final prose answers are not schema-constrained or post-verified for metric/ticket grounding against observed `ToolMessage`s; `_check_doom_loop` only catches exact identical `(tool_name, args)` signatures (missing semantically rephrased search loops); and external KB/service text enters `ToolMessage`s without indirect prompt-injection isolation (currently mitigated by the mandatory human approval gate).
6. **Single-Node Mock Infrastructure Tradeoffs**: Operational tools target seeded MongoDB collections rather than live PagerDuty, Jira, or Prometheus APIs; `/stream` SSE uses lightweight MongoDB polling so standalone `mongo:7` works without a replica set; batched read-only tool calls run sequentially; and historical `execution_traces` / `checkpoints` have no automatic TTL retention policy.

### Concrete Future Improvements

1. **Decouple Incident Proposal from Direct Backend Execution (Least Privilege)**: Replace the agent's write-capable `create_incident` tool with a side-effect-free `propose_incident` drafting tool. When the operator clicks **Accept** in the UI, the FastAPI backend creates the incident directly and synchronously (instant response, zero extra LLM turn, and the agent runtime never holds write credentials), waking the agent only on **Reject / Request Revision**.
2. **Role-Scoped Tool Binding & Requester/Approver Separation of Duties**: Add OAuth2/JWT authentication, dynamically bind tools per caller role (`model.bind_tools(...)` scoped to Viewer/L1 vs. On-Call SRE), enforce requester ≠ approver and dual-approver quorum for `SEV1`, and route pending approvals to the affected service's `owner_team` via Slack/PagerDuty webhooks.
3. **Fixed-`top_k` Two-Stage Knowledge Retrieval (Decision-Model Pre-Filter → Hybrid + Rerank)**: Lock `top_k` as an eval-tuned system hyperparameter (removing `limit` from LLM arguments), add a fast lightweight router/decision model to pre-filter by `category` (`policy`, `runbook`, `architecture`, `guide`) and `service` with automatic fallback to unfiltered search on zero hits, combine dense embeddings + weighted `$text` search with cross-encoder reranking, and return compact chunks/snippets with an optional `get_document(doc_id)` fetch.
4. **Progressive Context Compaction & Token/Cost Guardrails**: Upgrade the `MAX_CONTEXT_TOKENS` sliding window to summarize evicted turns into a compact running operational state summary (retaining checked services, root-cause hypotheses, and prior decisions across long threads), enforce `max_total_tokens` / `max_cost_usd` ceilings in `check_limits`, and add configurable TTL indexes on `execution_traces` and `checkpoints`.
5. **Grounded Output Verification, Semantic Loop Breaker & Parallel Read Tools**: Enforce structured final-response contracts with citation/telemetry grounding checks against observed `ToolMessage`s, upgrade doom-loop detection to catch semantically equivalent repeated queries, add prompt-injection boundary checks on untrusted tool text, and execute independent read-only tool calls concurrently via `asyncio.gather`.
6. **Live Operational Connectors, Push-Based SSE & Continuous Eval CI**: Upgrade standalone MongoDB to a replica set for zero-poll Change Streams SSE, swap in live Prometheus/Datadog and PagerDuty/Jira connectors behind `ToolExecutor`, export Prometheus/OTLP metrics, and run [`dataset/eval_scenarios.jsonl`](../dataset/eval_scenarios.jsonl) continuously in CI logging retrieval & triage rubric scores to Comet Opik.
