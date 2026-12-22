---
license: mit
task_categories:
  - text-generation
  - question-answering
language:
  - en
tags:
  - operations
  - sre
  - incident-response
  - runbooks
  - agent-harness
  - tool-use
  - evaluation
pretty_name: Operations Assistant Agent Harness Mock Dataset
size_categories:
  - n<1K
configs:
  - config_name: knowledge_base
    data_files:
      - split: train
        path: knowledge_base.jsonl
  - config_name: services
    data_files:
      - split: train
        path: services.jsonl
  - config_name: eval_scenarios
    data_files:
      - split: test
        path: eval_scenarios.jsonl
---

# Operations Assistant Agent Harness — Mock Dataset

A synthetic, multi-split operational dataset backing the **Operations Assistant Agent Harness**. It provides realistic microservice telemetry snapshots, internal SRE runbooks, architecture notes, SEV1–SEV4 incident severity policies, and structured evaluation scenarios for testing and demonstrating fault-tolerant AI operations workflows offline or via HuggingFace Hub.

## Dataset Structure

The dataset is organized into three JSONL configurations (splits):

| Config / Split | File | Records | Purpose |
| --- | --- | ---: | --- |
| `knowledge_base` (`train`) | `knowledge_base.jsonl` | 30 | SEV1–SEV4 severity policies, service runbooks, architecture notes, and triage guides queried by `search_knowledge_base(query)` |
| `services` (`train`) | `services.jsonl` | 19 | Live-style microservice telemetry spanning `healthy` (9), `degraded` (5), `outage` (3), and `maintenance` (2) states queried by `get_service_status(service_name)` |
| `eval_scenarios` (`test`) | `eval_scenarios.jsonl` | 20 | Structured end-to-end test prompts covering `diagnostics` (including KB-miss & unknown-service failure cases), `incident_escalation`, `clarification`, `fault_handling`, and `limits` |

## Schema Reference

### `knowledge_base.jsonl`

| Field | Type | Description |
| --- | --- | --- |
| `doc_id` | `string` | Unique document identifier (e.g., `kb-policy-sev1`, `kb-rb-payments-api-latency`) |
| `title` | `string` | Human-readable runbook or policy title |
| `service` | `string \| null` | Associated microservice name, or `null` for cross-cutting policies/guides |
| `category` | `string` | Document category (`policy`, `runbook`, `architecture`, `guide`) |
| `tags` | `list[string]` | Searchable keywords and severity tags |
| `content` | `string` | Detailed operational procedure, triage steps, or escalation criteria |
| `updated_at` | `string (ISO-8601)` | Last document update timestamp in UTC |

### `services.jsonl`

| Field | Type | Description |
| --- | --- | --- |
| `service_name` | `string` | Unique microservice identifier (e.g., `payments-api`, `checkout-service`) |
| `status` | `string` | One of `healthy`, `degraded`, `outage`, `maintenance` |
| `owner_team` | `string` | Owning engineering team |
| `latency_p95_ms` | `float` | 95th-percentile latency in milliseconds |
| `error_rate_pct` | `float` | Percentage of failed requests (`0.0`–`100.0`) |
| `uptime_24h_pct` | `float` | Trailing 24-hour availability percentage (`0.0`–`100.0`) |
| `dependencies` | `list[string]` | Downstream services and datastores |
| `recent_deployments` | `list[object]` | Recent release metadata (`version`, `deployed_at`, `deployed_by`, `summary`) |
| `notes` | `string` | Active operational context or approved maintenance window ID |
| `updated_at` | `string (ISO-8601)` | Telemetry snapshot timestamp in UTC |

### `eval_scenarios.jsonl`

| Field | Type | Description |
| --- | --- | --- |
| `scenario_id` | `string` | Unique evaluation scenario identifier |
| `category` | `string` | One of `diagnostics`, `incident_escalation`, `clarification`, `fault_handling`, `limits` |
| `objective` | `string` | Operator objective submitted to `POST /api/v1/runs` |
| `expected_tools` | `list[string]` | Tools expected to be invoked during the scenario |
| `expected_outcome` | `string` | Expected terminal or human-in-the-loop lifecycle outcome |
| `expected_severity` | `string \| null` | Expected severity (`SEV1`–`SEV4`) if an incident is relevant |
| `debug_faults` | `object \| null` | Optional per-tool fault-injection rules |
| `config_override` | `object \| null` | Optional per-run limit overrides (`max_steps`, `tool_timeout_seconds`, etc.) |
| `notes` | `string` | Evaluation rationale and verification expectations |

## Mock Knowledge Base Scope & Example Queries

`search_knowledge_base(query)` executes weighted MongoDB `$text` search with token/regex matching over the 30 synthetic documents in `knowledge_base.jsonl`. A full production retrieval pipeline (document chunking, embedding generation, vector store indexing, category pre-filtering, and reranking) is intentionally out of scope for these mock tools.

### Verified Hit Queries

| Query | Top Matched `doc_id` | Category |
| --- | --- | --- |
| `payments-api rollback` | `kb-rb-payments-api-latency` | `runbook` |
| `SEV1 severity` | `kb-policy-sev1` | `policy` |
| `notification-dispatcher TLS` | `kb-rb-notification-outage` | `runbook` |
| `search-indexer OOM` | `kb-rb-search-indexer-oom` | `runbook` |
| `inventory-service lock` | `kb-rb-inventory-locks` | `runbook` |
| `checkout-service timeout` | `kb-rb-checkout-degradation` | `runbook` |
| `analytics-pipeline maintenance` | `kb-rb-analytics-maintenance` | `runbook` |
| `api-gateway 504` | `kb-rb-api-gateway-504` | `runbook` |
| `webhook-relay dlq` | `kb-rb-webhook-dlq` | `runbook` |
| `fraud-scoring-service cache` | `kb-rb-fraud-scoring-cache` | `runbook` |

### Verified KB-Miss & Unknown-Service Failure Queries

- **`eval-diag-06`**: `"How do we rotate Kafka mTLS certificates on kafka-broker-eu?"` — `search_knowledge_base` returns `total_hits: 0`; verifies grounded fallback without fabricated runbook steps or incidents.
- **`eval-diag-07`**: `"Check recommendation-engine status and find its Kubernetes multi-region failover runbook."` — `get_service_status` returns `found: false` with `available_services` and `search_knowledge_base` returns `total_hits: 0`; verifies transparent reporting of both gaps.

## Usage

### Loading with `huggingface_hub`

```python
from huggingface_hub import hf_hub_download

kb_path = hf_hub_download(
    repo_id="SonRobo/ops-assistant-mock-dataset",
    filename="knowledge_base.jsonl",
    repo_type="dataset",
)
```

### Seeding MongoDB in the Operations Assistant Agent Harness

When `SEED_ON_STARTUP=true`, the harness automatically seeds `knowledge_base` and `services` on startup — loading from `HF_DATASET_REPO` when configured and seamlessly falling back to the bundled local `dataset/*.jsonl` files when offline or unconfigured. You can also seed on demand:

```bash
uv run python scripts/seed_db.py
```

### Publishing to HuggingFace Hub

```bash
HF_TOKEN=hf_xxx HF_DATASET_REPO=SonRobo/ops-assistant-mock-dataset \
  uv run python scripts/publish_hf_dataset.py
```

## License

MIT License — synthetic operational data created exclusively for engineering evaluation and testing. Contains no proprietary or personal information.
