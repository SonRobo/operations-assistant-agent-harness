export type RunStatus =
  | "QUEUED"
  | "RUNNING"
  | "WAITING_APPROVAL"
  | "WAITING_INPUT"
  | "COMPLETED"
  | "FAILED"
  | "TIMED_OUT"
  | "MAX_STEPS_EXCEEDED"
  | "CANCELLED";

export type JobType =
  | "START_RUN"
  | "RESUME_APPROVAL"
  | "RESUME_INPUT"
  | "CONTINUE_RUN";

export type ApprovalStatus = "PENDING" | "APPROVED" | "REJECTED" | "CANCELLED";

export type ApprovalDecision = "approve" | "reject" | "edit";

export type Severity = "SEV1" | "SEV2" | "SEV3" | "SEV4";

export type IncidentStatus = "OPEN" | "ACKNOWLEDGED" | "MITIGATED" | "RESOLVED";

export type FaultMode =
  | "timeout"
  | "transient_error"
  | "permanent_error"
  | "malformed_output";

export type TraceEventType =
  | "run_started"
  | "llm_call"
  | "llm_malformed"
  | "tool_call"
  | "tool_retry"
  | "tool_error"
  | "approval_requested"
  | "approval_decided"
  | "input_requested"
  | "input_received"
  | "limit_reached"
  | "run_cancelled"
  | "run_completed"
  | "run_failed";

export interface HealthResponse {
  status: "ok" | "degraded";
  storage_backend: string;
  storage_connected: boolean;
  llm_provider: string;
}

export interface ErrorDetail {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface RunConfig {
  max_steps: number;
  max_duration_seconds: number;
  tool_timeout_seconds: number;
}

export interface RunConfigOverride {
  max_steps?: number;
  max_duration_seconds?: number;
  tool_timeout_seconds?: number;
}

export interface FaultRule {
  mode: FaultMode;
  fail_times?: number;
  delay_seconds?: number;
  error_message?: string;
}

export interface RunUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  tool_calls: number;
  total_latency_ms: number;
}

export interface PendingQuestion {
  question: string;
  context?: string | null;
  suggested_options: string[];
  tool_call_id?: string | null;
}

export interface ApprovalResponse {
  approval_id: string;
  run_id: string;
  thread_id: string;
  tool_call_id?: string | null;
  tool_name: string;
  proposed_args: Record<string, unknown>;
  edited_args?: Record<string, unknown> | null;
  final_args?: Record<string, unknown> | null;
  idempotency_key: string;
  reasoning?: string | null;
  status: ApprovalStatus;
  reviewer?: string | null;
  decision_note?: string | null;
  created_at: string;
  decided_at?: string | null;
}

export interface ApprovalListResponse {
  items: ApprovalResponse[];
  count: number;
}

export interface RunResponse {
  run_id: string;
  thread_id: string;
  objective: string;
  status: RunStatus;
  config: RunConfig;
  latest_reasoning?: string | null;
  final_response?: string | null;
  pending_approval_id?: string | null;
  pending_approval?: ApprovalResponse | null;
  pending_question?: PendingQuestion | null;
  step_count: number;
  usage: RunUsage;
  error?: ErrorDetail | null;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
}

export interface RunListResponse {
  items: RunResponse[];
  count: number;
}

export interface CreateRunRequest {
  objective: string;
  config?: RunConfigOverride;
  debug_faults?: Record<string, FaultRule>;
}

export interface CreateRunResponse {
  run_id: string;
  job_id: string;
  thread_id: string;
  status: RunStatus;
  config: RunConfig;
  created_at: string;
}

export interface TraceEventResponse {
  trace_id: string;
  run_id: string;
  job_id?: string | null;
  seq: number;
  step: number;
  event_type: TraceEventType;
  timestamp: string;
  duration_ms?: number | null;
  reasoning?: string | null;
  tool_name?: string | null;
  input_payload?: Record<string, unknown> | null;
  output_payload?: Record<string, unknown> | null;
  attempt?: number | null;
  usage?: Record<string, number> | null;
  error?: ErrorDetail | null;
}

export interface TraceListResponse {
  run_id: string;
  events: TraceEventResponse[];
  count: number;
}

export interface StreamEndPayload {
  run_id: string;
  status: RunStatus;
  reason: "paused" | "terminal" | "timeout";
  last_seq: number;
}

export interface IncidentDraftArgs {
  title: string;
  description: string;
  severity: Severity;
}

export interface SubmitApprovalRequest {
  decision: ApprovalDecision;
  reviewer?: string;
  note?: string;
  edited_args?: Partial<IncidentDraftArgs>;
}

export interface ApprovalDecisionResponse {
  run_id: string;
  job_id: string;
  approval_id: string;
  decision: ApprovalDecision;
  status: RunStatus;
  final_args?: Record<string, unknown> | null;
}

export interface SubmitInputResponse {
  run_id: string;
  job_id: string;
  thread_id: string;
  job_type: JobType;
  status: RunStatus;
  created_at: string;
}

export interface CancelRunResponse {
  run_id: string;
  thread_id: string;
  status: RunStatus;
  previous_status: RunStatus;
  cancelled_jobs: number;
  cancelled_approvals: number;
  error?: ErrorDetail | null;
  completed_at?: string | null;
}

export interface IncidentResponse {
  incident_id: string;
  run_id: string;
  approval_id: string;
  idempotency_key: string;
  title: string;
  description: string;
  severity: Severity;
  status: IncidentStatus;
  notes?: string | null;
  created_at: string;
  updated_at?: string | null;
}

export interface IncidentListResponse {
  items: IncidentResponse[];
  count: number;
}

export interface UpdateIncidentRequest {
  title?: string;
  description?: string;
  severity?: Severity;
  status?: IncidentStatus;
  notes?: string | null;
}

export interface IncidentFilters {
  status?: IncidentStatus;
  severity?: Severity;
  run_id?: string;
  limit?: number;
}
