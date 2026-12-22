import type { RunResponse, RunStatus, TraceEventResponse } from "./types";
import { isActiveRunStatus, isErrorStatus } from "./utils";

type ActivityItemKind =
  | "tool_ok"
  | "tool_retry"
  | "tool_error"
  | "llm_recovery"
  | "approval_approved"
  | "approval_rejected"
  | "limit_reached";

export interface ActivityStepItem {
  id: string;
  seq: number;
  kind: ActivityItemKind;
  label: string;
  detail?: string;
  durationMs?: number | null;
  timestamp: string;
}

interface CreatedIncidentRef {
  incidentId: string;
  severity?: string;
  title?: string;
}

interface ClarificationPrompt {
  question: string;
  context?: string | null;
  suggestedOptions: string[];
  answered: boolean;
}

interface ApprovalGateRef {
  approvalId?: string;
  decided: boolean;
}

interface UserMessageItem {
  type: "user";
  id: string;
  text: string;
  timestamp: string;
  tag?: "clarification" | "followup";
}

export interface AssistantTurnItem {
  type: "assistant";
  id: string;
  activities: ActivityStepItem[];
  toolCallCount: number;
  llmCallCount: number;
  durationMs: number;
  isStreaming: boolean;
  activeStepLabel: string | null;
  clarification?: ClarificationPrompt;
  approvalGate?: ApprovalGateRef;
  finalResponse?: string | null;
  createdIncident?: CreatedIncidentRef | null;
  completedAt?: string | null;
  errorStatus?: RunStatus | null;
  errorCode?: string | null;
  errorMessage?: string | null;
  errorDetails?: Record<string, unknown> | null;
  cancelledMessage?: string | null;
}

type ChatItem = UserMessageItem | AssistantTurnItem;

export interface PendingUserMessage {
  text: string;
  afterSeq: number;
  tag: "clarification" | "followup";
}

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function extractRequestedToolNames(outputPayload: Record<string, unknown>): string[] {
  const raw = outputPayload.tool_calls;
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item) => {
      if (typeof item === "string") return item;
      const rec = asRecord(item);
      return typeof rec.name === "string" ? rec.name : null;
    })
    .filter((v): v is string => v !== null);
}

function formatToolCallActivity(event: TraceEventResponse): { label: string; detail?: string } {
  const inp = asRecord(event.input_payload);
  const out = asRecord(event.output_payload);
  const toolName = event.tool_name ?? "tool";

  if (toolName === "get_service_status") {
    const svc =
      typeof inp.service_name === "string"
        ? inp.service_name
        : typeof out.service_name === "string"
          ? out.service_name
          : "";
    const status = typeof out.status === "string" ? out.status : "";
    const errRate =
      typeof out.error_rate_pct === "number" ? `${out.error_rate_pct}% errors` : null;
    const latency =
      typeof out.latency_p95_ms === "number" ? `p95 ${out.latency_p95_ms}ms` : null;
    const detail = [status, errRate, latency].filter(Boolean).join(", ");
    return {
      label: svc ? `get_service_status("${svc}")` : "get_service_status()",
      detail: detail || undefined,
    };
  }

  if (toolName === "search_knowledge_base") {
    const query =
      typeof inp.query === "string"
        ? inp.query
        : typeof out.query === "string"
          ? out.query
          : "";
    const hits = typeof out.total_hits === "number" ? out.total_hits : null;
    const detail = hits !== null ? `${hits} ${hits === 1 ? "hit" : "hits"}` : undefined;
    return {
      label: query ? `search_knowledge_base("${query}")` : "search_knowledge_base()",
      detail,
    };
  }

  if (toolName === "create_incident") {
    const incidentId = typeof out.incident_id === "string" ? out.incident_id : null;
    const severity = typeof out.severity === "string" ? out.severity : null;
    const title = typeof out.title === "string" ? out.title : null;
    const detail = [
      incidentId ? `created ${incidentId}` : "incident created",
      severity ? `[${severity}]` : null,
      title,
    ]
      .filter(Boolean)
      .join(" ");
    return {
      label: "create_incident",
      detail,
    };
  }

  return { label: toolName, detail: "completed" };
}

function createEmptyAssistantTurn(index: number): AssistantTurnItem {
  return {
    type: "assistant",
    id: `assistant-turn-${index}`,
    activities: [],
    toolCallCount: 0,
    llmCallCount: 0,
    durationMs: 0,
    isStreaming: false,
    activeStepLabel: null,
  };
}

export function extractLatestIncidentRef(events: TraceEventResponse[]): CreatedIncidentRef | null {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const ev = events[i];
    if (ev.event_type === "tool_call" && ev.tool_name === "create_incident") {
      const out = asRecord(ev.output_payload);
      if (typeof out.incident_id === "string" && out.incident_id.trim()) {
        return {
          incidentId: out.incident_id,
          severity: typeof out.severity === "string" ? out.severity : undefined,
          title: typeof out.title === "string" ? out.title : undefined,
        };
      }
    }
  }
  return null;
}

export function buildChatItems(
  run: RunResponse,
  events: TraceEventResponse[],
  pendingUserMessage: PendingUserMessage | null = null,
): ChatItem[] {
  const items: ChatItem[] = [
    {
      type: "user",
      id: `user-objective-${run.run_id}`,
      text: run.objective,
      timestamp: run.created_at,
    },
  ];

  let turnIndex = 0;
  let currentTurn = createEmptyAssistantTurn(turnIndex);
  let lastRequestedTool: string | null = null;
  let turnStartMs: number | null = null;
  let turnEndMs: number | null = null;
  let recordedDurationSum = 0;

  const finalizeTurnDuration = (turn: AssistantTurnItem) => {
    if (recordedDurationSum > 0) {
      turn.durationMs = recordedDurationSum;
    } else if (turnStartMs !== null && turnEndMs !== null && turnEndMs > turnStartMs) {
      turn.durationMs = turnEndMs - turnStartMs;
    }
  };

  const pushCurrentTurnAndStartNext = () => {
    finalizeTurnDuration(currentTurn);
    items.push(currentTurn);
    turnIndex += 1;
    currentTurn = createEmptyAssistantTurn(turnIndex);
    lastRequestedTool = null;
    turnStartMs = null;
    turnEndMs = null;
    recordedDurationSum = 0;
  };

  let sawInputAfterPending = false;

  for (const event of events) {
    const inp = asRecord(event.input_payload);
    const out = asRecord(event.output_payload);
    const evTs = Date.parse(event.timestamp);

    if (event.event_type === "input_received") {
      if (pendingUserMessage && event.seq > pendingUserMessage.afterSeq) {
        sawInputAfterPending = true;
      }

      if (currentTurn.clarification) {
        currentTurn.clarification.answered = true;
      }

      const isFollowUp = inp.job_type === "CONTINUE_RUN";
      const userText =
        typeof out.answer === "string" && out.answer.trim()
          ? out.answer.trim()
          : typeof out.message === "string" && out.message.trim()
            ? out.message.trim()
            : typeof inp.message === "string" && inp.message.trim()
              ? inp.message.trim()
              : "Operator reply submitted";

      pushCurrentTurnAndStartNext();

      items.push({
        type: "user",
        id: `user-input-${event.seq}`,
        text: userText,
        timestamp: event.timestamp,
        tag: isFollowUp ? "followup" : "clarification",
      });
      continue;
    }

    if (!Number.isNaN(evTs)) {
      if (turnStartMs === null) turnStartMs = evTs;
      turnEndMs = evTs;
    }
    if (typeof event.duration_ms === "number" && event.duration_ms > 0) {
      recordedDurationSum += event.duration_ms;
    }

    switch (event.event_type) {
      case "llm_call": {
        currentTurn.llmCallCount += 1;
        const nextTools = extractRequestedToolNames(out);
        lastRequestedTool =
          nextTools.length > 0 && nextTools[0] !== "ask_user" && nextTools[0] !== "create_incident"
            ? nextTools[0]
            : null;
        break;
      }

      case "llm_malformed": {
        const willRetry = out.will_retry === true;
        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: "llm_recovery",
          label: "Recovered malformed model output",
          detail: willRetry ? "reprompting with schema fix" : "retry budget exhausted",
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });
        break;
      }

      case "tool_call": {
        currentTurn.toolCallCount += 1;
        lastRequestedTool = null;
        const formatted = formatToolCallActivity(event);
        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: "tool_ok",
          label: formatted.label,
          detail: formatted.detail,
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });

        if (event.tool_name === "create_incident" && typeof out.incident_id === "string") {
          currentTurn.createdIncident = {
            incidentId: out.incident_id,
            severity: typeof out.severity === "string" ? out.severity : undefined,
            title: typeof out.title === "string" ? out.title : undefined,
          };
        }
        break;
      }

      case "tool_retry": {
        const toolName = event.tool_name ?? "tool";
        const attempt = event.attempt ?? 1;
        const nextAttempt = typeof out.next_attempt === "number" ? out.next_attempt : attempt + 1;
        const backoff =
          typeof out.backoff_seconds === "number" ? `${out.backoff_seconds}s backoff` : undefined;
        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: "tool_retry",
          label: `Retrying ${toolName} (attempt ${nextAttempt})...`,
          detail: backoff,
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });
        lastRequestedTool = toolName;
        break;
      }

      case "tool_error": {
        const toolName = event.tool_name ?? "tool";
        lastRequestedTool = null;
        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: "tool_error",
          label: `${toolName} failed`,
          detail: event.error?.message,
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });
        break;
      }

      case "input_requested": {
        lastRequestedTool = null;
        const question =
          typeof out.question === "string"
            ? out.question
            : typeof inp.question === "string"
              ? inp.question
              : "Could you clarify your request?";
        const context =
          typeof out.context === "string"
            ? out.context
            : typeof inp.context === "string"
              ? inp.context
              : null;
        const rawOpts = Array.isArray(out.suggested_options)
          ? out.suggested_options
          : Array.isArray(inp.suggested_options)
            ? inp.suggested_options
            : [];
        const suggestedOptions = rawOpts.filter((v): v is string => typeof v === "string");
        currentTurn.clarification = {
          question,
          context,
          suggestedOptions,
          answered: false,
        };
        break;
      }

      case "approval_requested": {
        lastRequestedTool = null;
        const approvalId =
          typeof inp.approval_id === "string"
            ? inp.approval_id
            : typeof out.approval_id === "string"
              ? out.approval_id
              : undefined;
        currentTurn.approvalGate = {
          approvalId,
          decided: false,
        };
        break;
      }

      case "approval_decided": {
        if (currentTurn.approvalGate) {
          currentTurn.approvalGate.decided = true;
        }
        const decision =
          typeof inp.decision === "string"
            ? inp.decision.toLowerCase()
            : typeof out.decision === "string"
              ? out.decision.toLowerCase()
              : "approve";
        const reviewer =
          typeof inp.reviewer === "string" && inp.reviewer.trim() ? inp.reviewer.trim() : null;
        const note = typeof inp.note === "string" && inp.note.trim() ? inp.note.trim() : null;
        const isReject = decision === "reject";
        const actionText = isReject
          ? "Incident proposal rejected"
          : decision === "edit"
            ? "Incident adjusted & approved"
            : "Incident approved";
        const detail = [reviewer ? `by ${reviewer}` : null, note ? `"${note}"` : null]
          .filter(Boolean)
          .join(" — ");

        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: isReject ? "approval_rejected" : "approval_approved",
          label: actionText,
          detail: detail || undefined,
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });
        break;
      }

      case "limit_reached": {
        lastRequestedTool = null;
        const limit = typeof out.limit === "string" ? out.limit : "guardrail";
        currentTurn.activities.push({
          id: `act-${event.seq}`,
          seq: event.seq,
          kind: "limit_reached",
          label: `Execution limit reached (${limit})`,
          durationMs: event.duration_ms,
          timestamp: event.timestamp,
        });
        break;
      }

      case "run_completed": {
        lastRequestedTool = null;
        const resp =
          typeof out.final_response === "string" ? out.final_response : run.final_response;
        currentTurn.finalResponse = resp ?? "Run completed with no textual summary.";
        currentTurn.completedAt = event.timestamp;
        break;
      }

      case "run_failed": {
        lastRequestedTool = null;
        const statusFromOut =
          typeof out.status === "string" ? (out.status as RunStatus) : run.status;
        currentTurn.errorStatus = isErrorStatus(statusFromOut) ? statusFromOut : "FAILED";
        currentTurn.errorCode = event.error?.code ?? run.error?.code ?? null;
        currentTurn.errorMessage = event.error?.message ?? run.error?.message ?? null;
        currentTurn.errorDetails = event.error?.details ?? run.error?.details ?? null;
        break;
      }

      case "run_cancelled": {
        lastRequestedTool = null;
        currentTurn.cancelledMessage =
          event.error?.message ?? run.error?.message ?? "This run was cancelled by an operator.";
        break;
      }

      default:
        break;
    }
  }

  // Handle optimistic pending user message before SSE delivers input_received
  if (pendingUserMessage && !sawInputAfterPending && isActiveRunStatus(run.status)) {
    if (currentTurn.clarification) {
      currentTurn.clarification.answered = true;
    }
    pushCurrentTurnAndStartNext();
    items.push({
      type: "user",
      id: `user-pending-${pendingUserMessage.afterSeq}`,
      text: pendingUserMessage.text,
      timestamp: new Date().toISOString(),
      tag: pendingUserMessage.tag,
    });
  }

  // Reconcile the latest assistant turn with run snapshot state
  finalizeTurnDuration(currentTurn);
  if (currentTurn.durationMs === 0 && turnIndex === 0 && run.usage.total_latency_ms > 0) {
    currentTurn.durationMs = run.usage.total_latency_ms;
  }

  const active = isActiveRunStatus(run.status);
  currentTurn.isStreaming = active;
  if (active) {
    if (run.status === "QUEUED" && currentTurn.activities.length === 0 && currentTurn.llmCallCount === 0) {
      currentTurn.activeStepLabel = "Queued — waiting for worker...";
    } else if (lastRequestedTool) {
      currentTurn.activeStepLabel = `Running ${lastRequestedTool}...`;
    } else {
      currentTurn.activeStepLabel = "Reasoning next step...";
    }
  }

  if (run.status === "WAITING_INPUT" && run.pending_question && !currentTurn.clarification) {
    currentTurn.clarification = {
      question: run.pending_question.question,
      context: run.pending_question.context,
      suggestedOptions: run.pending_question.suggested_options,
      answered: false,
    };
  }

  if (run.status === "WAITING_APPROVAL" && run.pending_approval) {
    currentTurn.approvalGate = {
      approvalId: run.pending_approval.approval_id,
      decided: false,
    };
  } else if (currentTurn.approvalGate && run.status !== "WAITING_APPROVAL") {
    currentTurn.approvalGate.decided = true;
  }

  if (run.status === "COMPLETED" && !currentTurn.finalResponse) {
    currentTurn.finalResponse = run.final_response ?? "Run completed with no textual summary.";
    currentTurn.completedAt = run.completed_at ?? run.updated_at;
  }

  if (isErrorStatus(run.status) && !currentTurn.errorStatus) {
    currentTurn.errorStatus = run.status;
    currentTurn.errorCode = run.error?.code ?? null;
    currentTurn.errorMessage = run.error?.message ?? null;
    currentTurn.errorDetails = run.error?.details ?? null;
  }

  if (run.status === "CANCELLED" && !currentTurn.cancelledMessage) {
    currentTurn.cancelledMessage =
      run.error?.message ?? "This run was cancelled by an operator.";
  }

  items.push(currentTurn);
  return items;
}
