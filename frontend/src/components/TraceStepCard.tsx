import { useCopyFeedback } from "../hooks/useCopyFeedback";
import type { TraceEventResponse } from "../types";
import { formatDurationMs, formatNumber, formatTime, prettyJson } from "../utils";

interface TraceStepCardProps {
  event: TraceEventResponse;
  previousReasoning?: string | null;
}

const EVENT_LABELS: Record<TraceEventResponse["event_type"], string> = {
  run_started: "Run Started",
  llm_call: "LLM Reasoning",
  llm_malformed: "LLM Format Recovery",
  tool_call: "Tool Call",
  tool_retry: "Tool Retry",
  tool_error: "Tool Error",
  approval_requested: "Approval Requested",
  approval_decided: "Approval Decided",
  input_requested: "Clarification Requested",
  input_received: "Operator Input",
  limit_reached: "Limit Reached",
  run_cancelled: "Run Cancelled",
  run_completed: "Run Completed",
  run_failed: "Run Failed",
};

function getEventTone(eventType: TraceEventResponse["event_type"]): string {
  switch (eventType) {
    case "llm_call":
      return "indigo";
    case "tool_call":
      return "slate";
    case "tool_retry":
    case "llm_malformed":
    case "approval_requested":
      return "amber";
    case "tool_error":
    case "limit_reached":
    case "run_failed":
      return "red";
    case "input_requested":
      return "violet";
    case "input_received":
      return "blue";
    case "approval_decided":
    case "run_completed":
      return "emerald";
    case "run_cancelled":
    case "run_started":
    default:
      return "neutral";
  }
}

function renderSummary(event: TraceEventResponse): string | null {
  const inp = event.input_payload ?? {};
  const out = event.output_payload ?? {};

  switch (event.event_type) {
    case "run_started": {
      const jobType = typeof inp.job_type === "string" ? inp.job_type : null;
      return jobType ? `Worker claimed job (${jobType})` : "Worker started run execution";
    }
    case "approval_requested": {
      const proposed =
        (out.proposed_args as Record<string, unknown> | undefined) ??
        (inp.proposed_args as Record<string, unknown> | undefined) ??
        inp;
      const title = typeof proposed?.title === "string" ? proposed.title : null;
      const severity = typeof proposed?.severity === "string" ? proposed.severity : null;
      if (title) {
        return `${severity ? `[${severity}] ` : ""}${title}`;
      }
      return "Paused waiting for human incident approval";
    }
    case "approval_decided": {
      const decision =
        typeof inp.decision === "string"
          ? inp.decision
          : typeof out.decision === "string"
            ? out.decision
            : null;
      const reviewer =
        typeof inp.reviewer === "string"
          ? inp.reviewer
          : typeof out.reviewer === "string"
            ? out.reviewer
            : null;
      const note =
        typeof inp.note === "string"
          ? inp.note
          : typeof out.note === "string"
            ? out.note
            : null;
      const editedObj = (inp.edited_args ?? out.edited_args) as Record<string, unknown> | null | undefined;
      const editedFields =
        decision === "edit" && editedObj && typeof editedObj === "object"
          ? Object.keys(editedObj)
          : [];
      const parts = [
        decision ? `Decision: ${decision.toUpperCase()}` : "Approval decided",
        editedFields.length > 0 ? `(edited: ${editedFields.join(", ")})` : null,
        reviewer ? `by ${reviewer}` : null,
        note ? `— "${note}"` : null,
      ].filter(Boolean);
      return parts.join(" ");
    }
    case "input_requested": {
      const question =
        typeof out.question === "string"
          ? out.question
          : typeof inp.question === "string"
            ? inp.question
            : null;
      return question ?? "Paused waiting for operator clarification";
    }
    case "input_received": {
      const msg =
        typeof out.answer === "string"
          ? out.answer
          : typeof inp.message === "string"
            ? inp.message
            : typeof out.message === "string"
              ? out.message
              : null;
      return msg ? `"${msg}"` : "Received operator message";
    }
    case "tool_retry": {
      const attempt = event.attempt ?? 1;
      const nextAttempt = typeof out.next_attempt === "number" ? out.next_attempt : attempt + 1;
      const backoff = typeof out.backoff_seconds === "number" ? `${out.backoff_seconds}s` : null;
      return backoff
        ? `Attempt ${attempt} failed — retrying as attempt ${nextAttempt} after ${backoff} backoff`
        : `Attempt ${attempt} failed — retrying as attempt ${nextAttempt}`;
    }
    case "llm_malformed": {
      const willRetry = out.will_retry === true;
      const issueCount = Array.isArray(out.issues) ? out.issues.length : 0;
      const issueLabel =
        issueCount > 0 ? `${issueCount} format issue${issueCount === 1 ? "" : "s"}` : "malformed output";
      return willRetry
        ? `Recovered ${issueLabel} — injecting corrective reprompt`
        : `Malformed output retry budget exhausted (${issueLabel})`;
    }
    case "limit_reached": {
      const limit = typeof out.limit === "string" ? out.limit : null;
      const status = typeof out.status === "string" ? out.status : null;
      return [
        limit ? `Guardrail triggered: ${limit}` : "Execution guardrail triggered",
        status ? `→ ${status}` : null,
      ]
        .filter(Boolean)
        .join(" ");
    }
    case "tool_call": {
      if (event.tool_name === "get_service_status" && typeof out.service_name === "string") {
        const status = typeof out.status === "string" ? out.status : "";
        const errRate =
          typeof out.error_rate_pct === "number" ? `${out.error_rate_pct}% err` : null;
        const latency =
          typeof out.latency_p95_ms === "number" ? `p95 ${out.latency_p95_ms}ms` : null;
        return [out.service_name, status, errRate, latency].filter(Boolean).join(" · ");
      }
      if (event.tool_name === "search_knowledge_base" && typeof out.total_hits === "number") {
        const q = typeof inp.query === "string" ? `"${inp.query}"` : "";
        return `${out.total_hits} KB hit${out.total_hits === 1 ? "" : "s"} ${q}`.trim();
      }
      if (event.tool_name === "create_incident" && typeof out.incident_id === "string") {
        const sev = typeof out.severity === "string" ? `[${out.severity}] ` : "";
        const title = typeof out.title === "string" ? out.title : "";
        return `Created ${out.incident_id}: ${sev}${title}`.trim();
      }
      return null;
    }
    case "run_completed":
      return "Agent finished and produced a final response.";
    case "run_cancelled":
      return event.error?.message ?? "Run cancelled by operator.";
    default:
      return null;
  }
}

function extractRequestedToolCalls(
  outputPayload: Record<string, unknown> | null | undefined,
): string[] {
  if (!outputPayload) return [];
  const raw = outputPayload.tool_calls;
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item) => {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") {
        const name = (item as Record<string, unknown>).name;
        if (typeof name === "string") return name;
      }
      return null;
    })
    .filter((v): v is string => v !== null);
}

export function TraceStepCard({ event, previousReasoning }: TraceStepCardProps) {
  const { copiedKey: copiedBlock, copy } = useCopyFeedback<"input" | "output">();

  const tone = getEventTone(event.event_type);
  const label = EVENT_LABELS[event.event_type] ?? event.event_type;
  const summary = renderSummary(event);
  const requestedTools =
    event.event_type === "llm_call" ? extractRequestedToolCalls(event.output_payload) : [];

  const trimmedReasoning = event.reasoning?.trim() ?? "";
  const isDuplicateGateReasoning =
    (event.event_type === "approval_requested" || event.event_type === "input_requested") &&
    Boolean(previousReasoning?.trim()) &&
    trimmedReasoning === previousReasoning?.trim();
  const showReasoning =
    Boolean(trimmedReasoning) &&
    event.event_type !== "run_completed" &&
    event.event_type !== "run_failed" &&
    !isDuplicateGateReasoning;

  const totalTokens = event.usage?.total_tokens;
  const inputTokens = event.usage?.input_tokens;
  const outputTokens = event.usage?.output_tokens;
  const hasInputPayload =
    event.input_payload !== null &&
    event.input_payload !== undefined &&
    Object.keys(event.input_payload).length > 0;
  const hasOutputPayload =
    event.output_payload !== null &&
    event.output_payload !== undefined &&
    Object.keys(event.output_payload).length > 0;

  return (
    <article className={`step-card step-card--${tone}`}>
      <div className="step-card__header">
        <div className="step-card__title-group">
          <span className="step-seq mono">#{event.seq}</span>
          <span className={`event-pill event-pill--${tone}`}>{label}</span>
          {event.tool_name && <span className="tool-badge mono">{event.tool_name}</span>}
          {event.attempt !== null && event.attempt !== undefined && (
            <span className="meta-tag mono">attempt {event.attempt}</span>
          )}
        </div>
        <div className="step-card__meta">
          {event.step > 0 && <span className="meta-tag mono">step {event.step}</span>}
          {event.duration_ms !== null && event.duration_ms !== undefined && (
            <span className="meta-tag mono">{formatDurationMs(event.duration_ms)}</span>
          )}
          {typeof totalTokens === "number" && totalTokens > 0 && (
            <span
              className="meta-tag mono"
              title={`Input: ${formatNumber(inputTokens)} · Output: ${formatNumber(outputTokens)}`}
            >
              {formatNumber(totalTokens)} tok
            </span>
          )}
          <span className="meta-time mono">{formatTime(event.timestamp)}</span>
        </div>
      </div>

      {showReasoning && (
        <div className="step-reasoning">
          <span className="step-reasoning__label">Reasoning</span>
          <p className="step-reasoning__text">{trimmedReasoning}</p>
        </div>
      )}

      {requestedTools.length > 0 && (
        <div className="step-tools-requested">
          <span className="muted">Next tools:</span>
          {requestedTools.map((tool, idx) => (
            <span key={`${tool}-${idx}`} className="tool-badge mono">
              {tool}
            </span>
          ))}
        </div>
      )}

      {summary && <p className="step-summary">{summary}</p>}

      {event.error && (
        <div className="step-error-box">
          <span className="step-error-box__code mono">{event.error.code}</span>
          <span className="step-error-box__msg">{event.error.message}</span>
        </div>
      )}

      {(hasInputPayload || hasOutputPayload) &&
        event.event_type !== "run_started" &&
        event.event_type !== "run_completed" && (
          <div className="payload-toggles">
            {hasInputPayload && event.input_payload && (
              <details className="payload-details">
                <summary className="payload-summary">Input JSON</summary>
                <div className="code-block-wrap">
                  <div className="code-block-toolbar">
                    <button
                      type="button"
                      className="btn btn--copy"
                      onClick={() => void copy("input", prettyJson(event.input_payload))}
                    >
                      {copiedBlock === "input" ? "Copied!" : "Copy JSON"}
                    </button>
                  </div>
                  <pre className="code-block mono">{prettyJson(event.input_payload)}</pre>
                </div>
              </details>
            )}
            {hasOutputPayload && event.output_payload && (
              <details className="payload-details">
                <summary className="payload-summary">Output JSON</summary>
                <div className="code-block-wrap">
                  <div className="code-block-toolbar">
                    <button
                      type="button"
                      className="btn btn--copy"
                      onClick={() => void copy("output", prettyJson(event.output_payload))}
                    >
                      {copiedBlock === "output" ? "Copied!" : "Copy JSON"}
                    </button>
                  </div>
                  <pre className="code-block mono">{prettyJson(event.output_payload)}</pre>
                </div>
              </details>
            )}
          </div>
        )}
    </article>
  );
}
