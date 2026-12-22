import { useEffect, useMemo, useRef, useState } from "react";
import {
  buildChatItems,
  extractLatestIncidentRef,
  type AssistantTurnItem,
  type PendingUserMessage,
} from "../chatTurns";
import { useCopyFeedback } from "../hooks/useCopyFeedback";
import type {
  CreateRunRequest,
  RunResponse,
  SubmitApprovalRequest,
  TraceEventResponse,
} from "../types";
import {
  formatCompactDuration,
  formatCompactTokens,
  formatDateTime,
  formatNumber,
  formatRunStatus,
  isActiveRunStatus,
  isCancellableStatus,
  isRetryableStatus,
  OPIK_UI_URL,
  prettyJson,
} from "../utils";
import { ActivityStepper } from "./ActivityStepper";
import { ChatComposer } from "./ChatComposer";
import { InlineApprovalCard } from "./InlineApprovalCard";
import { SimpleMarkdown } from "./SimpleMarkdown";
import { TraceStepCard } from "./TraceStepCard";

export type StreamState =
  | "idle"
  | "connecting"
  | "live"
  | "reconnecting"
  | "disconnected"
  | "ended";

export interface TicketSelectionTarget {
  kind: "incident" | "approval";
  id: string;
}

interface QuickScenario {
  id: string;
  label: string;
  payload: CreateRunRequest;
}

const QUICK_SCENARIOS: QuickScenario[] = [
  {
    id: "checkout-payments",
    label: "Are checkout & payments down?",
    payload: {
      objective:
        "Hey, customers are saying checkout is failing right now — can you check what's going on with payments and help escalate if it's a real outage?",
    },
  },
  {
    id: "pre-deploy-auth",
    label: "Check login health before release",
    payload: {
      objective:
        "We're about to push a release — can you quickly check if auth-service looks healthy right now?",
    },
  },
  {
    id: "prod-sluggish",
    label: "Something feels slow in prod",
    payload: {
      objective:
        "Hey, things feel really sluggish in production right now. Not sure which service it is — can you help me narrow it down?",
    },
  },
  {
    id: "rollback-runbook",
    label: "Payments rollback runbook",
    payload: {
      objective:
        "Can you check our internal runbooks for how to handle a payments-api rollback or database connection pool issue?",
    },
  },
];

interface ChatWorkspaceProps {
  run: RunResponse | null;
  events: TraceEventResponse[];
  streamState: StreamState;
  streamError: string | null;
  loading: boolean;
  creatingRun: boolean;
  composerFocusNonce: number;
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  onOpenMobileSidebar: () => void;
  onCreateRun: (payload: CreateRunRequest) => Promise<void>;
  onNewChat: () => void;
  onReconnectStream: () => void;
  onSubmitApproval: (runId: string, payload: SubmitApprovalRequest) => Promise<void>;
  onSubmitInput: (runId: string, message: string) => Promise<void>;
  onCancelRun: (runId: string) => Promise<void>;
  onRetryRun: (run: RunResponse) => Promise<void>;
  onOpenTicket: (target?: TicketSelectionTarget) => void;
}

function SidebarToggleIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" strokeWidth="1.8" />
      <path d="M9 4v16" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  );
}

function AssistantAvatar() {
  return (
    <div className="assistant-avatar" aria-hidden="true">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
        <path
          d="M4 12h3.5l2.2-5 2.6 10 2.2-5H20"
          stroke="currentColor"
          strokeWidth="2.3"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
}

export function ChatWorkspace({
  run,
  events,
  streamState,
  streamError,
  loading,
  creatingRun,
  composerFocusNonce,
  sidebarCollapsed,
  onExpandSidebar,
  onOpenMobileSidebar,
  onCreateRun,
  onNewChat,
  onReconnectStream,
  onSubmitApproval,
  onSubmitInput,
  onCancelRun,
  onRetryRun,
  onOpenTicket,
}: ChatWorkspaceProps) {
  const [viewMode, setViewMode] = useState<"chat" | "trace">("chat");
  const [pendingUserMessage, setPendingUserMessage] = useState<PendingUserMessage | null>(null);
  const [optionBusy, setOptionBusy] = useState<string | null>(null);
  const [optionError, setOptionError] = useState<string | null>(null);
  const [headerBusy, setHeaderBusy] = useState<"cancel" | "retry" | null>(null);
  const [headerError, setHeaderError] = useState<string | null>(null);
  const [scenarioError, setScenarioError] = useState<string | null>(null);

  const { copiedKey, copy, reset: resetCopy } = useCopyFeedback<string>();
  const scrollBodyRef = useRef<HTMLDivElement | null>(null);
  const isNearBottomRef = useRef(true);

  useEffect(() => {
    setViewMode("chat");
    setPendingUserMessage(null);
    setOptionBusy(null);
    setOptionError(null);
    setHeaderError(null);
    setScenarioError(null);
    resetCopy();
    isNearBottomRef.current = true;
  }, [run?.run_id, resetCopy]);

  // Clear optimistic user bubble once matching input_received arrives
  useEffect(() => {
    if (!pendingUserMessage) return;
    const confirmed = events.some(
      (ev) => ev.event_type === "input_received" && ev.seq > pendingUserMessage.afterSeq,
    );
    if (confirmed || (run && !isActiveRunStatus(run.status))) {
      setPendingUserMessage(null);
    }
  }, [events, pendingUserMessage, run]);

  const chatItems = useMemo(
    () => (run ? buildChatItems(run, events, pendingUserMessage) : []),
    [run, events, pendingUserMessage],
  );

  const latestIncident = useMemo(() => extractLatestIncidentRef(events), [events]);

  const handleScroll = () => {
    const el = scrollBodyRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    isNearBottomRef.current = distanceFromBottom < 120;
  };

  useEffect(() => {
    const el = scrollBodyRef.current;
    if (!el) return;
    if (viewMode === "trace") {
      el.scrollTop = 0;
      return;
    }
    if (!isNearBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [chatItems.length, events.length, run?.status, viewMode]);

  const handleStartScenario = async (scenario: QuickScenario) => {
    setScenarioError(null);
    try {
      await onCreateRun(scenario.payload);
    } catch (err) {
      setScenarioError(err instanceof Error ? err.message : "Failed to start scenario.");
    }
  };

  const handleSendInput = async (message: string, tag: "clarification" | "followup") => {
    if (!run) return;
    const maxSeq = events.reduce((max, ev) => Math.max(max, ev.seq), 0);
    setPendingUserMessage({ text: message, afterSeq: maxSeq, tag });
    isNearBottomRef.current = true;
    try {
      await onSubmitInput(run.run_id, message);
    } catch (err) {
      setPendingUserMessage(null);
      throw err;
    }
  };

  const handleOptionReply = async (option: string) => {
    setOptionError(null);
    setOptionBusy(option);
    try {
      await handleSendInput(option, "clarification");
    } catch (err) {
      setOptionError(err instanceof Error ? err.message : "Failed to send reply.");
    } finally {
      setOptionBusy(null);
    }
  };

  const handleHeaderCancel = async () => {
    if (!run) return;
    setHeaderError(null);
    setHeaderBusy("cancel");
    try {
      await onCancelRun(run.run_id);
    } catch (err) {
      setHeaderError(err instanceof Error ? err.message : "Failed to cancel run.");
    } finally {
      setHeaderBusy(null);
    }
  };

  const handleHeaderRetry = async () => {
    if (!run) return;
    setHeaderError(null);
    setHeaderBusy("retry");
    try {
      await onRetryRun(run);
    } catch (err) {
      setHeaderError(err instanceof Error ? err.message : "Failed to retry run.");
    } finally {
      setHeaderBusy(null);
    }
  };

  // =========================================================================
  // Empty / New Chat state (ChatGPT / Claude centered hero composer)
  // =========================================================================
  if (!run) {
    return (
      <section className="chat-canvas" aria-label="New chat">
        <div className="chat-topbar chat-topbar--minimal">
          <div className="chat-topbar__left">
            {sidebarCollapsed && (
              <button
                type="button"
                className="icon-btn"
                onClick={onExpandSidebar}
                aria-label="Open sidebar"
                title="Open sidebar"
              >
                <SidebarToggleIcon />
              </button>
            )}
            <button
              type="button"
              className="icon-btn chat-topbar__mobile-btn"
              onClick={onOpenMobileSidebar}
              aria-label="Open chat history"
            >
              <SidebarToggleIcon />
            </button>
            <span className="chat-topbar__brand-mobile">Ops Assistant</span>
          </div>
        </div>

        <div className="chat-scroll-body chat-scroll-body--welcome">
          <div className="welcome-panel">
            <div className="welcome-hero">
              <div className="welcome-hero__mark" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M4 12h3.5l2.2-5 2.6 10 2.2-5H20"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <h1 className="welcome-hero__title">What can I help investigate?</h1>
              <p className="welcome-hero__subtitle">
                Check service health, consult internal runbooks, or escalate confirmed incidents.
              </p>
            </div>

            {scenarioError && (
              <div className="inline-alert inline-alert--error">{scenarioError}</div>
            )}

            <ChatComposer
              run={null}
              variant="hero"
              submitting={creatingRun}
              focusNonce={composerFocusNonce}
              onCreateRun={onCreateRun}
              onSubmitInput={handleSendInput}
              onCancelRun={handleHeaderCancel}
              onRetryRun={handleHeaderRetry}
              onNewChat={onNewChat}
            />

            <div className="prompt-chips" role="list" aria-label="Suggested prompts">
              {QUICK_SCENARIOS.map((scenario) => (
                <button
                  key={scenario.id}
                  type="button"
                  className="prompt-chip"
                  onClick={() => void handleStartScenario(scenario)}
                  disabled={creatingRun}
                >
                  {scenario.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>
    );
  }

  // =========================================================================
  // Active / Historical Chat Detail View
  // =========================================================================
  const active = isActiveRunStatus(run.status);
  const cancellable = isCancellableStatus(run.status);
  const retryable = isRetryableStatus(run.status);

  const metricsParts: string[] = [];
  if (run.step_count > 0) {
    metricsParts.push(`${run.step_count} ${run.step_count === 1 ? "step" : "steps"}`);
  }
  const durStr = formatCompactDuration(run.usage.total_latency_ms);
  if (durStr) metricsParts.push(durStr);
  if (run.usage.total_tokens > 0) {
    metricsParts.push(`${formatCompactTokens(run.usage.total_tokens)} tok`);
  }

  const lastAssistantIdx = chatItems.reduce(
    (last, item, idx) => (item.type === "assistant" ? idx : last),
    -1,
  );

  let lastSeenReasoning: string | null = null;
  const traceCards = events.map((event) => {
    const previousReasoning = lastSeenReasoning;
    if (event.reasoning && event.reasoning.trim()) {
      lastSeenReasoning = event.reasoning.trim();
    }
    return (
      <TraceStepCard
        key={event.trace_id || `${event.run_id}-${event.seq}`}
        event={event}
        previousReasoning={previousReasoning}
      />
    );
  });

  const renderAssistantTurn = (turn: AssistantTurnItem, idx: number) => {
    const isFinalTurn = idx === lastAssistantIdx;
    const ticketRef = turn.createdIncident ?? (isFinalTurn ? latestIncident : null);
    const copyId = `resp-${turn.id}`;

    return (
      <div key={turn.id} className="message-row message-row--assistant">
        <AssistantAvatar />

        <div className="assistant-col">
          <ActivityStepper turn={turn} onOpenTrace={() => setViewMode("trace")} />

          {/* Clarification Question */}
          {turn.clarification && (
            <div
              className={`clarification-block ${
                !turn.clarification.answered && run.status === "WAITING_INPUT"
                  ? "clarification-block--active"
                  : ""
              }`}
            >
              {!turn.clarification.answered && run.status === "WAITING_INPUT" && (
                <span className="mini-pill mini-pill--violet">Clarification needed</span>
              )}

              <p className="clarification-question">{turn.clarification.question}</p>
              {turn.clarification.context && (
                <p className="clarification-context">{turn.clarification.context}</p>
              )}

              {!turn.clarification.answered &&
                run.status === "WAITING_INPUT" &&
                turn.clarification.suggestedOptions.length > 0 && (
                  <div className="clarification-options">
                    {turn.clarification.suggestedOptions.map((opt) => (
                      <button
                        key={opt}
                        type="button"
                        className="option-pill"
                        onClick={() => void handleOptionReply(opt)}
                        disabled={optionBusy !== null}
                      >
                        {optionBusy === opt ? "Sending..." : opt}
                      </button>
                    ))}
                  </div>
                )}

              {!turn.clarification.answered && optionError && (
                <div className="inline-alert inline-alert--error">{optionError}</div>
              )}
            </div>
          )}

          {/* Inline WAITING_APPROVAL Proposed Incident Card */}
          {turn.approvalGate &&
            !turn.approvalGate.decided &&
            run.status === "WAITING_APPROVAL" &&
            run.pending_approval && (
              <InlineApprovalCard
                approval={run.pending_approval}
                onSubmit={(payload) => onSubmitApproval(run.run_id, payload)}
                onOpenInTickets={() =>
                  onOpenTicket({
                    kind: "approval",
                    id: run.pending_approval!.approval_id,
                  })
                }
              />
            )}

          {/* Assistant Final Answer — clean borderless prose like Claude / ChatGPT */}
          {turn.finalResponse && (
            <article className="assistant-prose">
              <SimpleMarkdown content={turn.finalResponse} />

              <div className="assistant-actions">
                <button
                  type="button"
                  className={`subtle-action-btn ${
                    copiedKey === copyId ? "subtle-action-btn--copied" : ""
                  }`}
                  onClick={() => void copy(copyId, turn.finalResponse ?? "")}
                >
                  {copiedKey === copyId ? "✓ Copied" : "Copy"}
                </button>

                {turn.completedAt && (
                  <span className="assistant-actions__time">
                    {formatDateTime(turn.completedAt)}
                  </span>
                )}

                {ticketRef && (
                  <button
                    type="button"
                    className="ticket-link-pill"
                    onClick={() =>
                      onOpenTicket({
                        kind: "incident",
                        id: ticketRef.incidentId,
                      })
                    }
                  >
                    View Ticket{ticketRef.severity ? ` · ${ticketRef.severity}` : ""} →
                  </button>
                )}
              </div>
            </article>
          )}

          {/* Error / Limit Termination Notice */}
          {turn.errorStatus && (
            <section className="chat-termination-card chat-termination-card--error">
              <div className="chat-termination-card__header">
                <div className="chat-termination-card__title-group">
                  <span className={`status-badge status-badge--${turn.errorStatus.toLowerCase()}`}>
                    {formatRunStatus(turn.errorStatus)}
                  </span>
                  <h4 className="chat-termination-card__title">
                    {turn.errorCode ?? "Run did not complete"}
                  </h4>
                </div>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => void handleHeaderRetry()}
                  disabled={headerBusy !== null || creatingRun}
                >
                  {headerBusy === "retry" || creatingRun ? "Retrying..." : "Retry"}
                </button>
              </div>

              <p className="chat-termination-card__msg">
                {turn.errorMessage ?? "The run terminated before producing a final response."}
              </p>

              {turn.errorDetails && Object.keys(turn.errorDetails).length > 0 && (
                <details className="payload-details">
                  <summary className="payload-summary">Error details</summary>
                  <div className="code-block-wrap">
                    <div className="code-block-toolbar">
                      <button
                        type="button"
                        className="btn btn--copy"
                        onClick={() =>
                          void copy(`err-${turn.id}`, prettyJson(turn.errorDetails))
                        }
                      >
                        {copiedKey === `err-${turn.id}` ? "Copied!" : "Copy JSON"}
                      </button>
                    </div>
                    <pre className="code-block mono">{prettyJson(turn.errorDetails)}</pre>
                  </div>
                </details>
              )}
            </section>
          )}

          {/* Cancelled Card */}
          {turn.cancelledMessage && (
            <section className="chat-termination-card chat-termination-card--cancelled">
              <div className="chat-termination-card__header">
                <div className="chat-termination-card__title-group">
                  <span className="status-badge status-badge--cancelled">Cancelled</span>
                  <h4 className="chat-termination-card__title">Run Cancelled</h4>
                </div>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => void handleHeaderRetry()}
                  disabled={headerBusy !== null || creatingRun}
                >
                  {headerBusy === "retry" || creatingRun ? "Retrying..." : "Retry"}
                </button>
              </div>
              <p className="muted">{turn.cancelledMessage}</p>
            </section>
          )}
        </div>
      </div>
    );
  };

  const showStatusPill =
    active ||
    run.status === "WAITING_APPROVAL" ||
    run.status === "WAITING_INPUT" ||
    run.status !== "COMPLETED";

  return (
    <section className="chat-canvas" aria-label="Active chat conversation">
      {/* Slim Minimal Chat Topbar */}
      <header className="chat-topbar">
        <div className="chat-topbar__left">
          {sidebarCollapsed && (
            <button
              type="button"
              className="icon-btn"
              onClick={onExpandSidebar}
              aria-label="Open sidebar"
              title="Open sidebar"
            >
              <SidebarToggleIcon />
            </button>
          )}

          <button
            type="button"
            className="icon-btn chat-topbar__mobile-btn"
            onClick={onOpenMobileSidebar}
            aria-label="Open chat history"
          >
            <SidebarToggleIcon />
          </button>

          <h2 className="chat-topbar__title" title={run.objective}>
            {run.objective}
          </h2>

          {active && streamState === "live" ? (
            <span className="sse-badge sse-badge--live">
              <span className="pulse-dot" />
              Live
            </span>
          ) : streamState === "disconnected" ? (
            <span className="sse-badge sse-badge--error">Disconnected</span>
          ) : streamState === "reconnecting" ? (
            <span className="sse-badge sse-badge--warn">Reconnecting...</span>
          ) : showStatusPill ? (
            <span className={`status-badge status-badge--${run.status.toLowerCase()}`}>
              {active && <span className="pulse-dot" />}
              {formatRunStatus(run.status)}
            </span>
          ) : null}
        </div>

        <div className="chat-topbar__right">
          <div className="segmented-toggle" role="tablist" aria-label="Chat view mode">
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "chat"}
              className={`segmented-toggle__btn ${
                viewMode === "chat" ? "segmented-toggle__btn--active" : ""
              }`}
              onClick={() => setViewMode("chat")}
            >
              Chat
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "trace"}
              className={`segmented-toggle__btn ${
                viewMode === "trace" ? "segmented-toggle__btn--active" : ""
              }`}
              onClick={() => setViewMode("trace")}
            >
              Trace
            </button>
          </div>

          {retryable && (
            <button
              type="button"
              className="btn btn--secondary btn--xs"
              onClick={() => void handleHeaderRetry()}
              disabled={headerBusy !== null || creatingRun}
            >
              {headerBusy === "retry" || creatingRun ? "Retrying..." : "Retry"}
            </button>
          )}

          {cancellable && (
            <button
              type="button"
              className="btn btn--danger-outline btn--xs"
              onClick={() => void handleHeaderCancel()}
              disabled={headerBusy !== null}
            >
              {headerBusy === "cancel"
                ? active
                  ? "Stopping..."
                  : "Cancelling..."
                : active
                  ? "Stop"
                  : "Cancel"}
            </button>
          )}
        </div>
      </header>

      {/* Contextual Error Alerts */}
      {(streamError || headerError) && (
        <div className="chat-alerts-bar">
          {headerError && <div className="inline-alert inline-alert--error">{headerError}</div>}
          {streamError && (
            <div
              className={`inline-alert ${
                streamState === "disconnected" ? "inline-alert--error" : "inline-alert--warn"
              }`}
            >
              <span>{streamError}</span>
              <button
                type="button"
                className="btn btn--ghost btn--xs"
                onClick={onReconnectStream}
              >
                Reconnect
              </button>
            </div>
          )}
        </div>
      )}

      {/* Main Scrollable Thread / Trace Body */}
      <div ref={scrollBodyRef} className="chat-scroll-body" onScroll={handleScroll}>
        {viewMode === "chat" ? (
          <div className="chat-thread">
            {chatItems.map((item, idx) => {
              if (item.type === "user") {
                return (
                  <div key={item.id} className="message-row message-row--user">
                    <div className="user-bubble" title={formatDateTime(item.timestamp)}>
                      {item.tag && (
                        <span className="user-bubble__tag">
                          {item.tag === "clarification" ? "Clarification" : "Follow-up"}
                        </span>
                      )}
                      <p className="user-bubble__text">{item.text}</p>
                    </div>
                  </div>
                );
              }
              return renderAssistantTurn(item, idx);
            })}
          </div>
        ) : (
          <div className="trace-inspector">
            <div className="trace-inspector__bar">
              <div className="trace-inspector__ids">
                <button
                  type="button"
                  className={`id-chip mono ${copiedKey === "trace_run_id" ? "id-chip--copied" : ""}`}
                  onClick={() => void copy("trace_run_id", run.run_id)}
                  title="Copy run_id"
                >
                  <span className="muted">run:</span>{" "}
                  {copiedKey === "trace_run_id" ? "Copied!" : run.run_id}
                </button>
                <button
                  type="button"
                  className={`id-chip mono ${copiedKey === "thread_id" ? "id-chip--copied" : ""}`}
                  onClick={() => void copy("thread_id", run.thread_id)}
                  title="Copy thread_id"
                >
                  <span className="muted">thread:</span>{" "}
                  {copiedKey === "thread_id" ? "Copied!" : run.thread_id}
                </button>
                {metricsParts.length > 0 && (
                  <span
                    className="metrics-pill mono"
                    title={`Steps: ${run.step_count}/${run.config.max_steps} · LLM calls: ${run.usage.llm_calls} · Tool calls: ${run.usage.tool_calls} · Input: ${formatNumber(run.usage.input_tokens)} · Output: ${formatNumber(run.usage.output_tokens)}`}
                  >
                    {metricsParts.join(" · ")}
                  </span>
                )}
                <span className="count-pill">{events.length} events</span>
              </div>

              <a
                href={OPIK_UI_URL}
                target="_blank"
                rel="noreferrer"
                className="btn btn--secondary btn--xs"
              >
                Open in Opik ↗
              </a>
            </div>

            {loading && events.length === 0 ? (
              <div className="timeline-loading">
                <span className="spinner" />
                <span className="muted">Loading execution trace...</span>
              </div>
            ) : events.length === 0 ? (
              <div className="timeline-loading">
                {active ? (
                  <>
                    <span className="spinner" />
                    <span className="muted">Waiting for worker to claim run...</span>
                  </>
                ) : (
                  <span className="muted">No trace events recorded yet.</span>
                )}
              </div>
            ) : (
              <div className="timeline-list">{traceCards}</div>
            )}

            {active && events.length > 0 && (
              <div className="timeline-live-footer">
                <span className="spinner" />
                <span>
                  {run.status === "QUEUED"
                    ? "Queued — waiting for worker..."
                    : "Agent is reasoning and executing next step..."}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Pinned Bottom Floating Composer */}
      <ChatComposer
        run={run}
        variant="dock"
        submitting={creatingRun}
        focusNonce={composerFocusNonce}
        onCreateRun={onCreateRun}
        onSubmitInput={handleSendInput}
        onCancelRun={handleHeaderCancel}
        onRetryRun={handleHeaderRetry}
        onNewChat={onNewChat}
      />
    </section>
  );
}
