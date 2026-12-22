import { useEffect, useRef, useState } from "react";
import type { ActivityStepItem, AssistantTurnItem } from "../chatTurns";
import { formatCompactDuration } from "../utils";

interface ActivityStepperProps {
  turn: AssistantTurnItem;
  onOpenTrace: () => void;
}

function getStepIcon(kind: ActivityStepItem["kind"]): { symbol: string; tone: string } {
  switch (kind) {
    case "tool_ok":
    case "approval_approved":
      return { symbol: "✓", tone: "ok" };
    case "tool_retry":
    case "llm_recovery":
      return { symbol: "↻", tone: "warn" };
    case "tool_error":
    case "approval_rejected":
    case "limit_reached":
      return { symbol: "✕", tone: "error" };
  }
}

export function ActivityStepper({ turn, onOpenTrace }: ActivityStepperProps) {
  const [manualExpanded, setManualExpanded] = useState<boolean | null>(null);
  const prevStreamingRef = useRef(turn.isStreaming);

  useEffect(() => {
    if (prevStreamingRef.current && !turn.isStreaming) {
      setManualExpanded(null);
    }
    prevStreamingRef.current = turn.isStreaming;
  }, [turn.isStreaming]);

  const hasContent =
    turn.isStreaming || turn.activities.length > 0 || turn.llmCallCount > 0;

  if (!hasContent) {
    return null;
  }

  const isExpanded = manualExpanded !== null ? manualExpanded : turn.isStreaming;

  const summaryLabel = (() => {
    if (turn.isStreaming) {
      return turn.activeStepLabel ?? "Thinking...";
    }
    const parts: string[] = [];
    if (turn.toolCallCount > 0) {
      parts.push(`Used ${turn.toolCallCount} ${turn.toolCallCount === 1 ? "tool" : "tools"}`);
    } else if (turn.llmCallCount > 0) {
      parts.push(
        `Reasoned in ${turn.llmCallCount} ${turn.llmCallCount === 1 ? "step" : "steps"}`,
      );
    }
    const dur = formatCompactDuration(turn.durationMs);
    if (dur) parts.push(dur);
    return parts.join(" · ") || "Agent activity";
  })();

  return (
    <div className={`thought-disclosure ${turn.isStreaming ? "thought-disclosure--live" : ""}`}>
      <div className="thought-disclosure__bar">
        <button
          type="button"
          className="thought-disclosure__toggle"
          onClick={() => setManualExpanded(!isExpanded)}
          aria-expanded={isExpanded}
        >
          {turn.isStreaming ? (
            <span className="spinner spinner--xs" aria-hidden="true" />
          ) : (
            <svg
              className={`thought-disclosure__chevron ${isExpanded ? "thought-disclosure__chevron--open" : ""}`}
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M9 6l6 6-6 6"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          )}
          <span className="thought-disclosure__label">{summaryLabel}</span>
        </button>

        <button
          type="button"
          className="thought-disclosure__trace-btn"
          onClick={onOpenTrace}
          title="Inspect step-by-step trace & JSON payloads"
        >
          Trace
        </button>
      </div>

      {isExpanded && (
        <div className="thought-disclosure__body">
          {turn.activities.length > 0 ? (
            <ul className="activity-list">
              {turn.activities.map((step) => {
                const { symbol, tone } = getStepIcon(step.kind);
                return (
                  <li key={step.id} className="activity-row">
                    <span
                      className={`activity-row__icon activity-row__icon--${tone}`}
                      aria-hidden="true"
                    >
                      {symbol}
                    </span>
                    <span className="activity-row__content">
                      <span
                        className={`activity-row__label ${
                          step.kind === "tool_ok" || step.kind === "tool_error" ? "mono" : ""
                        }`}
                      >
                        {step.label}
                      </span>
                      {step.detail && (
                        <span className="activity-row__detail"> — {step.detail}</span>
                      )}
                    </span>
                  </li>
                );
              })}
            </ul>
          ) : (
            !turn.isStreaming && (
              <div className="activity-row">
                <span className="activity-row__icon activity-row__icon--ok" aria-hidden="true">
                  ✓
                </span>
                <span className="activity-row__content">
                  <span className="activity-row__detail">
                    Answered directly in {turn.llmCallCount}{" "}
                    {turn.llmCallCount === 1 ? "step" : "steps"}
                  </span>
                </span>
              </div>
            )
          )}

          {turn.isStreaming && turn.activities.length > 0 && turn.activeStepLabel && (
            <div className="activity-row activity-row--active">
              <span className="spinner spinner--xs" aria-hidden="true" />
              <span className="activity-row__active-text">{turn.activeStepLabel}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
