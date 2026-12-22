import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import type { CreateRunRequest, FaultMode, FaultRule, RunResponse } from "../types";
import { isActiveRunStatus, isRetryableStatus } from "../utils";

const FAULT_TOOLS = ["get_service_status", "search_knowledge_base"] as const;

const FAULT_MODES: { value: FaultMode; label: string }[] = [
  { value: "transient_error", label: "Transient error (retries & recovers)" },
  { value: "timeout", label: "Timeout" },
  { value: "permanent_error", label: "Permanent error (no retry)" },
  { value: "malformed_output", label: "Malformed tool output" },
];

interface ChatComposerProps {
  run: RunResponse | null;
  variant?: "dock" | "hero";
  submitting: boolean;
  focusNonce: number;
  onCreateRun: (payload: CreateRunRequest) => Promise<void>;
  onSubmitInput: (message: string, tag: "clarification" | "followup") => Promise<void>;
  onCancelRun: () => Promise<void>;
  onRetryRun: () => Promise<void>;
  onNewChat: () => void;
}

export function ChatComposer({
  run,
  variant = "dock",
  submitting,
  focusNonce,
  onCreateRun,
  onSubmitInput,
  onCancelRun,
  onRetryRun,
  onNewChat,
}: ChatComposerProps) {
  const [text, setText] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [maxSteps, setMaxSteps] = useState("");
  const [faultTool, setFaultTool] = useState("");
  const [faultMode, setFaultMode] = useState<FaultMode>("transient_error");
  const [failTimes, setFailTimes] = useState("1");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const settingsWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setText("");
    setError(null);
    setShowSettings(false);
  }, [run?.run_id, run?.status]);

  useEffect(() => {
    if (focusNonce > 0) {
      textareaRef.current?.focus();
    }
  }, [focusNonce]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
    el.style.overflowY = el.scrollHeight > 180 ? "auto" : "hidden";
  }, [text, run?.run_id]);

  useEffect(() => {
    if (!showSettings) return;
    const handleOutsideClick = (ev: MouseEvent) => {
      if (settingsWrapRef.current && !settingsWrapRef.current.contains(ev.target as Node)) {
        setShowSettings(false);
      }
    };
    const handleEscape = (ev: globalThis.KeyboardEvent) => {
      if (ev.key === "Escape") setShowSettings(false);
    };
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [showSettings]);

  const isNewChat = run === null;
  const isActive = run !== null && isActiveRunStatus(run.status);
  const isWaitingInput = run?.status === "WAITING_INPUT";
  const isWaitingApproval = run?.status === "WAITING_APPROVAL";
  const isCompleted = run?.status === "COMPLETED";
  const isRetryable = run !== null && isRetryableStatus(run.status);

  const hasAdvancedConfig = Boolean(maxSteps.trim() || faultTool);
  const isInputDisabled = busy || submitting;

  const handleSubmit = async (e?: FormEvent) => {
    e?.preventDefault();
    setError(null);
    const trimmed = text.trim();
    if (!trimmed) return;

    if (isNewChat) {
      const payload: CreateRunRequest = { objective: trimmed };

      if (maxSteps.trim()) {
        const parsedSteps = Number.parseInt(maxSteps.trim(), 10);
        if (Number.isNaN(parsedSteps) || parsedSteps < 1 || parsedSteps > 30) {
          setError("Max steps must be an integer between 1 and 30.");
          setShowSettings(true);
          return;
        }
        payload.config = { max_steps: parsedSteps };
      }

      if (faultTool) {
        const rule: FaultRule = { mode: faultMode };
        if (faultMode === "transient_error") {
          const parsedFails = Number.parseInt(failTimes.trim(), 10);
          if (!Number.isNaN(parsedFails) && parsedFails >= 1) {
            rule.fail_times = parsedFails;
          }
        }
        payload.debug_faults = { [faultTool]: rule };
      }

      setBusy(true);
      try {
        await onCreateRun(payload);
        setText("");
        setShowSettings(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to start chat.");
      } finally {
        setBusy(false);
      }
      return;
    }

    if (isWaitingInput || isCompleted) {
      setBusy(true);
      try {
        await onSubmitInput(trimmed, isWaitingInput ? "clarification" : "followup");
        setText("");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to send message.");
      } finally {
        setBusy(false);
      }
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !isInputDisabled) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  const handleCancelClick = async () => {
    setError(null);
    setBusy(true);
    try {
      await onCancelRun();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel run.");
    } finally {
      setBusy(false);
    }
  };

  const handleRetryClick = async () => {
    setError(null);
    setBusy(true);
    try {
      await onRetryRun();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry run.");
    } finally {
      setBusy(false);
    }
  };

  // Context 1: Actively running / queued
  if (isActive) {
    return (
      <div className="composer-dock">
        <div className="composer-inner">
          {error && <div className="inline-alert inline-alert--error composer-error">{error}</div>}
          <div className="composer-status-bar">
            <div className="composer-status-bar__left">
              <span className="spinner spinner--sm" aria-hidden="true" />
              <span>
                {run.status === "QUEUED"
                  ? "Queued — waiting for worker..."
                  : "Assistant is working..."}
              </span>
            </div>
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() => void handleCancelClick()}
              disabled={busy}
            >
              {busy ? "Stopping..." : "Stop"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Context 2: Waiting for human ticket approval
  if (isWaitingApproval) {
    return (
      <div className="composer-dock">
        <div className="composer-inner">
          <div className="composer-hint-bar composer-hint-bar--amber">
            <span className="history-dot history-dot--amber" aria-hidden="true" />
            <span>Approve, adjust, or reject the proposed incident ticket above to continue.</span>
          </div>
        </div>
      </div>
    );
  }

  // Context 3: Terminal error / limit / cancelled
  if (isRetryable) {
    return (
      <div className="composer-dock">
        <div className="composer-inner">
          {error && <div className="inline-alert inline-alert--error composer-error">{error}</div>}
          <div className="composer-status-bar">
            <span className="muted">This run stopped before finishing.</span>
            <div className="composer-status-bar__actions">
              <button type="button" className="btn btn--ghost btn--sm" onClick={onNewChat}>
                New chat
              </button>
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => void handleRetryClick()}
                disabled={isInputDisabled}
              >
                {isInputDisabled ? "Retrying..." : "Retry"}
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Context 4: Interactive text composer (New Chat | WAITING_INPUT | COMPLETED)
  const placeholder = isWaitingInput
    ? "Reply to Ops Assistant..."
    : isCompleted
      ? "Ask a follow-up question..."
      : "Message Ops Assistant...";

  const canSend = !isInputDisabled && Boolean(text.trim());

  return (
    <div className={variant === "hero" ? "composer-hero-wrap" : "composer-dock"}>
      <div className="composer-inner">
        {error && <div className="inline-alert inline-alert--error composer-error">{error}</div>}

        <form
          onSubmit={(e) => void handleSubmit(e)}
          className={`composer-box ${variant === "hero" ? "composer-box--hero" : ""}`}
        >
          <textarea
            ref={textareaRef}
            className="composer-textarea"
            rows={variant === "hero" ? 2 : 1}
            placeholder={placeholder}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isInputDisabled}
            aria-label={placeholder}
          />

          <div className="composer-footer">
            <div className="composer-footer__left">
              {isNewChat && (
                <div ref={settingsWrapRef} className="composer-settings-wrap">
                  <button
                    type="button"
                    className={`composer-gear-btn ${
                      showSettings || hasAdvancedConfig ? "composer-gear-btn--active" : ""
                    }`}
                    onClick={() => setShowSettings((prev) => !prev)}
                    aria-expanded={showSettings}
                    aria-label="Run limits and fault injection settings"
                    title="Run settings (Max Steps & Fault Injection)"
                  >
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <path
                        d="M4 7h16M4 17h16M9 4v6M15 14v6"
                        stroke="currentColor"
                        strokeWidth="1.9"
                        strokeLinecap="round"
                      />
                    </svg>
                    <span>Options</span>
                    {hasAdvancedConfig && <span className="composer-gear-btn__dot" />}
                  </button>

                  {showSettings && (
                    <div
                      className={`composer-popover ${
                        variant === "hero" ? "composer-popover--below" : ""
                      }`}
                      role="dialog"
                      aria-label="Run configuration"
                    >
                      <div className="composer-popover__header">
                        <span className="composer-popover__title">Run Configuration</span>
                        {hasAdvancedConfig && (
                          <button
                            type="button"
                            className="btn btn--ghost btn--xs"
                            onClick={() => {
                              setMaxSteps("");
                              setFaultTool("");
                              setFaultMode("transient_error");
                              setFailTimes("1");
                            }}
                          >
                            Reset
                          </button>
                        )}
                      </div>

                      <div className="stack-sm">
                        <div className="field">
                          <label htmlFor="composer-max-steps" className="field__label">
                            Max Steps <span className="muted">(default 12, max 30)</span>
                          </label>
                          <input
                            id="composer-max-steps"
                            type="number"
                            min={1}
                            max={30}
                            className="input"
                            placeholder="12"
                            value={maxSteps}
                            onChange={(e) => setMaxSteps(e.target.value)}
                            disabled={isInputDisabled}
                          />
                        </div>

                        <div className="field">
                          <label htmlFor="composer-fault-tool" className="field__label">
                            Fault Injection <span className="muted">(debug_faults)</span>
                          </label>
                          <select
                            id="composer-fault-tool"
                            className="select"
                            value={faultTool}
                            onChange={(e) => setFaultTool(e.target.value)}
                            disabled={isInputDisabled}
                          >
                            <option value="">None</option>
                            {FAULT_TOOLS.map((tool) => (
                              <option key={tool} value={tool}>
                                {tool}
                              </option>
                            ))}
                          </select>
                        </div>

                        {faultTool && (
                          <div className="form-row">
                            <div className="field field--grow">
                              <label htmlFor="composer-fault-mode" className="field__label">
                                Mode
                              </label>
                              <select
                                id="composer-fault-mode"
                                className="select"
                                value={faultMode}
                                onChange={(e) => setFaultMode(e.target.value as FaultMode)}
                                disabled={isInputDisabled}
                              >
                                {FAULT_MODES.map((m) => (
                                  <option key={m.value} value={m.value}>
                                    {m.label}
                                  </option>
                                ))}
                              </select>
                            </div>

                            {faultMode === "transient_error" && (
                              <div className="field field--narrow">
                                <label htmlFor="composer-fail-times" className="field__label">
                                  Fail Times
                                </label>
                                <input
                                  id="composer-fail-times"
                                  type="number"
                                  min={1}
                                  max={5}
                                  className="input"
                                  value={failTimes}
                                  onChange={(e) => setFailTimes(e.target.value)}
                                  disabled={isInputDisabled}
                                />
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {isNewChat && maxSteps.trim() && (
                <span className="config-chip">
                  max_steps={maxSteps.trim()}
                  <button
                    type="button"
                    className="config-chip__x"
                    onClick={() => setMaxSteps("")}
                    aria-label="Clear max steps"
                  >
                    ×
                  </button>
                </span>
              )}

              {isNewChat && faultTool && (
                <span className="config-chip config-chip--warn">
                  fault: {faultTool} ({faultMode})
                  <button
                    type="button"
                    className="config-chip__x"
                    onClick={() => setFaultTool("")}
                    aria-label="Clear fault injection"
                  >
                    ×
                  </button>
                </span>
              )}
            </div>

            <button
              type="submit"
              className="composer-send-circle"
              disabled={!canSend}
              aria-label={isWaitingInput ? "Send reply" : "Send message"}
              title={isWaitingInput ? "Send reply (Enter)" : "Send message (Enter)"}
            >
              {busy || submitting ? (
                <span className="spinner spinner--xs spinner--inverse" aria-hidden="true" />
              ) : (
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M12 19V5m0 0-6 6m6-6 6 6"
                    stroke="currentColor"
                    strokeWidth="2.3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
