import { useEffect, useMemo, useState } from "react";
import type { ApprovalResponse, Severity, SubmitApprovalRequest } from "../types";
import { parseProposedIncidentArgs, SEVERITIES } from "../utils";
import { StructuredDescription } from "./StructuredDescription";

interface InlineApprovalCardProps {
  approval: ApprovalResponse;
  onSubmit: (payload: SubmitApprovalRequest) => Promise<void>;
  onOpenInTickets?: () => void;
}

export function InlineApprovalCard({
  approval,
  onSubmit,
  onOpenInTickets,
}: InlineApprovalCardProps) {
  const rawTitle =
    typeof approval.proposed_args.title === "string" ? approval.proposed_args.title : "";
  const rawDescription =
    typeof approval.proposed_args.description === "string"
      ? approval.proposed_args.description
      : "";
  const rawSeverity =
    typeof approval.proposed_args.severity === "string" ? approval.proposed_args.severity : "";

  const baseline = useMemo(
    () =>
      parseProposedIncidentArgs({
        title: rawTitle,
        description: rawDescription,
        severity: rawSeverity,
      }),
    [rawTitle, rawDescription, rawSeverity],
  );

  const [title, setTitle] = useState(baseline.title);
  const [severity, setSeverity] = useState<Severity>(baseline.severity);
  const [description, setDescription] = useState(baseline.description);
  const [reviewer, setReviewer] = useState("oncall-operator");
  const [note, setNote] = useState("");
  const [showAdjust, setShowAdjust] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<"approve" | "reject" | null>(null);

  useEffect(() => {
    setTitle(baseline.title);
    setSeverity(baseline.severity);
    setDescription(baseline.description);
    setNote("");
    setShowAdjust(false);
    setError(null);
  }, [approval.approval_id, baseline]);

  const trimmedTitle = title.trim();
  const trimmedDescription = description.trim();

  const titleModified = trimmedTitle !== baseline.title.trim();
  const descriptionModified = trimmedDescription !== baseline.description.trim();
  const severityModified = severity !== baseline.severity;
  const modifiedCount = [titleModified, descriptionModified, severityModified].filter(Boolean).length;
  const hasEdits = modifiedCount > 0;
  const isDisabled = busyAction !== null;

  const handleReset = () => {
    setTitle(baseline.title);
    setSeverity(baseline.severity);
    setDescription(baseline.description);
    setError(null);
  };

  const handleApproveOrEdit = async () => {
    setError(null);
    if (!trimmedTitle) {
      setError("Incident title cannot be empty.");
      setShowAdjust(true);
      return;
    }
    if (!trimmedDescription) {
      setError("Incident description cannot be empty.");
      setShowAdjust(true);
      return;
    }

    const payload: SubmitApprovalRequest = hasEdits
      ? {
          decision: "edit",
          edited_args: {
            ...(titleModified ? { title: trimmedTitle } : {}),
            ...(descriptionModified ? { description: trimmedDescription } : {}),
            ...(severityModified ? { severity } : {}),
          },
        }
      : { decision: "approve" };

    if (reviewer.trim()) payload.reviewer = reviewer.trim();
    if (note.trim()) payload.note = note.trim();

    setBusyAction("approve");
    try {
      await onSubmit(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit approval decision.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleReject = async () => {
    setError(null);
    const payload: SubmitApprovalRequest = { decision: "reject" };
    if (reviewer.trim()) payload.reviewer = reviewer.trim();
    if (note.trim()) payload.note = note.trim();

    setBusyAction("reject");
    try {
      await onSubmit(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit rejection.");
    } finally {
      setBusyAction(null);
    }
  };

  const idPrefix = `chat-apr-${approval.approval_id}`;

  return (
    <section className="inline-approval-card" aria-label="Proposed incident ticket approval">
      <div className="inline-approval-card__header">
        <div className="inline-approval-card__badges">
          <span className="status-badge status-badge--waiting_approval">Approval Required</span>
          <span className={`sev-badge sev-badge--${severity.toLowerCase()}`}>{severity}</span>
          <span className="mono muted inline-approval-card__id">{approval.approval_id}</span>
        </div>

        {onOpenInTickets && (
          <button
            type="button"
            className="btn btn--ghost btn--xs"
            onClick={onOpenInTickets}
          >
            Open in Tickets →
          </button>
        )}
      </div>

      <div className="inline-approval-card__title-block">
        <h4 className="inline-approval-card__title">{trimmedTitle || "Untitled Incident"}</h4>
        {hasEdits && !showAdjust && (
          <span className="modified-tag">
            {modifiedCount} {modifiedCount === 1 ? "field" : "fields"} adjusted
          </span>
        )}
      </div>

      {approval.reasoning && (
        <div className="rationale-callout">
          <span className="rationale-callout__label">Escalation Rationale</span>
          <p className="rationale-callout__text">{approval.reasoning}</p>
        </div>
      )}

      {!showAdjust && (
        <div className="inline-approval-card__summary">
          <StructuredDescription text={description} compact />
        </div>
      )}

      <div className="inline-approval-card__adjust-bar">
        <button
          type="button"
          className="btn btn--secondary btn--sm"
          onClick={() => setShowAdjust((prev) => !prev)}
          aria-expanded={showAdjust}
          disabled={isDisabled}
        >
          {showAdjust ? "Hide Field Adjustments" : "Adjust Fields"}
          {hasEdits && <span className="modified-tag">{modifiedCount}</span>}
        </button>

        {hasEdits && (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={handleReset}
            disabled={isDisabled}
          >
            Reset edits
          </button>
        )}
      </div>

      {showAdjust && (
        <div className="inline-approval-card__editor stack-sm">
          <div className="form-row">
            <div className="field field--grow">
              <label htmlFor={`${idPrefix}-title`} className="field__label">
                Title {titleModified && <span className="modified-tag">Modified</span>}
              </label>
              <input
                id={`${idPrefix}-title`}
                type="text"
                className="input"
                maxLength={200}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                disabled={isDisabled}
              />
            </div>

            <div className="field field--severity">
              <label htmlFor={`${idPrefix}-severity`} className="field__label">
                Severity {severityModified && <span className="modified-tag">Modified</span>}
              </label>
              <select
                id={`${idPrefix}-severity`}
                className="select"
                value={severity}
                onChange={(e) => setSeverity(e.target.value as Severity)}
                disabled={isDisabled}
              >
                {SEVERITIES.map((sev) => (
                  <option key={sev} value={sev}>
                    {sev}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="field">
            <label htmlFor={`${idPrefix}-desc`} className="field__label">
              Description {descriptionModified && <span className="modified-tag">Modified</span>}
            </label>
            <textarea
              id={`${idPrefix}-desc`}
              className="textarea"
              rows={5}
              maxLength={4000}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              disabled={isDisabled}
            />
          </div>
        </div>
      )}

      <div className="form-row inline-approval-card__reviewer-row">
        <div className="field field--half">
          <label htmlFor={`${idPrefix}-reviewer`} className="field__label">
            Reviewer
          </label>
          <input
            id={`${idPrefix}-reviewer`}
            type="text"
            className="input"
            placeholder="oncall-operator"
            maxLength={120}
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            disabled={isDisabled}
          />
        </div>

        <div className="field field--half">
          <label htmlFor={`${idPrefix}-note`} className="field__label">
            Decision Note <span className="muted">(optional)</span>
          </label>
          <input
            id={`${idPrefix}-note`}
            type="text"
            className="input"
            placeholder="Optional context for audit log..."
            maxLength={2000}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            disabled={isDisabled}
          />
        </div>
      </div>

      {error && <div className="inline-alert inline-alert--error">{error}</div>}

      <div className="inline-approval-card__actions">
        <button
          type="button"
          className="btn btn--danger-outline"
          onClick={() => void handleReject()}
          disabled={isDisabled}
        >
          {busyAction === "reject" ? "Rejecting..." : "Reject"}
        </button>

        <button
          type="button"
          className="btn btn--success"
          onClick={() => void handleApproveOrEdit()}
          disabled={isDisabled}
        >
          {busyAction === "approve"
            ? "Submitting..."
            : hasEdits
              ? "Save Adjustments & Approve"
              : "Approve"}
        </button>
      </div>
    </section>
  );
}
