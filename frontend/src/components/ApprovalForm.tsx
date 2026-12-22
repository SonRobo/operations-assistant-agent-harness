import { useEffect, useMemo, useState } from "react";
import type { ApprovalResponse, Severity, SubmitApprovalRequest } from "../types";
import { parseProposedIncidentArgs, SEVERITIES } from "../utils";

interface ApprovalFormProps {
  approval: ApprovalResponse;
  onSubmit: (payload: SubmitApprovalRequest) => Promise<void>;
}

export function ApprovalForm({ approval, onSubmit }: ApprovalFormProps) {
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
  const [error, setError] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<"approve" | "reject" | null>(null);

  useEffect(() => {
    setTitle(baseline.title);
    setSeverity(baseline.severity);
    setDescription(baseline.description);
    setNote("");
    setError(null);
  }, [approval.approval_id, baseline]);

  const trimmedTitle = title.trim();
  const trimmedDescription = description.trim();

  const titleModified = trimmedTitle !== baseline.title.trim();
  const descriptionModified = trimmedDescription !== baseline.description.trim();
  const severityModified = severity !== baseline.severity;
  const hasEdits = titleModified || descriptionModified || severityModified;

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
      return;
    }
    if (!trimmedDescription) {
      setError("Incident description cannot be empty.");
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

  const idPrefix = `apr-${approval.approval_id}`;

  return (
    <div className="approval-form stack-md">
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
          rows={6}
          maxLength={4000}
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          disabled={isDisabled}
        />
      </div>

      <div className="form-row">
        <div className="field field--half">
          <label htmlFor={`${idPrefix}-reviewer`} className="field__label">
            Reviewer <span className="muted">(optional)</span>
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
            placeholder="Reason or context for this decision..."
            maxLength={2000}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            disabled={isDisabled}
          />
        </div>
      </div>

      {error && <div className="inline-alert inline-alert--error">{error}</div>}

      <div className="approval-actions">
        <div className="approval-actions__left">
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
        <div className="approval-actions__right">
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
      </div>
    </div>
  );
}
