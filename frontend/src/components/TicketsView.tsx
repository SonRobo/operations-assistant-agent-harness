import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { listApprovals, listIncidents, updateIncident } from "../api";
import { useCopyFeedback } from "../hooks/useCopyFeedback";
import type {
  ApprovalResponse,
  IncidentResponse,
  IncidentStatus,
  Severity,
  SubmitApprovalRequest,
  UpdateIncidentRequest,
} from "../types";
import {
  formatDateTime,
  formatRelativeTime,
  INCIDENT_STATUSES,
  parseProposedIncidentArgs,
  SEVERITIES,
} from "../utils";
import { ApprovalForm } from "./ApprovalForm";
import type { TicketSelectionTarget } from "./ChatWorkspace";
import { StructuredDescription } from "./StructuredDescription";

type TicketStatusFilter = "ALL" | "PENDING_APPROVAL" | IncidentStatus;

type TicketListItem =
  | {
      kind: "approval";
      id: string;
      title: string;
      description: string;
      severity: Severity;
      timestamp: string;
      runId: string;
      approval: ApprovalResponse;
    }
  | {
      kind: "incident";
      id: string;
      title: string;
      description: string;
      severity: Severity;
      status: IncidentStatus;
      timestamp: string;
      runId: string;
      incident: IncidentResponse;
    };

const STATUS_FILTER_OPTIONS: { value: TicketStatusFilter; label: string }[] = [
  { value: "ALL", label: "All" },
  { value: "PENDING_APPROVAL", label: "Pending Approval" },
  { value: "OPEN", label: "Open" },
  { value: "ACKNOWLEDGED", label: "Acknowledged" },
  { value: "MITIGATED", label: "Mitigated" },
  { value: "RESOLVED", label: "Resolved" },
];

interface IncidentFullEditorProps {
  incident: IncidentResponse;
  onSaved: (updated: IncidentResponse) => void;
  onCancel: () => void;
}

function IncidentFullEditor({ incident, onSaved, onCancel }: IncidentFullEditorProps) {
  const [title, setTitle] = useState(incident.title);
  const [severity, setSeverity] = useState<Severity>(incident.severity);
  const [status, setStatus] = useState<IncidentStatus>(incident.status);
  const [description, setDescription] = useState(incident.description);
  const [notes, setNotes] = useState(incident.notes ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setTitle(incident.title);
    setSeverity(incident.severity);
    setStatus(incident.status);
    setDescription(incident.description);
    setNotes(incident.notes ?? "");
    setError(null);
  }, [incident]);

  const trimmedTitle = title.trim();
  const trimmedDesc = description.trim();
  const trimmedNotes = notes.trim();
  const originalNotes = (incident.notes ?? "").trim();

  const isDirty =
    trimmedTitle !== incident.title ||
    trimmedDesc !== incident.description ||
    severity !== incident.severity ||
    status !== incident.status ||
    trimmedNotes !== originalNotes;

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!trimmedTitle) {
      setError("Title cannot be empty.");
      return;
    }
    if (!trimmedDesc) {
      setError("Description cannot be empty.");
      return;
    }

    const patch: UpdateIncidentRequest = {};
    if (trimmedTitle !== incident.title) patch.title = trimmedTitle;
    if (trimmedDesc !== incident.description) patch.description = trimmedDesc;
    if (severity !== incident.severity) patch.severity = severity;
    if (status !== incident.status) patch.status = status;
    if (trimmedNotes !== originalNotes) patch.notes = trimmedNotes;

    if (Object.keys(patch).length === 0) return;

    setSaving(true);
    try {
      const updated = await updateIncident(incident.incident_id, patch);
      onSaved(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update ticket.");
    } finally {
      setSaving(false);
    }
  };

  const idPrefix = `edit-inc-${incident.incident_id}`;

  return (
    <form onSubmit={(e) => void handleSave(e)} className="ticket-edit-form stack-md">
      <div className="form-row">
        <div className="field field--grow">
          <label htmlFor={`${idPrefix}-title`} className="field__label">
            Title
          </label>
          <input
            id={`${idPrefix}-title`}
            type="text"
            className="input"
            maxLength={200}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            disabled={saving}
          />
        </div>

        <div className="field field--severity">
          <label htmlFor={`${idPrefix}-severity`} className="field__label">
            Severity
          </label>
          <select
            id={`${idPrefix}-severity`}
            className="select"
            value={severity}
            onChange={(e) => setSeverity(e.target.value as Severity)}
            disabled={saving}
          >
            {SEVERITIES.map((sev) => (
              <option key={sev} value={sev}>
                {sev}
              </option>
            ))}
          </select>
        </div>

        <div className="field field--status">
          <label htmlFor={`${idPrefix}-status`} className="field__label">
            Status
          </label>
          <select
            id={`${idPrefix}-status`}
            className="select"
            value={status}
            onChange={(e) => setStatus(e.target.value as IncidentStatus)}
            disabled={saving}
          >
            {INCIDENT_STATUSES.map((st) => (
              <option key={st} value={st}>
                {st}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="field">
        <label htmlFor={`${idPrefix}-desc`} className="field__label">
          Description
        </label>
        <textarea
          id={`${idPrefix}-desc`}
          className="textarea"
          rows={7}
          maxLength={4000}
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          disabled={saving}
        />
      </div>

      <div className="field">
        <label htmlFor={`${idPrefix}-notes`} className="field__label">
          Operator Notes <span className="muted">(optional — clear to remove)</span>
        </label>
        <textarea
          id={`${idPrefix}-notes`}
          className="textarea"
          rows={3}
          maxLength={4000}
          placeholder="Add triage notes, mitigation progress, or links..."
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          disabled={saving}
        />
      </div>

      {error && <div className="inline-alert inline-alert--error">{error}</div>}

      <div className="incident-editor__actions">
        <button type="button" className="btn btn--ghost" onClick={onCancel} disabled={saving}>
          Cancel
        </button>
        <button
          type="submit"
          className="btn btn--primary"
          disabled={saving || !isDirty || !trimmedTitle || !trimmedDesc}
        >
          {saving ? "Saving..." : "Save Changes"}
        </button>
      </div>
    </form>
  );
}

interface TicketsViewProps {
  initialSelection: TicketSelectionTarget | null;
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  onOpenMobileSidebar: () => void;
  onClearInitialSelection: () => void;
  onApprovalDecision: (runId: string, payload: SubmitApprovalRequest) => Promise<void>;
  onJumpToRun: (runId: string) => void;
  onPendingCountChange: (count: number) => void;
}

export function TicketsView({
  initialSelection,
  sidebarCollapsed,
  onExpandSidebar,
  onOpenMobileSidebar,
  onClearInitialSelection,
  onApprovalDecision,
  onJumpToRun,
  onPendingCountChange,
}: TicketsViewProps) {
  const [pendingApprovals, setPendingApprovals] = useState<ApprovalResponse[]>([]);
  const [incidents, setIncidents] = useState<IncidentResponse[]>([]);
  const [statusFilter, setStatusFilter] = useState<TicketStatusFilter>("ALL");
  const [severityFilter, setSeverityFilter] = useState<Severity | "ALL">("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [selected, setSelected] = useState<TicketSelectionTarget | null>(initialSelection);

  const [editMode, setEditMode] = useState(false);
  const [notesEditOpen, setNotesEditOpen] = useState(false);
  const [notesDraft, setNotesDraft] = useState("");
  const [notesSaving, setNotesSaving] = useState(false);
  const [notesError, setNotesError] = useState<string | null>(null);

  const [statusUpdating, setStatusUpdating] = useState<IncidentStatus | null>(null);
  const [statusSavedHint, setStatusSavedHint] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const { copiedKey, copy, reset: resetCopy } = useCopyFeedback<string>();
  const timersRef = useRef<number[]>([]);
  const savedHintTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      for (const id of timersRef.current) {
        window.clearTimeout(id);
      }
      timersRef.current = [];
      if (savedHintTimerRef.current !== null) {
        window.clearTimeout(savedHintTimerRef.current);
      }
    };
  }, []);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [approvalsResp, incidentsResp] = await Promise.all([
        listApprovals({ status: "PENDING", limit: 100 }),
        listIncidents({ limit: 100 }),
      ]);
      setPendingApprovals(approvalsResp.items);
      onPendingCountChange(approvalsResp.count);
      setIncidents(incidentsResp.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load tickets.");
    } finally {
      setLoading(false);
    }
  }, [onPendingCountChange]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  // Apply deep-link selection when navigating from Chat ("View Ticket →" / "Open in Tickets →")
  useEffect(() => {
    if (!initialSelection) return;
    setSelected(initialSelection);
    setStatusFilter("ALL");
    setSeverityFilter("ALL");
    setSearchQuery("");
    setEditMode(false);
    setNotesEditOpen(false);
    onClearInitialSelection();
  }, [initialSelection, onClearInitialSelection]);

  // Reset inline edit state when selection changes
  useEffect(() => {
    setEditMode(false);
    setNotesEditOpen(false);
    setNotesError(null);
    setStatusError(null);
    setStatusSavedHint(false);
    resetCopy();
  }, [selected?.kind, selected?.id, resetCopy]);

  const allItems = useMemo<TicketListItem[]>(() => {
    const approvalItems: TicketListItem[] = pendingApprovals.map((approval) => {
      const parsed = parseProposedIncidentArgs(approval.proposed_args);
      return {
        kind: "approval",
        id: approval.approval_id,
        title: parsed.title || "Proposed Incident Ticket",
        description: parsed.description,
        severity: parsed.severity,
        timestamp: approval.created_at,
        runId: approval.run_id,
        approval,
      };
    });

    const incidentItems: TicketListItem[] = incidents.map((incident) => ({
      kind: "incident",
      id: incident.incident_id,
      title: incident.title,
      description: incident.description,
      severity: incident.severity,
      status: incident.status,
      timestamp: incident.updated_at || incident.created_at,
      runId: incident.run_id,
      incident,
    }));

    return [...approvalItems, ...incidentItems];
  }, [pendingApprovals, incidents]);

  // Auto-select first available ticket on desktop when nothing is selected
  useEffect(() => {
    if (selected || loading || allItems.length === 0) return;
    if (typeof window !== "undefined" && window.innerWidth <= 960) return;
    const first = allItems[0];
    setSelected({ kind: first.kind, id: first.id });
  }, [allItems, loading, selected]);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allItems.filter((item) => {
      if (statusFilter === "PENDING_APPROVAL" && item.kind !== "approval") return false;
      if (
        statusFilter !== "ALL" &&
        statusFilter !== "PENDING_APPROVAL" &&
        (item.kind !== "incident" || item.status !== statusFilter)
      ) {
        return false;
      }
      if (severityFilter !== "ALL" && item.severity !== severityFilter) return false;
      if (q) {
        const notes = item.kind === "incident" ? (item.incident.notes ?? "") : "";
        const haystack = `${item.title} ${item.description} ${item.id} ${item.runId} ${item.severity} ${notes}`.toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [allItems, statusFilter, severityFilter, searchQuery]);

  const selectedApproval =
    selected?.kind === "approval"
      ? pendingApprovals.find((a) => a.approval_id === selected.id) ?? null
      : null;

  const selectedIncident =
    selected?.kind === "incident"
      ? incidents.find((i) => i.incident_id === selected.id) ?? null
      : null;

  const triggerSavedHint = () => {
    setStatusSavedHint(true);
    if (savedHintTimerRef.current !== null) {
      window.clearTimeout(savedHintTimerRef.current);
    }
    savedHintTimerRef.current = window.setTimeout(() => {
      setStatusSavedHint(false);
      savedHintTimerRef.current = null;
    }, 2200);
  };

  const handleDecision = async (approval: ApprovalResponse, payload: SubmitApprovalRequest) => {
    await onApprovalDecision(approval.run_id, payload);
    setPendingApprovals((prev) => {
      const next = prev.filter((item) => item.approval_id !== approval.approval_id);
      onPendingCountChange(next.length);
      return next;
    });
    setSelected(null);

    if (payload.decision === "reject") {
      setNotice(
        `Rejection queued for ${approval.run_id}. The worker is resuming the run without creating a ticket.`,
      );
    } else {
      const verb = payload.decision === "edit" ? "Adjusted approval" : "Approval";
      setNotice(
        `${verb} queued for ${approval.run_id}. The worker is finalizing the incident ticket.`,
      );
    }

    timersRef.current.push(
      window.setTimeout(() => void loadData(), 1500),
      window.setTimeout(() => void loadData(), 4000),
    );
  };

  const handleQuickStatusChange = async (incident: IncidentResponse, nextStatus: IncidentStatus) => {
    if (incident.status === nextStatus || statusUpdating !== null) return;
    setStatusError(null);
    setStatusUpdating(nextStatus);
    try {
      const updated = await updateIncident(incident.incident_id, { status: nextStatus });
      setIncidents((prev) =>
        prev.map((item) => (item.incident_id === updated.incident_id ? updated : item)),
      );
      triggerSavedHint();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Failed to update status.");
    } finally {
      setStatusUpdating(null);
    }
  };

  const handleStartNotesEdit = (incident: IncidentResponse) => {
    setNotesDraft(incident.notes ?? "");
    setNotesError(null);
    setNotesEditOpen(true);
  };

  const handleSaveNotes = async (incident: IncidentResponse) => {
    setNotesError(null);
    setNotesSaving(true);
    try {
      const updated = await updateIncident(incident.incident_id, {
        notes: notesDraft.trim(),
      });
      setIncidents((prev) =>
        prev.map((item) => (item.incident_id === updated.incident_id ? updated : item)),
      );
      setNotesEditOpen(false);
      setNotice(`Saved operator notes on ${updated.incident_id}.`);
    } catch (err) {
      setNotesError(err instanceof Error ? err.message : "Failed to save operator notes.");
    } finally {
      setNotesSaving(false);
    }
  };

  const handleFullIncidentSaved = (updated: IncidentResponse) => {
    setEditMode(false);
    setIncidents((prev) =>
      prev.map((item) => (item.incident_id === updated.incident_id ? updated : item)),
    );
    setNotice(`Updated ticket ${updated.incident_id}.`);
  };

  const hasDetailSelection = Boolean(selectedApproval || selectedIncident);

  return (
    <div className={`tickets-workspace ${hasDetailSelection ? "tickets-workspace--has-detail" : ""}`}>
      {/* Left Master List */}
      <aside className="tickets-master" aria-label="Tickets list">
        <div className="tickets-master__top">
          <div className="tickets-master__title-row">
            <div className="tickets-master__heading">
              {sidebarCollapsed && (
                <button
                  type="button"
                  className="icon-btn icon-btn--xs"
                  onClick={onExpandSidebar}
                  aria-label="Open sidebar"
                  title="Open sidebar"
                >
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <rect
                      x="3"
                      y="4"
                      width="18"
                      height="16"
                      rx="3"
                      stroke="currentColor"
                      strokeWidth="1.8"
                    />
                    <path d="M9 4v16" stroke="currentColor" strokeWidth="1.8" />
                  </svg>
                </button>
              )}
              <button
                type="button"
                className="icon-btn icon-btn--xs tickets-master__mobile-menu"
                onClick={onOpenMobileSidebar}
                aria-label="Open navigation"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <rect
                    x="3"
                    y="4"
                    width="18"
                    height="16"
                    rx="3"
                    stroke="currentColor"
                    strokeWidth="1.8"
                  />
                  <path d="M9 4v16" stroke="currentColor" strokeWidth="1.8" />
                </svg>
              </button>
              <h1 className="tickets-master__title">Tickets</h1>
              <span className="count-pill">{filteredItems.length}</span>
            </div>
            <button
              type="button"
              className="btn btn--ghost btn--xs"
              onClick={() => void loadData()}
              disabled={loading}
              title="Refresh tickets"
              aria-label="Refresh tickets"
            >
              <span className={loading ? "spin-icon" : ""}>↻</span>
            </button>
          </div>

          <div className="search-input-wrap">
            <svg
              className="search-input-wrap__icon"
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
              <path
                d="M20 20l-3.5-3.5"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
            <input
              type="search"
              className="search-input"
              placeholder="Search tickets..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Search tickets"
            />
            {searchQuery && (
              <button
                type="button"
                className="search-input-wrap__clear"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search"
              >
                ×
              </button>
            )}
          </div>

          {/* Status Filter Pills */}
          <div className="filter-pills" role="group" aria-label="Filter by status">
            {STATUS_FILTER_OPTIONS.map((opt) => {
              const isActive = statusFilter === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  className={`filter-pill ${isActive ? "filter-pill--active" : ""}`}
                  onClick={() => setStatusFilter(opt.value)}
                >
                  <span>{opt.label}</span>
                  {opt.value === "PENDING_APPROVAL" && pendingApprovals.length > 0 && (
                    <span className="filter-pill__amber-count">{pendingApprovals.length}</span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Severity Filter Chips */}
          <div className="sev-filter-row" role="group" aria-label="Filter by severity">
            <button
              type="button"
              className={`sev-chip ${severityFilter === "ALL" ? "sev-chip--active" : ""}`}
              onClick={() => setSeverityFilter("ALL")}
            >
              All
            </button>
            {SEVERITIES.map((sev) => (
              <button
                key={sev}
                type="button"
                className={`sev-chip sev-chip--${sev.toLowerCase()} ${
                  severityFilter === sev ? "sev-chip--active" : ""
                }`}
                onClick={() => setSeverityFilter(sev)}
              >
                {sev}
              </button>
            ))}
          </div>
        </div>

        <div className="tickets-master__scroll">
          {error && (
            <div className="tickets-master__alert">
              <div className="inline-alert inline-alert--error">{error}</div>
            </div>
          )}

          {loading && allItems.length === 0 ? (
            <div className="sidebar-empty">
              <span className="spinner" />
              <p className="muted">Loading tickets...</p>
            </div>
          ) : filteredItems.length === 0 ? (
            <div className="sidebar-empty">
              <p className="muted">
                {allItems.length === 0
                  ? "No pending approvals or incident tickets yet."
                  : "No tickets match the current filters."}
              </p>
              {(statusFilter !== "ALL" || severityFilter !== "ALL" || searchQuery) && (
                <button
                  type="button"
                  className="btn btn--ghost btn--xs"
                  onClick={() => {
                    setStatusFilter("ALL");
                    setSeverityFilter("ALL");
                    setSearchQuery("");
                  }}
                >
                  Clear filters
                </button>
              )}
            </div>
          ) : (
            <ul className="ticket-list" role="listbox" aria-label="Filtered tickets">
              {filteredItems.map((item) => {
                const isSelected =
                  selected?.kind === item.kind && selected?.id === item.id;
                return (
                  <li key={`${item.kind}-${item.id}`}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      className={`ticket-row ${
                        item.kind === "approval" ? "ticket-row--pending" : ""
                      } ${isSelected ? "ticket-row--selected" : ""}`}
                      onClick={() => setSelected({ kind: item.kind, id: item.id })}
                    >
                      <div className="ticket-row__top">
                        <span className={`sev-badge sev-badge--${item.severity.toLowerCase()}`}>
                          {item.severity}
                        </span>
                        {item.kind === "approval" ? (
                          <span className="status-badge status-badge--waiting_approval">
                            Pending Approval
                          </span>
                        ) : (
                          <span
                            className={`inc-status-badge inc-status-badge--${item.status.toLowerCase()}`}
                          >
                            {item.status}
                          </span>
                        )}
                      </div>

                      <p className="ticket-row__title">{item.title}</p>

                      <div className="ticket-row__bottom">
                        <span className="mono muted">{item.id}</span>
                        <span className="muted" title={formatDateTime(item.timestamp)}>
                          {formatRelativeTime(item.timestamp)}
                        </span>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </aside>

      {/* Right Detail & Adjust Panel */}
      <section className="tickets-detail" aria-label="Ticket detail">
        <div className="tickets-detail__scroll">
          <div className="tickets-detail__inner">
            {notice && (
              <div className="inline-alert inline-alert--success tickets-detail__notice">
                <span>{notice}</span>
                <button
                  type="button"
                  className="btn btn--ghost btn--xs"
                  onClick={() => setNotice(null)}
                >
                  Dismiss
                </button>
              </div>
            )}

            {/* Empty / Deep-link Loading State */}
            {!selectedApproval && !selectedIncident && (
              <div className="detail-empty">
                {selected && loading ? (
                  <>
                    <span className="spinner" />
                    <p className="muted detail-empty__meta">Loading ticket details...</p>
                  </>
                ) : (
                  <>
                    <div className="detail-empty__icon" aria-hidden="true">
                      <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                        <path
                          d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M9 5a2 2 0 0 0 2 2h2a2 2 0 0 0 2-2M9 5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2m-6 7h6m-6 4h4"
                          stroke="currentColor"
                          strokeWidth="1.8"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </div>
                    <p className="detail-empty__title">
                      Select a ticket to inspect details or adjust fields.
                    </p>
                    <p className="muted detail-empty__meta">
                      {pendingApprovals.length} pending{" "}
                      {pendingApprovals.length === 1 ? "approval" : "approvals"} · {incidents.length}{" "}
                      incident {incidents.length === 1 ? "ticket" : "tickets"}
                    </p>
                  </>
                )}
              </div>
            )}

            {/* Pending Approval Detail */}
            {selectedApproval && (
              <article className="ticket-detail-view stack-lg">
                <div className="ticket-detail__mobile-back">
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    onClick={() => setSelected(null)}
                  >
                    ← All Tickets
                  </button>
                </div>

                <header className="ticket-detail-header">
                  <div className="ticket-detail-header__meta">
                    <span className="status-badge status-badge--waiting_approval">
                      Pending Approval
                    </span>
                    <span
                      className={`sev-badge sev-badge--${parseProposedIncidentArgs(selectedApproval.proposed_args).severity.toLowerCase()}`}
                    >
                      {parseProposedIncidentArgs(selectedApproval.proposed_args).severity}
                    </span>
                    <button
                      type="button"
                      className={`id-chip mono ${copiedKey === "apr_id" ? "id-chip--copied" : ""}`}
                      onClick={() => void copy("apr_id", selectedApproval.approval_id)}
                      title="Click to copy approval_id"
                    >
                      {copiedKey === "apr_id" ? "Copied!" : selectedApproval.approval_id}
                    </button>
                    <span className="muted ticket-detail-header__time">
                      Proposed {formatDateTime(selectedApproval.created_at)}
                    </span>
                  </div>

                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={() => onJumpToRun(selectedApproval.run_id)}
                  >
                    Open Chat →
                  </button>
                </header>

                {selectedApproval.reasoning && (
                  <div className="rationale-callout rationale-callout--spacious">
                    <span className="rationale-callout__label">Escalation Rationale</span>
                    <p className="rationale-callout__text">{selectedApproval.reasoning}</p>
                  </div>
                )}

                <section className="detail-card stack-md">
                  <div className="detail-card__header">
                    <h2 className="detail-card__title">Adjust &amp; Decide</h2>
                    <span className="muted detail-card__sub">
                      Edit any field before approving, approve as-is, or reject creating the ticket.
                    </span>
                  </div>

                  <ApprovalForm
                    approval={selectedApproval}
                    onSubmit={(payload) => handleDecision(selectedApproval, payload)}
                  />
                </section>
              </article>
            )}

            {/* Created Incident Detail */}
            {selectedIncident && (
              <article className="ticket-detail-view stack-lg">
                <div className="ticket-detail__mobile-back">
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    onClick={() => setSelected(null)}
                  >
                    ← All Tickets
                  </button>
                </div>

                <header className="ticket-detail-header">
                  <div className="ticket-detail-header__meta">
                    <span
                      className={`sev-badge sev-badge--${selectedIncident.severity.toLowerCase()}`}
                    >
                      {selectedIncident.severity}
                    </span>
                    <button
                      type="button"
                      className={`id-chip mono ${copiedKey === "inc_id" ? "id-chip--copied" : ""}`}
                      onClick={() => void copy("inc_id", selectedIncident.incident_id)}
                      title="Click to copy incident_id"
                    >
                      {copiedKey === "inc_id" ? "Copied!" : selectedIncident.incident_id}
                    </button>
                    <span className="muted ticket-detail-header__time">
                      Created {formatDateTime(selectedIncident.created_at)}
                      {selectedIncident.updated_at &&
                        selectedIncident.updated_at !== selectedIncident.created_at &&
                        ` · Updated ${formatDateTime(selectedIncident.updated_at)}`}
                    </span>
                  </div>

                  <div className="ticket-detail-header__actions">
                    <button
                      type="button"
                      className={`btn btn--sm ${editMode ? "btn--secondary" : "btn--primary-outline"}`}
                      onClick={() => setEditMode((prev) => !prev)}
                    >
                      {editMode ? "Close Edit" : "Edit Ticket"}
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      onClick={() => onJumpToRun(selectedIncident.run_id)}
                    >
                      Open Chat →
                    </button>
                  </div>
                </header>

                {!editMode ? (
                  <>
                    <div className="ticket-title-section">
                      <h2 className="ticket-detail-title">{selectedIncident.title}</h2>

                      {/* One-Click Status Bar */}
                      <div className="status-bar-wrap">
                        <span className="status-bar-label">Status</span>
                        <div className="status-segmented" role="group" aria-label="Incident status">
                          {INCIDENT_STATUSES.map((st) => {
                            const isCurrent = selectedIncident.status === st;
                            const isBusy = statusUpdating === st;
                            return (
                              <button
                                key={st}
                                type="button"
                                className={`status-seg-btn status-seg-btn--${st.toLowerCase()} ${
                                  isCurrent ? "status-seg-btn--active" : ""
                                }`}
                                onClick={() => void handleQuickStatusChange(selectedIncident, st)}
                                disabled={statusUpdating !== null}
                                aria-pressed={isCurrent}
                              >
                                {isBusy ? "Saving..." : st}
                              </button>
                            );
                          })}
                        </div>
                        {statusSavedHint && (
                          <span className="saved-pill" role="status">
                            ✓ Saved
                          </span>
                        )}
                      </div>

                      {statusError && (
                        <div className="inline-alert inline-alert--error">{statusError}</div>
                      )}
                    </div>

                    {/* Structured Readable Description */}
                    <section className="detail-card stack-sm">
                      <div className="detail-card__header">
                        <h3 className="detail-card__title">Incident Details</h3>
                      </div>
                      <StructuredDescription text={selectedIncident.description} />
                    </section>

                    {/* Dedicated Operator Notes Card */}
                    <section className="detail-card stack-sm">
                      <div className="detail-card__header">
                        <h3 className="detail-card__title">Operator Notes</h3>
                        {!notesEditOpen && (
                          <button
                            type="button"
                            className="btn btn--ghost btn--xs"
                            onClick={() => handleStartNotesEdit(selectedIncident)}
                          >
                            {selectedIncident.notes ? "Edit Notes" : "+ Add Notes"}
                          </button>
                        )}
                      </div>

                      {!notesEditOpen ? (
                        selectedIncident.notes ? (
                          <p className="operator-notes-text">{selectedIncident.notes}</p>
                        ) : (
                          <p className="muted">
                            No operator notes yet. Add triage progress, mitigation links, or
                            postmortem context.
                          </p>
                        )
                      ) : (
                        <div className="stack-sm">
                          <textarea
                            className="textarea"
                            rows={3}
                            maxLength={4000}
                            placeholder="Add triage notes, mitigation progress, or links..."
                            value={notesDraft}
                            onChange={(e) => setNotesDraft(e.target.value)}
                            disabled={notesSaving}
                          />
                          {notesError && (
                            <div className="inline-alert inline-alert--error">{notesError}</div>
                          )}
                          <div className="incident-editor__actions">
                            <button
                              type="button"
                              className="btn btn--ghost btn--sm"
                              onClick={() => setNotesEditOpen(false)}
                              disabled={notesSaving}
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              className="btn btn--primary btn--sm"
                              onClick={() => void handleSaveNotes(selectedIncident)}
                              disabled={notesSaving}
                            >
                              {notesSaving ? "Saving..." : "Save Notes"}
                            </button>
                          </div>
                        </div>
                      )}
                    </section>

                    {/* Audit Links Footer */}
                    <footer className="ticket-audit-footer">
                      <button
                        type="button"
                        className={`id-chip mono ${copiedKey === "inc_run" ? "id-chip--copied" : ""}`}
                        onClick={() => void copy("inc_run", selectedIncident.run_id)}
                        title="Copy source run_id"
                      >
                        <span className="muted">run:</span>{" "}
                        {copiedKey === "inc_run" ? "Copied!" : selectedIncident.run_id}
                      </button>
                      <button
                        type="button"
                        className={`id-chip mono ${copiedKey === "inc_apr" ? "id-chip--copied" : ""}`}
                        onClick={() => void copy("inc_apr", selectedIncident.approval_id)}
                        title="Copy approval_id"
                      >
                        <span className="muted">approval:</span>{" "}
                        {copiedKey === "inc_apr" ? "Copied!" : selectedIncident.approval_id}
                      </button>
                    </footer>
                  </>
                ) : (
                  <section className="detail-card stack-md">
                    <div className="detail-card__header">
                      <h2 className="detail-card__title">Edit Incident Ticket</h2>
                    </div>
                    <IncidentFullEditor
                      incident={selectedIncident}
                      onSaved={handleFullIncidentSaved}
                      onCancel={() => setEditMode(false)}
                    />
                  </section>
                )}
              </article>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
