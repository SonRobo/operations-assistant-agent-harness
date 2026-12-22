import { useMemo, useState } from "react";
import type { HealthResponse, RunResponse } from "../types";
import {
  formatDateTime,
  isActiveRunStatus,
  isErrorStatus,
  OPIK_UI_URL,
  SEVERITIES,
} from "../utils";

export type ActiveView = "chats" | "tickets";

interface AppSidebarProps {
  activeView: ActiveView;
  runs: RunResponse[];
  selectedRunId: string | null;
  pendingApprovalCount: number;
  loading: boolean;
  collapsed: boolean;
  mobileOpen: boolean;
  health: HealthResponse | null;
  healthError: boolean;
  onSelectView: (view: ActiveView) => void;
  onNewChat: () => void;
  onSelectRun: (runId: string) => void;
  onRefreshRuns: () => void;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
}

interface HistoryGroup {
  label: string;
  items: RunResponse[];
}

function getDateBucket(iso: string): string {
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "Older";

  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfYesterday = startOfToday - 86_400_000;
  const startOfSevenDays = startOfToday - 7 * 86_400_000;

  if (ts >= startOfToday) return "Today";
  if (ts >= startOfYesterday) return "Yesterday";
  if (ts >= startOfSevenDays) return "Previous 7 days";
  return "Older";
}

function groupRunsByDate(runs: RunResponse[]): HistoryGroup[] {
  const order = ["Today", "Yesterday", "Previous 7 days", "Older"];
  const map = new Map<string, RunResponse[]>();

  for (const run of runs) {
    const bucket = getDateBucket(run.updated_at || run.created_at);
    const list = map.get(bucket);
    if (list) {
      list.push(run);
    } else {
      map.set(bucket, [run]);
    }
  }

  return order
    .filter((label) => map.has(label))
    .map((label) => ({ label, items: map.get(label)! }));
}

function getPendingSeverity(run: RunResponse): string | null {
  const raw = run.pending_approval?.proposed_args?.severity;
  if (typeof raw !== "string") return null;
  const upper = raw.toUpperCase();
  return (SEVERITIES as readonly string[]).includes(upper) ? upper : null;
}

export function AppSidebar({
  activeView,
  runs,
  selectedRunId,
  pendingApprovalCount,
  loading,
  collapsed,
  mobileOpen,
  health,
  healthError,
  onSelectView,
  onNewChat,
  onSelectRun,
  onRefreshRuns,
  onToggleCollapse,
  onCloseMobile,
}: AppSidebarProps) {
  const [query, setQuery] = useState("");

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return runs;
    return runs.filter(
      (r) =>
        r.objective.toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q) ||
        r.status.toLowerCase().includes(q),
    );
  }, [runs, query]);

  const groupedRuns = useMemo(() => groupRunsByDate(filteredRuns), [filteredRuns]);

  const isOk = !healthError && health?.status === "ok";
  const isDegraded = !healthError && health?.status === "degraded";
  const isLoadingHealth = !healthError && health === null;

  const healthDotClass = isOk
    ? "status-dot status-dot--ok"
    : isDegraded
      ? "status-dot status-dot--warn"
      : isLoadingHealth
        ? "status-dot status-dot--loading"
        : "status-dot status-dot--error";

  const healthLabel = isOk
    ? health?.llm_provider === "anthropic_vertex"
      ? "Claude Vertex"
      : health?.llm_provider === "openai"
        ? "OpenAI"
        : health?.llm_provider || "API Ready"
    : isDegraded
      ? "API Degraded"
      : isLoadingHealth
        ? "Connecting..."
        : "API Offline";

  const handleSelectRun = (runId: string) => {
    onSelectRun(runId);
    onCloseMobile();
  };

  const handleNewChat = () => {
    onNewChat();
    onCloseMobile();
  };

  const handleNavClick = (view: ActiveView) => {
    onSelectView(view);
    onCloseMobile();
  };

  return (
    <>
      {mobileOpen && (
        <div className="sidebar-backdrop" onClick={onCloseMobile} aria-hidden="true" />
      )}

      <aside
        className={`sidebar ${collapsed ? "sidebar--collapsed" : ""} ${
          mobileOpen ? "sidebar--mobile-open" : ""
        }`}
        aria-label="Workspace navigation and chat history"
      >
        <div className="sidebar__header">
          <button
            type="button"
            className="sidebar__brand"
            onClick={handleNewChat}
            title="Ops Assistant — New Chat"
          >
            <span className="sidebar__brand-mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4 12h3.5l2.2-5 2.6 10 2.2-5H20"
                  stroke="currentColor"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
            <span className="sidebar__brand-name">Ops Assistant</span>
          </button>

          <button
            type="button"
            className="icon-btn sidebar__collapse-btn"
            onClick={onToggleCollapse}
            aria-label="Collapse sidebar"
            title="Collapse sidebar"
          >
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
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

          <button
            type="button"
            className="icon-btn sidebar__close-mobile"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            ×
          </button>
        </div>

        <div className="sidebar__actions">
          <button
            type="button"
            className="sidebar__new-chat-btn"
            onClick={handleNewChat}
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M12 5v14M5 12h14"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
            <span>New chat</span>
          </button>

          <nav className="sidebar__nav" aria-label="Primary workspace views">
            <button
              type="button"
              className={`sidebar__nav-item ${
                activeView === "chats" ? "sidebar__nav-item--active" : ""
              }`}
              onClick={() => handleNavClick("chats")}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M21 12a8.5 8.5 0 0 1-8.5 8.5c-1.5 0-2.9-.38-4.12-1.05L3.5 20.5l1.15-4.35A8.46 8.46 0 0 1 4 12a8.5 8.5 0 1 1 17 0Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Chats</span>
            </button>

            <button
              type="button"
              className={`sidebar__nav-item ${
                activeView === "tickets" ? "sidebar__nav-item--active" : ""
              }`}
              onClick={() => handleNavClick("tickets")}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M9 5a2 2 0 0 0 2 2h2a2 2 0 0 0 2-2M9 5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Tickets</span>
              {pendingApprovalCount > 0 && (
                <span
                  className="sidebar__nav-badge"
                  title={`${pendingApprovalCount} pending approval${pendingApprovalCount === 1 ? "" : "s"}`}
                >
                  {pendingApprovalCount}
                </span>
              )}
            </button>
          </nav>

          {runs.length > 0 && (
            <div className="sidebar-search">
              <svg
                className="sidebar-search__icon"
                width="13.5"
                height="13.5"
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
                className="sidebar-search__input"
                placeholder="Search chats..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Search chats"
              />
              {query && (
                <button
                  type="button"
                  className="sidebar-search__clear"
                  onClick={() => setQuery("")}
                  aria-label="Clear search"
                >
                  ×
                </button>
              )}
            </div>
          )}
        </div>

        <div className="sidebar__history-header">
          <span className="sidebar__section-label">
            Recents{runs.length > 0 ? ` (${filteredRuns.length})` : ""}
          </span>
          <button
            type="button"
            className="icon-btn icon-btn--xs"
            onClick={onRefreshRuns}
            disabled={loading}
            title="Refresh chat history"
            aria-label="Refresh chat history"
          >
            <span className={loading ? "spin-icon" : ""}>↻</span>
          </button>
        </div>

        <div className="sidebar__history-scroll">
          {groupedRuns.length === 0 ? (
            <div className="sidebar-empty">
              <p className="muted">
                {query.trim()
                  ? "No matching chats."
                  : "No chats yet. Start a conversation on the right."}
              </p>
            </div>
          ) : (
            <div className="history-groups">
              {groupedRuns.map((group) => (
                <div key={group.label} className="history-group">
                  <div className="history-group__label">{group.label}</div>
                  <ul className="history-list" role="listbox" aria-label={`${group.label} chats`}>
                    {group.items.map((run) => {
                      const isSelected = activeView === "chats" && run.run_id === selectedRunId;
                      const isLive = isActiveRunStatus(run.status);
                      const isApproval = run.status === "WAITING_APPROVAL";
                      const isInput = run.status === "WAITING_INPUT";
                      const isFailed = isErrorStatus(run.status);
                      const pendingSev = isApproval ? getPendingSeverity(run) : null;

                      return (
                        <li key={run.run_id}>
                          <button
                            type="button"
                            role="option"
                            aria-selected={isSelected}
                            className={`history-item ${isSelected ? "history-item--selected" : ""}`}
                            onClick={() => handleSelectRun(run.run_id)}
                            title={`${run.objective} (${formatDateTime(run.updated_at)})`}
                          >
                            {isLive && <span className="history-dot history-dot--live" />}
                            {isApproval && <span className="history-dot history-dot--amber" />}
                            {isInput && <span className="history-dot history-dot--violet" />}
                            {isFailed && <span className="history-dot history-dot--red" />}

                            <span className="history-item__title">{run.objective}</span>

                            {isApproval && (
                              <span className="history-item__tag history-item__tag--amber">
                                {pendingSev ?? "Review"}
                              </span>
                            )}
                            {isInput && (
                              <span className="history-item__tag history-item__tag--violet">
                                Reply
                              </span>
                            )}
                            {isFailed && (
                              <span className="history-item__tag history-item__tag--red">
                                Err
                              </span>
                            )}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>

        <footer className="sidebar__footer">
          <div
            className="sidebar-health"
            title={
              health
                ? `Backend ${health.status} · Storage: ${health.storage_backend} · LLM: ${health.llm_provider}`
                : "Backend API health status"
            }
          >
            <span className={healthDotClass} />
            <span className="sidebar-health__text">{healthLabel}</span>
          </div>

          <a
            href={OPIK_UI_URL}
            target="_blank"
            rel="noreferrer"
            className="sidebar-opik-link"
            title="Open self-hosted Opik trace dashboard"
          >
            <span>Opik</span>
            <span aria-hidden="true">↗</span>
          </a>
        </footer>
      </aside>
    </>
  );
}
