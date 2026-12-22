import type {
  IncidentDraftArgs,
  IncidentStatus,
  RunStatus,
  Severity,
  TraceEventResponse,
} from "./types";

export const OPIK_UI_URL = "http://localhost:5173";

export const SEVERITIES: Severity[] = ["SEV1", "SEV2", "SEV3", "SEV4"];

export const INCIDENT_STATUSES: IncidentStatus[] = [
  "OPEN",
  "ACKNOWLEDGED",
  "MITIGATED",
  "RESOLVED",
];

const ACTIVE_STREAM_STATUSES: ReadonlySet<RunStatus> = new Set([
  "QUEUED",
  "RUNNING",
]);

const CANCELLABLE_STATUSES: ReadonlySet<RunStatus> = new Set([
  "QUEUED",
  "RUNNING",
  "WAITING_APPROVAL",
  "WAITING_INPUT",
]);

const ERROR_STATUSES: ReadonlySet<RunStatus> = new Set([
  "FAILED",
  "TIMED_OUT",
  "MAX_STEPS_EXCEEDED",
]);

const RETRYABLE_TERMINAL_STATUSES: ReadonlySet<RunStatus> = new Set([
  "FAILED",
  "TIMED_OUT",
  "MAX_STEPS_EXCEEDED",
  "CANCELLED",
]);

const RUN_STATUS_LABELS: Record<RunStatus, string> = {
  QUEUED: "Queued",
  RUNNING: "Running",
  WAITING_APPROVAL: "Pending Approval",
  WAITING_INPUT: "Needs Input",
  COMPLETED: "Completed",
  FAILED: "Failed",
  TIMED_OUT: "Timed Out",
  MAX_STEPS_EXCEEDED: "Max Steps",
  CANCELLED: "Cancelled",
};

export function isActiveRunStatus(status: RunStatus): boolean {
  return ACTIVE_STREAM_STATUSES.has(status);
}

export function isCancellableStatus(status: RunStatus): boolean {
  return CANCELLABLE_STATUSES.has(status);
}

export function isErrorStatus(status: RunStatus): boolean {
  return ERROR_STATUSES.has(status);
}

export function isRetryableStatus(status: RunStatus): boolean {
  return RETRYABLE_TERMINAL_STATUSES.has(status);
}

export function formatRunStatus(status: RunStatus): string {
  return RUN_STATUS_LABELS[status] ?? status.replace(/_/g, " ");
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleTimeString("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  const ts = date.getTime();
  if (Number.isNaN(ts)) return iso;

  const diffSec = Math.floor((Date.now() - ts) / 1000);
  if (diffSec < 45) return "Just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay === 1) return "Yesterday";
  if (diffDay < 7) return `${diffDay}d ago`;
  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
  });
}

export function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

export function formatCompactDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || ms <= 0) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const remSec = Math.round(seconds % 60);
  return remSec > 0 ? `${mins}m ${remSec}s` : `${mins}m`;
}

export function formatCompactTokens(n: number | null | undefined): string {
  if (n === null || n === undefined || n <= 0) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

export function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined) return "0";
  return n.toLocaleString("en-US");
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall back to execCommand below for non-secure contexts
  }
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

export function prettyJson(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export function parseProposedIncidentArgs(args: Record<string, unknown>): IncidentDraftArgs {
  const rawSeverity = typeof args.severity === "string" ? args.severity.toUpperCase() : "SEV3";
  const severity: Severity = SEVERITIES.includes(rawSeverity as Severity)
    ? (rawSeverity as Severity)
    : "SEV3";

  return {
    title: typeof args.title === "string" ? args.title : "",
    description: typeof args.description === "string" ? args.description : "",
    severity,
  };
}

export function mergeTraceEvents(
  existing: TraceEventResponse[],
  incoming: TraceEventResponse[],
): TraceEventResponse[] {
  if (incoming.length === 0) return existing;
  const map = new Map<number, TraceEventResponse>();
  for (const ev of existing) {
    map.set(ev.seq, ev);
  }
  for (const ev of incoming) {
    map.set(ev.seq, ev);
  }
  return Array.from(map.values()).sort((a, b) => a.seq - b.seq);
}
