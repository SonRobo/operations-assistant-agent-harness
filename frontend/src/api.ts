import type {
  ApprovalDecisionResponse,
  ApprovalListResponse,
  ApprovalStatus,
  CancelRunResponse,
  CreateRunRequest,
  CreateRunResponse,
  HealthResponse,
  IncidentFilters,
  IncidentListResponse,
  IncidentResponse,
  RunListResponse,
  RunResponse,
  RunStatus,
  StreamEndPayload,
  SubmitApprovalRequest,
  SubmitInputResponse,
  TraceEventResponse,
  TraceListResponse,
  UpdateIncidentRequest,
} from "./types";

const API_BASE = "/api/v1";

class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

function extractErrorMessage(payload: unknown, fallback: string): { message: string; code?: string } {
  if (!payload || typeof payload !== "object") {
    return { message: fallback };
  }
  const obj = payload as Record<string, unknown>;
  const errorObj = obj.error as Record<string, unknown> | undefined;
  const code = typeof errorObj?.code === "string" ? errorObj.code : undefined;

  if (typeof obj.detail === "string" && obj.detail.trim()) {
    return { message: obj.detail, code };
  }
  if (Array.isArray(obj.detail) && obj.detail.length > 0) {
    const messages = obj.detail
      .map((item) => {
        if (!item || typeof item !== "object") return String(item);
        const rec = item as Record<string, unknown>;
        const loc = Array.isArray(rec.loc)
          ? rec.loc.filter((part) => part !== "body").join(".")
          : "";
        const msg = typeof rec.msg === "string" ? rec.msg : JSON.stringify(rec);
        return loc ? `${loc}: ${msg}` : msg;
      })
      .join("; ");
    return { message: messages || fallback, code };
  }
  if (typeof errorObj?.message === "string" && errorObj.message.trim()) {
    return { message: errorObj.message, code };
  }
  return { message: fallback, code };
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!response.ok) {
    const fallback = `Request failed (${response.status} ${response.statusText})`;
    const { message, code } = extractErrorMessage(parsed, fallback);
    throw new ApiError(message, response.status, code);
  }

  return parsed as T;
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/health`);
  const text = await response.text();
  if (text) {
    try {
      const parsed = JSON.parse(text) as HealthResponse;
      if (parsed && typeof parsed.status === "string") {
        return parsed;
      }
    } catch {
      // Fall through to error
    }
  }
  throw new ApiError(`Health check failed (${response.status})`, response.status);
}

export async function listRuns(params?: {
  status?: RunStatus;
  limit?: number;
}): Promise<RunListResponse> {
  const search = new URLSearchParams();
  if (params?.status) search.set("status", params.status);
  if (params?.limit) search.set("limit", String(params.limit));
  const qs = search.toString();
  return requestJson<RunListResponse>(`/runs${qs ? `?${qs}` : ""}`);
}

export async function createRun(payload: CreateRunRequest): Promise<CreateRunResponse> {
  return requestJson<CreateRunResponse>("/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function getRun(runId: string): Promise<RunResponse> {
  return requestJson<RunResponse>(`/runs/${encodeURIComponent(runId)}`);
}

export async function getRunTrace(runId: string): Promise<TraceListResponse> {
  return requestJson<TraceListResponse>(`/runs/${encodeURIComponent(runId)}/trace`);
}

interface StreamRunHandlers {
  onOpen?: () => void;
  onStatus: (run: RunResponse) => void;
  onTrace: (event: TraceEventResponse) => void;
  onEnd: (end: StreamEndPayload) => void;
  onError?: (err: Event, isClosed: boolean) => void;
}

export interface StreamRunHandle {
  close: () => void;
}

export function streamRun(
  runId: string,
  afterSeq: number,
  handlers: StreamRunHandlers,
): StreamRunHandle {
  const search = new URLSearchParams();
  if (afterSeq > 0) {
    search.set("after_seq", String(afterSeq));
  }
  search.set("poll_interval_ms", "200");

  const url = `${API_BASE}/runs/${encodeURIComponent(runId)}/stream?${search.toString()}`;
  const source = new EventSource(url);
  let closed = false;

  const safeClose = () => {
    if (!closed) {
      closed = true;
      source.close();
    }
  };

  source.onopen = () => {
    if (!closed) {
      handlers.onOpen?.();
    }
  };

  source.addEventListener("run_status", (ev) => {
    if (closed) return;
    try {
      const data = JSON.parse((ev as MessageEvent<string>).data) as RunResponse;
      handlers.onStatus(data);
    } catch {
      // Ignore malformed chunk
    }
  });

  source.addEventListener("trace_event", (ev) => {
    if (closed) return;
    try {
      const data = JSON.parse((ev as MessageEvent<string>).data) as TraceEventResponse;
      handlers.onTrace(data);
    } catch {
      // Ignore malformed chunk
    }
  });

  source.addEventListener("stream_end", (ev) => {
    if (closed) return;
    let payload: StreamEndPayload | null = null;
    try {
      payload = JSON.parse((ev as MessageEvent<string>).data) as StreamEndPayload;
    } catch {
      payload = null;
    }
    safeClose();
    if (payload) {
      handlers.onEnd(payload);
    }
  });

  source.onerror = (ev) => {
    if (closed) return;
    const isPermanentlyClosed = source.readyState === EventSource.CLOSED;
    if (isPermanentlyClosed) {
      closed = true;
    }
    handlers.onError?.(ev, isPermanentlyClosed);
  };

  return {
    close: safeClose,
  };
}

export async function submitApproval(
  runId: string,
  payload: SubmitApprovalRequest,
): Promise<ApprovalDecisionResponse> {
  return requestJson<ApprovalDecisionResponse>(`/runs/${encodeURIComponent(runId)}/approval`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function submitInput(
  runId: string,
  message: string,
): Promise<SubmitInputResponse> {
  return requestJson<SubmitInputResponse>(`/runs/${encodeURIComponent(runId)}/input`, {
    method: "POST",
    body: JSON.stringify({ message }),
  });
}

export async function cancelRun(
  runId: string,
  reason?: string,
): Promise<CancelRunResponse> {
  return requestJson<CancelRunResponse>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    body: JSON.stringify(reason ? { reason } : {}),
  });
}

export async function listApprovals(params?: {
  status?: ApprovalStatus;
  run_id?: string;
  limit?: number;
}): Promise<ApprovalListResponse> {
  const search = new URLSearchParams();
  if (params?.status) search.set("status", params.status);
  if (params?.run_id) search.set("run_id", params.run_id);
  if (params?.limit) search.set("limit", String(params.limit));
  const qs = search.toString();
  return requestJson<ApprovalListResponse>(`/approvals${qs ? `?${qs}` : ""}`);
}

export async function listIncidents(filters?: IncidentFilters): Promise<IncidentListResponse> {
  const search = new URLSearchParams();
  if (filters?.status) search.set("status", filters.status);
  if (filters?.severity) search.set("severity", filters.severity);
  if (filters?.run_id) search.set("run_id", filters.run_id);
  if (filters?.limit) search.set("limit", String(filters.limit));
  const qs = search.toString();
  return requestJson<IncidentListResponse>(`/incidents${qs ? `?${qs}` : ""}`);
}

export async function updateIncident(
  incidentId: string,
  payload: UpdateIncidentRequest,
): Promise<IncidentResponse> {
  return requestJson<IncidentResponse>(`/incidents/${encodeURIComponent(incidentId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}
