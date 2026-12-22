import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelRun,
  createRun,
  getHealth,
  getRun,
  getRunTrace,
  listApprovals,
  listRuns,
  streamRun,
  submitApproval,
  submitInput,
  type StreamRunHandle,
} from "./api";
import { AppSidebar, type ActiveView } from "./components/AppSidebar";
import {
  ChatWorkspace,
  type StreamState,
  type TicketSelectionTarget,
} from "./components/ChatWorkspace";
import { TicketsView } from "./components/TicketsView";
import type {
  CreateRunRequest,
  HealthResponse,
  RunResponse,
  SubmitApprovalRequest,
  TraceEventResponse,
} from "./types";
import { isActiveRunStatus, mergeTraceEvents } from "./utils";

interface StreamOptions {
  afterSeq: number;
  resetTrace: boolean;
}

export function App() {
  const [activeView, setActiveView] = useState<ActiveView>("chats");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [composerFocusNonce, setComposerFocusNonce] = useState(0);
  const [ticketDeepLink, setTicketDeepLink] = useState<TicketSelectionTarget | null>(null);

  // Health & approval badge
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [pendingApprovalCount, setPendingApprovalCount] = useState(0);

  // Chats list & active selection
  const [runs, setRuns] = useState<RunResponse[]>([]);
  const [runsLoading, setRunsLoading] = useState(false);
  const [creatingRun, setCreatingRun] = useState(false);

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<RunResponse | null>(null);
  const [traceEvents, setTraceEvents] = useState<TraceEventResponse[]>([]);
  const [traceLoading, setTraceLoading] = useState(false);
  const [streamState, setStreamState] = useState<StreamState>("idle");
  const [streamError, setStreamError] = useState<string | null>(null);
  const [streamNonce, setStreamNonce] = useState(0);

  const lastSeqRef = useRef(0);
  const streamOptionsRef = useRef<StreamOptions>({ afterSeq: 0, resetTrace: true });
  const activeStreamRef = useRef<StreamRunHandle | null>(null);
  const streamStateRef = useRef<StreamState>("idle");
  streamStateRef.current = streamState;
  const selectedRunIdRef = useRef<string | null>(null);
  selectedRunIdRef.current = selectedRunId;
  const runsRef = useRef<RunResponse[]>([]);
  runsRef.current = runs;
  const lastStatusRef = useRef<string | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealthError(true);
    }
  }, []);

  const refreshPendingApprovalsCount = useCallback(async () => {
    try {
      const resp = await listApprovals({ status: "PENDING", limit: 100 });
      setPendingApprovalCount(resp.count);
    } catch {
      // Keep previous count on transient errors
    }
  }, []);

  const refreshRuns = useCallback(async () => {
    setRunsLoading(true);
    try {
      const resp = await listRuns({ limit: 50 });
      setRuns(resp.items);
    } catch {
      // Non-fatal
    } finally {
      setRunsLoading(false);
    }
  }, []);

  const upsertRunInList = useCallback((updated: RunResponse) => {
    setRuns((prev) => {
      const idx = prev.findIndex((r) => r.run_id === updated.run_id);
      if (idx === -1) {
        return [updated, ...prev];
      }
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
  }, []);

  const triggerStreamReconnect = useCallback((afterSeq: number, resetTrace: boolean) => {
    streamOptionsRef.current = { afterSeq, resetTrace };
    setStreamNonce((n) => n + 1);
  }, []);

  const handleNewChat = useCallback(() => {
    activeStreamRef.current?.close();
    activeStreamRef.current = null;
    setSelectedRunId(null);
    setSelectedRun(null);
    setTraceEvents([]);
    lastSeqRef.current = 0;
    lastStatusRef.current = null;
    setStreamError(null);
    setStreamState("idle");
    setActiveView("chats");
    setComposerFocusNonce((n) => n + 1);
  }, []);

  const selectRun = useCallback((runId: string) => {
    setActiveView("chats");
    if (
      selectedRunIdRef.current === runId &&
      (streamStateRef.current === "connecting" || streamStateRef.current === "live")
    ) {
      return;
    }
    const cached = runsRef.current.find((r) => r.run_id === runId) ?? null;
    setSelectedRun(cached);
    setTraceEvents([]);
    lastSeqRef.current = 0;
    lastStatusRef.current = cached?.status ?? null;
    setStreamError(null);
    streamOptionsRef.current = { afterSeq: 0, resetTrace: true };
    if (selectedRunIdRef.current === runId) {
      setStreamNonce((n) => n + 1);
    } else {
      setSelectedRunId(runId);
    }
  }, []);

  // Initial load + periodic health/approvals check
  useEffect(() => {
    void refreshHealth();
    void refreshRuns();
    void refreshPendingApprovalsCount();

    const interval = window.setInterval(() => {
      void refreshHealth();
      void refreshPendingApprovalsCount();
    }, 30000);
    return () => window.clearInterval(interval);
  }, [refreshHealth, refreshRuns, refreshPendingApprovalsCount]);

  // SSE subscription lifecycle: ONLY re-runs when selectedRunId changes or streamNonce increments
  useEffect(() => {
    if (!selectedRunId) {
      activeStreamRef.current?.close();
      activeStreamRef.current = null;
      setStreamState("idle");
      return;
    }

    let cancelled = false;
    let receivedInitialStatus = false;

    const runId = selectedRunId;
    const { afterSeq, resetTrace } = streamOptionsRef.current;
    if (resetTrace) {
      setTraceEvents([]);
      lastSeqRef.current = 0;
      setTraceLoading(true);
    }
    setStreamError(null);
    setStreamState("connecting");

    const handle = streamRun(runId, afterSeq, {
      onOpen: () => {
        if (cancelled) return;
        setStreamState("live");
        setStreamError(null);
      },
      onStatus: (runPayload) => {
        if (cancelled) return;
        receivedInitialStatus = true;
        setTraceLoading(false);
        const prevStatus = lastStatusRef.current;
        lastStatusRef.current = runPayload.status;
        setSelectedRun(runPayload);
        upsertRunInList(runPayload);
        if (
          prevStatus !== runPayload.status &&
          (runPayload.status === "WAITING_APPROVAL" || prevStatus === "WAITING_APPROVAL")
        ) {
          void refreshPendingApprovalsCount();
        }
      },
      onTrace: (ev) => {
        if (cancelled) return;
        setTraceLoading(false);
        if (ev.seq > lastSeqRef.current) {
          lastSeqRef.current = ev.seq;
        }
        setTraceEvents((prev) => mergeTraceEvents(prev, [ev]));
      },
      onEnd: (endPayload) => {
        if (cancelled) return;
        setTraceLoading(false);
        activeStreamRef.current = null;
        if (endPayload.last_seq > lastSeqRef.current) {
          lastSeqRef.current = endPayload.last_seq;
        }
        if (endPayload.reason === "timeout" && isActiveRunStatus(endPayload.status)) {
          streamOptionsRef.current = {
            afterSeq: Math.max(lastSeqRef.current, endPayload.last_seq),
            resetTrace: false,
          };
          setStreamNonce((n) => n + 1);
          return;
        }
        setStreamState("ended");
        void refreshRuns();
        void refreshPendingApprovalsCount();
      },
      onError: (_ev, isClosed) => {
        if (cancelled) return;
        if (isClosed) {
          activeStreamRef.current = null;
          setStreamState("disconnected");
        } else {
          setStreamState("reconnecting");
        }
        if (!receivedInitialStatus) {
          void Promise.all([getRun(runId), getRunTrace(runId)])
            .then(([runData, traceData]) => {
              if (cancelled) return;
              receivedInitialStatus = true;
              setTraceLoading(false);
              lastStatusRef.current = runData.status;
              setSelectedRun(runData);
              upsertRunInList(runData);
              setTraceEvents((prev) => mergeTraceEvents(prev, traceData.events));
              const maxSeq = traceData.events.reduce((max, ev) => Math.max(max, ev.seq), 0);
              if (maxSeq > lastSeqRef.current) {
                lastSeqRef.current = maxSeq;
              }
              if (!isActiveRunStatus(runData.status)) {
                handle.close();
                activeStreamRef.current = null;
                setStreamState("ended");
                setStreamError(null);
              } else if (isClosed) {
                setStreamError("Live stream disconnected. Click Reconnect to resume updates.");
              } else {
                setStreamError("Live stream interrupted — retrying connection...");
              }
            })
            .catch(() => {
              if (cancelled) return;
              setTraceLoading(false);
              setStreamError("Unable to reach run stream. Check backend API connectivity.");
            });
        } else if (isClosed) {
          setStreamError("Live stream disconnected. Click Reconnect to resume updates.");
        } else {
          setStreamError("Live stream connection interrupted — reconnecting...");
        }
      },
    });
    activeStreamRef.current = handle;

    return () => {
      cancelled = true;
      handle.close();
      if (activeStreamRef.current === handle) {
        activeStreamRef.current = null;
      }
    };
  }, [selectedRunId, streamNonce, refreshRuns, refreshPendingApprovalsCount, upsertRunInList]);

  const handleCreateRun = async (payload: CreateRunRequest) => {
    setCreatingRun(true);
    try {
      const created = await createRun(payload);
      setActiveView("chats");
      const placeholder: RunResponse = {
        run_id: created.run_id,
        thread_id: created.thread_id,
        objective: payload.objective,
        status: created.status,
        config: created.config,
        step_count: 0,
        usage: {
          input_tokens: 0,
          output_tokens: 0,
          total_tokens: 0,
          llm_calls: 0,
          tool_calls: 0,
          total_latency_ms: 0,
        },
        created_at: created.created_at,
        updated_at: created.created_at,
      };
      setSelectedRun(placeholder);
      upsertRunInList(placeholder);
      setTraceEvents([]);
      lastSeqRef.current = 0;
      lastStatusRef.current = created.status;
      setStreamError(null);
      streamOptionsRef.current = { afterSeq: 0, resetTrace: true };
      setSelectedRunId(created.run_id);
      void refreshRuns();
    } finally {
      setCreatingRun(false);
    }
  };

  const handleRetryRun = async (run: RunResponse) => {
    await handleCreateRun({
      objective: run.objective,
      config: {
        max_steps: run.config.max_steps,
        max_duration_seconds: run.config.max_duration_seconds,
        tool_timeout_seconds: run.config.tool_timeout_seconds,
      },
    });
  };

  const handleSubmitApproval = async (runId: string, payload: SubmitApprovalRequest) => {
    const resp = await submitApproval(runId, payload);
    if (selectedRunIdRef.current === runId) {
      lastStatusRef.current = resp.status;
      setSelectedRun((prev) =>
        prev
          ? {
              ...prev,
              status: resp.status,
              pending_approval: null,
              pending_approval_id: null,
            }
          : prev,
      );
      triggerStreamReconnect(lastSeqRef.current, false);
    }
    void refreshRuns();
    void refreshPendingApprovalsCount();
  };

  const handleSubmitInput = async (runId: string, message: string) => {
    const resp = await submitInput(runId, message);
    if (selectedRunIdRef.current === runId) {
      lastStatusRef.current = resp.status;
      setSelectedRun((prev) =>
        prev
          ? {
              ...prev,
              status: resp.status,
              pending_question: null,
            }
          : prev,
      );
      triggerStreamReconnect(lastSeqRef.current, false);
    }
    void refreshRuns();
  };

  const handleCancelRun = async (runId: string) => {
    await cancelRun(runId, "Cancelled from Ops Assistant UI");
    const [latestRun, latestTrace] = await Promise.all([getRun(runId), getRunTrace(runId)]);
    if (selectedRunIdRef.current === runId) {
      activeStreamRef.current?.close();
      activeStreamRef.current = null;
      lastStatusRef.current = latestRun.status;
      setSelectedRun(latestRun);
      setTraceEvents((prev) => mergeTraceEvents(prev, latestTrace.events));
      const maxSeq = latestTrace.events.reduce((max, ev) => Math.max(max, ev.seq), 0);
      if (maxSeq > lastSeqRef.current) {
        lastSeqRef.current = maxSeq;
      }
      setStreamState("ended");
      setStreamError(null);
    }
    upsertRunInList(latestRun);
    void refreshPendingApprovalsCount();
  };

  const handleOpenTicket = useCallback((target?: TicketSelectionTarget) => {
    if (target) {
      setTicketDeepLink(target);
    }
    setActiveView("tickets");
  }, []);

  const handleClearTicketDeepLink = useCallback(() => {
    setTicketDeepLink(null);
  }, []);

  const handleReconnect = () => {
    if (!selectedRunIdRef.current) return;
    triggerStreamReconnect(lastSeqRef.current, false);
  };

  return (
    <div className={`workspace-shell ${sidebarCollapsed ? "workspace-shell--collapsed" : ""}`}>
      <AppSidebar
        activeView={activeView}
        runs={runs}
        selectedRunId={selectedRunId}
        pendingApprovalCount={pendingApprovalCount}
        loading={runsLoading}
        collapsed={sidebarCollapsed}
        mobileOpen={mobileSidebarOpen}
        health={health}
        healthError={healthError}
        onSelectView={setActiveView}
        onNewChat={handleNewChat}
        onSelectRun={selectRun}
        onRefreshRuns={() => void refreshRuns()}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <main className="workspace-main">
        {activeView === "chats" ? (
          <ChatWorkspace
            run={selectedRun}
            events={traceEvents}
            streamState={streamState}
            streamError={streamError}
            loading={traceLoading}
            creatingRun={creatingRun}
            composerFocusNonce={composerFocusNonce}
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            onCreateRun={handleCreateRun}
            onNewChat={handleNewChat}
            onReconnectStream={handleReconnect}
            onSubmitApproval={handleSubmitApproval}
            onSubmitInput={handleSubmitInput}
            onCancelRun={handleCancelRun}
            onRetryRun={handleRetryRun}
            onOpenTicket={handleOpenTicket}
          />
        ) : (
          <TicketsView
            initialSelection={ticketDeepLink}
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            onClearInitialSelection={handleClearTicketDeepLink}
            onApprovalDecision={handleSubmitApproval}
            onJumpToRun={selectRun}
            onPendingCountChange={setPendingApprovalCount}
          />
        )}
      </main>
    </div>
  );
}
