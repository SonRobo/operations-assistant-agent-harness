"""HarnessOrchestrator compiling and driving the explicit LangGraph StateGraph."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from ops_harness.config import Settings
from ops_harness.domain.enums import (
    ACTIVE_RUN_STATUSES,
    TERMINAL_RUN_STATUSES,
    JobType,
    RunStatus,
    TraceEventType,
)
from ops_harness.domain.errors import ErrorCode, ErrorDetail, NotFoundError
from ops_harness.domain.models import JobRecord, RunRecord, RunUsage, utc_now
from ops_harness.graph.node_approval import ApprovalGateNode
from ops_harness.graph.node_ask_user import AskUserGateNode
from ops_harness.graph.nodes_core import SYSTEM_PROMPT, CoreGraphNodes
from ops_harness.graph.state import AgentGraphState
from ops_harness.llm.base import ModelAdapter
from ops_harness.observability.logging import bind_log_context
from ops_harness.observability.opik_adapter import OpikCallbackFactory
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.registry import ToolExecutor, ToolRegistry

logger = logging.getLogger(__name__)


class HarnessOrchestrator:
    """Compiles the LangGraph StateGraph and executes claimed jobs over persisted threads."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBundle,
        checkpointer: BaseCheckpointSaver[Any],
        model_adapter: ModelAdapter,
        trace_recorder: ExecutionTraceRecorder,
        opik_factory: OpikCallbackFactory,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.checkpointer = checkpointer
        self.model_adapter = model_adapter
        self.trace_recorder = trace_recorder
        self.opik_factory = opik_factory
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor

        self.nodes = CoreGraphNodes(
            settings=settings,
            model_adapter=model_adapter,
            trace_recorder=trace_recorder,
            tool_executor=self.tool_executor,
            tools=self.tool_registry.langchain_tools(),
            storage=storage,
        )
        self.ask_user_node = AskUserGateNode(
            storage=storage,
            trace_recorder=trace_recorder,
        )
        self.approval_node = ApprovalGateNode(
            settings=settings,
            storage=storage,
            trace_recorder=trace_recorder,
            tool_executor=self.tool_executor,
        )
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph[AgentGraphState] = StateGraph(AgentGraphState)
        builder.add_node("check_limits", self.nodes.check_limits)
        builder.add_node("call_llm", self.nodes.call_llm)
        builder.add_node("recover_malformed", self.nodes.recover_malformed)
        builder.add_node("execute_read_tools", self.nodes.execute_read_tools)
        builder.add_node("ask_user_gate", self.ask_user_node.ask_user_gate)
        builder.add_node(
            "approval_and_incident_gate",
            self.approval_node.approval_and_incident_gate,
        )
        builder.add_edge(START, "check_limits")
        builder.add_conditional_edges(
            "check_limits",
            self.nodes.route_after_limits,
            {
                "call_llm": "call_llm",
                "end": END,
            },
        )
        builder.add_conditional_edges(
            "call_llm",
            self.nodes.route_after_llm,
            {
                "recover_malformed": "recover_malformed",
                "execute_read_tools": "execute_read_tools",
                "ask_user_gate": "ask_user_gate",
                "approval_and_incident_gate": "approval_and_incident_gate",
                "end": END,
            },
        )
        builder.add_conditional_edges(
            "recover_malformed",
            self.nodes.route_after_malformed,
            {
                "check_limits": "check_limits",
                "end": END,
            },
        )
        builder.add_conditional_edges(
            "execute_read_tools",
            self.nodes.route_after_read_tools,
            {
                "ask_user_gate": "ask_user_gate",
                "approval_and_incident_gate": "approval_and_incident_gate",
                "check_limits": "check_limits",
                "end": END,
            },
        )
        builder.add_conditional_edges(
            "ask_user_gate",
            self.nodes.route_after_read_tools,
            {
                "ask_user_gate": "ask_user_gate",
                "approval_and_incident_gate": "approval_and_incident_gate",
                "check_limits": "check_limits",
                "end": END,
            },
        )
        builder.add_conditional_edges(
            "approval_and_incident_gate",
            self.approval_node.route_after_approval,
            {
                "approval_and_incident_gate": "approval_and_incident_gate",
                "check_limits": "check_limits",
                "end": END,
            },
        )
        return builder.compile(checkpointer=self.checkpointer)

    async def _has_trace_event(
        self,
        run_id: str,
        *,
        event_type: TraceEventType,
        job_id: str,
    ) -> bool:
        events = await self.storage.list_traces(run_id)
        return any(ev.event_type == event_type and ev.job_id == job_id for ev in events)

    @staticmethod
    def _has_matching_interrupt(
        interrupts: Sequence[Any],
        *,
        interrupt_type: str,
        match_key: str | None = None,
        match_value: Any = None,
    ) -> bool:
        for item in interrupts:
            payload = getattr(item, "value", item)
            if not isinstance(payload, Mapping):
                continue
            if payload.get("type") != interrupt_type:
                continue
            if (
                match_key is not None
                and match_value is not None
                and payload.get(match_key) != match_value
            ):
                continue
            return True
        return False

    @staticmethod
    def _checkpoint_has_message_id(
        checkpoint_values: Mapping[str, Any],
        message_id: str,
    ) -> bool:
        messages = checkpoint_values.get("messages") or ()
        return any(getattr(msg, "id", None) == message_id for msg in messages)

    async def _recover_from_checkpoint(
        self,
        *,
        run: RunRecord,
        cp_values: dict[str, Any],
        cp_next: tuple[str, ...],
        cp_interrupts: tuple[Any, ...],
        base_config: RunnableConfig,
        started_at: datetime,
        deadline_at: datetime,
        log_message: str | None = None,
    ) -> tuple[str, Any]:
        """Finalize or resume a reclaimed job from its persisted LangGraph checkpoint."""
        if cp_interrupts:
            return ("finalize", {**cp_values, "__interrupt__": list(cp_interrupts)})
        if not cp_next:
            return ("finalize", cp_values)
        updated = await self.storage.update_run_if_status(
            run.run_id,
            expected_statuses=(RunStatus.QUEUED, RunStatus.RUNNING),
            status=RunStatus.RUNNING,
        )
        if updated is None:
            return ("skip", await self.storage.get_run(run.run_id) or run)
        await self.graph.aupdate_state(
            base_config,
            {
                "started_at": started_at.isoformat(),
                "deadline_at": deadline_at.isoformat(),
            },
        )
        if log_message is not None:
            logger.info(
                log_message,
                extra={"event": "run_recovered", "next_nodes": list(cp_next)},
            )
        return ("invoke", None)

    def _build_graph_input(
        self,
        *,
        run: RunRecord,
        job: JobRecord,
        messages: list[BaseMessage],
        step_count: int,
        final_response: str | None,
        started_at: datetime,
        deadline_at: datetime,
    ) -> AgentGraphState:
        """Construct the initial LangGraph state payload for START_RUN or CONTINUE_RUN."""
        return {
            "messages": messages,
            "run_id": run.run_id,
            "job_id": job.job_id,
            "thread_id": run.thread_id,
            "step_count": step_count,
            "max_steps": run.config.max_steps,
            "tool_timeout_seconds": run.config.tool_timeout_seconds,
            "started_at": started_at.isoformat(),
            "deadline_at": deadline_at.isoformat(),
            "malformed_retry_count": 0,
            "max_malformed_retries": self.settings.max_malformed_retries,
            "malformed_feedback": None,
            "tool_call_history": [],
            "pending_tool_calls": [],
            "turn_reasoning": None,
            "latest_reasoning": run.latest_reasoning,
            "final_response": final_response,
            "status": RunStatus.RUNNING.value,
            "error": None,
            "usage": run.usage.model_dump(mode="json"),
            "debug_faults": {
                tool_name: rule.model_dump(mode="json")
                for tool_name, rule in run.debug_faults.items()
            },
        }

    async def _prepare_job_action(
        self,
        *,
        run: RunRecord,
        job: JobRecord,
        checkpoint_state: Any,
        base_config: RunnableConfig,
        started_at: datetime,
        deadline_at: datetime,
    ) -> tuple[str, Any]:
        """Determine whether to skip, finalize from checkpoint, resume, or start graph execution."""
        cp_values: dict[str, Any] = dict(getattr(checkpoint_state, "values", None) or {})
        cp_next: tuple[str, ...] = tuple(getattr(checkpoint_state, "next", None) or ())
        cp_interrupts: tuple[Any, ...] = tuple(getattr(checkpoint_state, "interrupts", None) or ())

        if job.job_type == JobType.START_RUN:
            if run.status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
                logger.info(
                    "Skipping replayed START_RUN for already paused or terminal run",
                    extra={"event": "job_replay_skip", "status": run.status.value},
                )
                return ("skip", run)

            if cp_values.get("messages"):
                return await self._recover_from_checkpoint(
                    run=run,
                    cp_values=cp_values,
                    cp_next=cp_next,
                    cp_interrupts=cp_interrupts,
                    base_config=base_config,
                    started_at=started_at,
                    deadline_at=deadline_at,
                    log_message="Resuming reclaimed START_RUN from persisted checkpoint",
                )

            updated = await self.storage.update_run_if_status(
                run.run_id,
                expected_statuses=(RunStatus.QUEUED, RunStatus.RUNNING),
                status=RunStatus.RUNNING,
            )
            if updated is None:
                return ("skip", await self.storage.get_run(run.run_id) or run)
            if not await self._has_trace_event(
                run.run_id,
                event_type=TraceEventType.RUN_STARTED,
                job_id=job.job_id,
            ):
                await self.trace_recorder.record(
                    run_id=run.run_id,
                    job_id=job.job_id,
                    step=run.step_count,
                    event_type=TraceEventType.RUN_STARTED,
                    input_payload={"objective": run.objective, "job_type": job.job_type.value},
                )
            logger.info("Starting run execution", extra={"event": "run_started"})
            return (
                "invoke",
                self._build_graph_input(
                    run=run,
                    job=job,
                    messages=[
                        SystemMessage(content=SYSTEM_PROMPT, id=f"system:{run.run_id}"),
                        HumanMessage(content=run.objective, id=f"start:{job.job_id}"),
                    ],
                    step_count=run.step_count,
                    final_response=run.final_response,
                    started_at=started_at,
                    deadline_at=deadline_at,
                ),
            )

        if job.job_type == JobType.RESUME_APPROVAL:
            if run.status in TERMINAL_RUN_STATUSES or run.status == RunStatus.WAITING_INPUT:
                logger.info(
                    "Skipping replayed RESUME_APPROVAL for run past interrupt",
                    extra={"event": "job_replay_skip", "status": run.status.value},
                )
                return ("skip", run)

            target_approval_id = job.payload.get("approval_id")
            if self._has_matching_interrupt(
                cp_interrupts,
                interrupt_type="approval_required",
                match_key="approval_id",
                match_value=target_approval_id,
            ):
                updated = await self.storage.update_run_if_status(
                    run.run_id,
                    expected_statuses=(
                        RunStatus.QUEUED,
                        RunStatus.RUNNING,
                        RunStatus.WAITING_APPROVAL,
                    ),
                    status=RunStatus.RUNNING,
                )
                if updated is None:
                    return ("skip", await self.storage.get_run(run.run_id) or run)
                logger.info(
                    "Resuming run from approval decision",
                    extra={"event": "run_resumed", "job_type": job.job_type.value},
                )
                return (
                    "invoke",
                    Command(
                        resume={
                            "approval_id": target_approval_id,
                            "decision": job.payload.get("decision"),
                            "reviewer": job.payload.get("reviewer"),
                            "note": job.payload.get("note"),
                            "edited_args": job.payload.get("edited_args"),
                            "job_id": job.job_id,
                            "started_at": started_at.isoformat(),
                            "deadline_at": deadline_at.isoformat(),
                        }
                    ),
                )

            if cp_values.get("job_id") == job.job_id:
                return await self._recover_from_checkpoint(
                    run=run,
                    cp_values=cp_values,
                    cp_next=cp_next,
                    cp_interrupts=cp_interrupts,
                    base_config=base_config,
                    started_at=started_at,
                    deadline_at=deadline_at,
                )

            logger.info(
                "Skipping RESUME_APPROVAL with no matching pending approval interrupt",
                extra={"event": "job_replay_skip", "approval_id": target_approval_id},
            )
            return ("skip", run)

        if job.job_type == JobType.RESUME_INPUT:
            if run.status in TERMINAL_RUN_STATUSES or run.status == RunStatus.WAITING_APPROVAL:
                logger.info(
                    "Skipping replayed RESUME_INPUT for run past interrupt",
                    extra={"event": "job_replay_skip", "status": run.status.value},
                )
                return ("skip", run)

            target_call_id = job.payload.get("tool_call_id")
            if self._has_matching_interrupt(
                cp_interrupts,
                interrupt_type="ask_user",
                match_key="tool_call_id" if target_call_id else None,
                match_value=target_call_id,
            ):
                user_message = str(job.payload.get("message") or "").strip()
                updated = await self.storage.update_run_if_status(
                    run.run_id,
                    expected_statuses=(
                        RunStatus.QUEUED,
                        RunStatus.RUNNING,
                        RunStatus.WAITING_INPUT,
                    ),
                    status=RunStatus.RUNNING,
                )
                if updated is None:
                    return ("skip", await self.storage.get_run(run.run_id) or run)
                logger.info(
                    "Resuming run from operator clarification",
                    extra={"event": "run_resumed_input", "job_type": job.job_type.value},
                )
                return (
                    "invoke",
                    Command(
                        resume={
                            "message": user_message,
                            "job_id": job.job_id,
                            "started_at": started_at.isoformat(),
                            "deadline_at": deadline_at.isoformat(),
                        }
                    ),
                )

            if cp_values.get("job_id") == job.job_id:
                return await self._recover_from_checkpoint(
                    run=run,
                    cp_values=cp_values,
                    cp_next=cp_next,
                    cp_interrupts=cp_interrupts,
                    base_config=base_config,
                    started_at=started_at,
                    deadline_at=deadline_at,
                )

            logger.info(
                "Skipping RESUME_INPUT with no matching pending ask_user interrupt",
                extra={"event": "job_replay_skip"},
            )
            return ("skip", run)

        if job.job_type == JobType.CONTINUE_RUN:
            if run.status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
                logger.info(
                    "Skipping replayed CONTINUE_RUN for already paused or terminal run",
                    extra={"event": "job_replay_skip", "status": run.status.value},
                )
                return ("skip", run)

            continue_msg_id = f"continue:{job.job_id}"
            if self._checkpoint_has_message_id(cp_values, continue_msg_id) or (
                cp_values.get("job_id") == job.job_id
            ):
                return await self._recover_from_checkpoint(
                    run=run,
                    cp_values=cp_values,
                    cp_next=cp_next,
                    cp_interrupts=cp_interrupts,
                    base_config=base_config,
                    started_at=started_at,
                    deadline_at=deadline_at,
                    log_message="Resuming reclaimed CONTINUE_RUN from persisted checkpoint",
                )

            follow_up_message = str(job.payload.get("message") or "").strip()
            updated = await self.storage.update_run_if_status(
                run.run_id,
                expected_statuses=(RunStatus.QUEUED, RunStatus.RUNNING),
                status=RunStatus.RUNNING,
                step_count=0,
                completed_at=None,
                error=None,
                pending_question=None,
                pending_approval_id=None,
            )
            if updated is None:
                return ("skip", await self.storage.get_run(run.run_id) or run)
            if not await self._has_trace_event(
                run.run_id,
                event_type=TraceEventType.INPUT_RECEIVED,
                job_id=job.job_id,
            ):
                await self.trace_recorder.record(
                    run_id=run.run_id,
                    job_id=job.job_id,
                    step=0,
                    event_type=TraceEventType.INPUT_RECEIVED,
                    input_payload={"job_type": job.job_type.value},
                    output_payload={"message": follow_up_message},
                )
            logger.info(
                "Continuing completed run with follow-up instruction",
                extra={"event": "run_continued"},
            )
            return (
                "invoke",
                self._build_graph_input(
                    run=run,
                    job=job,
                    messages=[HumanMessage(content=follow_up_message, id=continue_msg_id)],
                    step_count=0,
                    final_response=None,
                    started_at=started_at,
                    deadline_at=deadline_at,
                ),
            )

        raise ValueError(f"Unsupported job_type '{job.job_type.value}'")

    async def execute_job(self, job: JobRecord) -> RunRecord:
        """Execute a claimed job against the run's LangGraph thread."""
        run = await self.storage.get_run(job.run_id)
        if run is None:
            raise NotFoundError("Run", job.run_id)

        if run.status == RunStatus.CANCELLED:
            with bind_log_context(
                run_id=run.run_id,
                job_id=job.job_id,
                thread_id=run.thread_id,
                step=run.step_count,
            ):
                logger.info(
                    "Skipping job execution for cancelled run",
                    extra={"event": "run_cancelled_skip", "job_type": job.job_type.value},
                )
            return run

        with bind_log_context(
            run_id=run.run_id,
            job_id=job.job_id,
            thread_id=run.thread_id,
            step=run.step_count,
        ):
            started_at = utc_now()
            deadline_at = started_at + timedelta(seconds=run.config.max_duration_seconds)
            base_config: RunnableConfig = {"configurable": {"thread_id": run.thread_id}}
            checkpoint_state = await self.graph.aget_state(base_config)

            action, payload = await self._prepare_job_action(
                run=run,
                job=job,
                checkpoint_state=checkpoint_state,
                base_config=base_config,
                started_at=started_at,
                deadline_at=deadline_at,
            )
            if action == "skip":
                skipped_run: RunRecord = payload
                return skipped_run

            result: dict[str, Any]
            if action == "finalize":
                result = payload
            else:
                callbacks = self.opik_factory.build_callbacks(
                    run_id=run.run_id,
                    thread_id=run.thread_id,
                    graph=self.graph,
                    job_id=job.job_id,
                    tags=[
                        f"job_type:{job.job_type.value}",
                        f"provider:{self.model_adapter.provider_name}",
                    ],
                    metadata={
                        "job_type": job.job_type.value,
                        "provider": self.model_adapter.provider_name,
                    },
                )
                graph_config: RunnableConfig = {
                    "configurable": {"thread_id": run.thread_id},
                    "callbacks": callbacks,
                    "recursion_limit": max(50, run.config.max_steps * 6 + 10),
                }
                try:
                    result = await self.graph.ainvoke(payload, config=graph_config)
                except Exception as exc:
                    error_detail = ErrorDetail(
                        code=ErrorCode.INTERNAL_ERROR,
                        message=str(exc) or exc.__class__.__name__,
                        details={"exception_type": exc.__class__.__name__},
                    )
                    failed_update = await self.storage.update_run_if_status(
                        run.run_id,
                        expected_statuses=ACTIVE_RUN_STATUSES,
                        status=RunStatus.FAILED,
                        pending_approval_id=None,
                        pending_question=None,
                        error=error_detail,
                        completed_at=utc_now(),
                    )
                    if failed_update is None:
                        latest_on_err = await self.storage.get_run(run.run_id)
                        if (
                            latest_on_err is not None
                            and latest_on_err.status == RunStatus.CANCELLED
                        ):
                            return latest_on_err
                    else:
                        await self.trace_recorder.record(
                            run_id=run.run_id,
                            job_id=job.job_id,
                            step=run.step_count,
                            event_type=TraceEventType.RUN_FAILED,
                            error=error_detail,
                        )
                    logger.exception("Run execution failed", extra={"event": "run_failed"})
                    raise
                finally:
                    await self.opik_factory.aflush(callbacks)

            return await self._finalize_run(run=run, job=job, result=result)

    async def _finalize_run(
        self,
        *,
        run: RunRecord,
        job: JobRecord,
        result: dict[str, Any],
    ) -> RunRecord:
        """Persist paused, cancelled, or terminal run outcomes atomically without races."""
        latest_run = await self.storage.get_run(run.run_id)
        final_step = int(result.get("step_count", run.step_count))
        usage = RunUsage.model_validate(result.get("usage", run.usage.model_dump()))

        if (latest_run is not None and latest_run.status == RunStatus.CANCELLED) or (
            result.get("status") == RunStatus.CANCELLED.value
        ):
            cancelled_update = await self.storage.update_run_if_status(
                run.run_id,
                expected_statuses=(RunStatus.CANCELLED,),
                latest_reasoning=result.get("latest_reasoning")
                or (latest_run.latest_reasoning if latest_run else None),
                step_count=final_step,
                usage=usage,
            )
            logger.info(
                "Halted run execution due to cancellation",
                extra={"event": "run_cancelled_halt", "step": final_step},
            )
            return cancelled_update or latest_run or run

        interrupts = result.get("__interrupt__")
        if interrupts:
            first_interrupt = interrupts[0]
            interrupt_payload = getattr(first_interrupt, "value", first_interrupt)
            paused_reasoning = (
                result.get("latest_reasoning")
                or (latest_run.latest_reasoning if latest_run else run.latest_reasoning)
            )
            if (
                isinstance(interrupt_payload, dict)
                and interrupt_payload.get("type") == "approval_required"
            ):
                approval_id = interrupt_payload.get("approval_id")
                paused_update = await self.storage.update_run_if_status(
                    run.run_id,
                    expected_statuses=ACTIVE_RUN_STATUSES,
                    status=RunStatus.WAITING_APPROVAL,
                    pending_approval_id=approval_id,
                    pending_question=None,
                    latest_reasoning=paused_reasoning,
                    step_count=final_step,
                    usage=usage,
                )
                if paused_update is None:
                    current = await self.storage.get_run(run.run_id)
                    if current is not None and current.status == RunStatus.CANCELLED:
                        await self.storage.cancel_pending_approvals_for_run(run.run_id)
                        return current
                    return current or latest_run or run
                logger.info(
                    "Run paused awaiting approval",
                    extra={
                        "event": "run_paused",
                        "status": RunStatus.WAITING_APPROVAL.value,
                        "approval_id": approval_id,
                        "step": final_step,
                    },
                )
                return paused_update

            paused_update = await self.storage.update_run_if_status(
                run.run_id,
                expected_statuses=ACTIVE_RUN_STATUSES,
                status=RunStatus.WAITING_INPUT,
                pending_approval_id=None,
                latest_reasoning=paused_reasoning,
                step_count=final_step,
                usage=usage,
            )
            if paused_update is None:
                return await self.storage.get_run(run.run_id) or latest_run or run
            logger.info(
                "Paused run execution awaiting operator input",
                extra={
                    "event": "run_paused",
                    "status": RunStatus.WAITING_INPUT.value,
                    "step": final_step,
                },
            )
            return paused_update

        final_status = RunStatus(result.get("status", RunStatus.COMPLETED.value))
        raw_error = result.get("error")
        final_error = ErrorDetail.model_validate(raw_error) if raw_error else None
        completed_at = utc_now()

        updated = await self.storage.update_run_if_status(
            run.run_id,
            expected_statuses=ACTIVE_RUN_STATUSES,
            status=final_status,
            pending_approval_id=None,
            latest_reasoning=result.get("latest_reasoning"),
            final_response=result.get("final_response"),
            pending_question=None,
            step_count=final_step,
            usage=usage,
            error=final_error,
            completed_at=completed_at,
        )
        if updated is None:
            current = await self.storage.get_run(run.run_id)
            logger.info(
                "Skipped terminal status update because run was already cancelled or finalized",
                extra={
                    "event": "run_finalize_skip",
                    "current_status": current.status.value if current else None,
                    "attempted_status": final_status.value,
                },
            )
            return current or latest_run or run

        usage_summary = usage.model_dump(
            include={"input_tokens", "output_tokens", "total_tokens"}
        )
        if final_status == RunStatus.COMPLETED:
            if not await self._has_trace_event(
                run.run_id,
                event_type=TraceEventType.RUN_COMPLETED,
                job_id=job.job_id,
            ):
                await self.trace_recorder.record(
                    run_id=run.run_id,
                    job_id=job.job_id,
                    step=final_step,
                    event_type=TraceEventType.RUN_COMPLETED,
                    reasoning=updated.latest_reasoning,
                    output_payload={"final_response": updated.final_response},
                    usage=usage_summary,
                )
            logger.info(
                "Completed run execution",
                extra={"event": "run_completed", "step": final_step},
            )
        else:
            if not await self._has_trace_event(
                run.run_id,
                event_type=TraceEventType.RUN_FAILED,
                job_id=job.job_id,
            ):
                await self.trace_recorder.record(
                    run_id=run.run_id,
                    job_id=job.job_id,
                    step=final_step,
                    event_type=TraceEventType.RUN_FAILED,
                    reasoning=updated.latest_reasoning,
                    output_payload={"status": final_status.value},
                    usage=usage_summary,
                    error=final_error,
                )
            logger.warning(
                "Run terminated with non-completed status",
                extra={
                    "event": "run_failed",
                    "status": final_status.value,
                    "step": final_step,
                    "error_code": final_error.code.value if final_error else None,
                },
            )
        return updated
