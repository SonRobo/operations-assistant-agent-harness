"""LangGraph approval_and_incident_gate node using native interrupt() and Command(resume)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from ops_harness.config import Settings
from ops_harness.domain.enums import (
    ACTIVE_RUN_STATUSES,
    TERMINAL_RUN_STATUS_VALUES,
    ApprovalDecision,
    ApprovalStatus,
    RunStatus,
    TraceEventType,
)
from ops_harness.domain.errors import ErrorCode
from ops_harness.domain.models import (
    ApprovalRecord,
    FaultRule,
    RunUsage,
    add_usage,
    truncate_at_word_boundary,
    utc_now,
)
from ops_harness.graph.state import AgentGraphState
from ops_harness.observability.logging import bind_log_context
from ops_harness.observability.tracer import ExecutionTraceRecorder
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.incident_tool import (
    CREATE_INCIDENT_TOOL_NAME,
    CreateIncidentInput,
    build_incident_idempotency_key,
)
from ops_harness.tools.registry import ToolExecutionContext, ToolExecutor

logger = logging.getLogger(__name__)


def _resolve_approval_reasoning(
    turn_reasoning: str | None,
    proposed_args: dict[str, Any],
) -> str:
    """Use the current turn's rationale when present; otherwise synthesize from proposed fields."""
    if turn_reasoning and turn_reasoning.strip():
        return turn_reasoning.strip()
    severity = str(proposed_args.get("severity") or "SEV3").strip()
    title = str(proposed_args.get("title") or "Operational incident").strip()
    description = truncate_at_word_boundary(str(proposed_args.get("description") or ""), 280)
    if description:
        return f"Proposed {severity} incident '{title}': {description}"
    return f"Proposed {severity} incident '{title}' for human approval."


class ApprovalGateNode:
    """Gates side-effecting create_incident calls behind native LangGraph interrupt()."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBundle,
        trace_recorder: ExecutionTraceRecorder,
        tool_executor: ToolExecutor,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._trace_recorder = trace_recorder
        self._tool_executor = tool_executor

    def _is_approval_call(self, call: dict[str, Any]) -> bool:
        name = str(call.get("name") or "")
        spec = self._tool_executor.registry.get(name)
        return spec is not None and spec.requires_approval

    def route_after_approval(self, state: AgentGraphState) -> str:
        """Honor termination or process remaining approval-gated calls before next turn."""
        if state.get("status") in TERMINAL_RUN_STATUS_VALUES:
            return "end"
        pending = state.get("pending_tool_calls") or []
        if any(self._is_approval_call(call) for call in pending):
            return "approval_and_incident_gate"
        return "check_limits"

    async def approval_and_incident_gate(
        self,
        state: AgentGraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """Validate, pause via interrupt(), apply human decision, and execute create_incident."""
        del config
        pending = list(state.get("pending_tool_calls") or [])
        target_index = next(
            (idx for idx, call in enumerate(pending) if self._is_approval_call(call)),
            None,
        )
        if target_index is None:
            return {"status": RunStatus.RUNNING.value}

        target_call = pending[target_index]
        remaining_pending = [call for idx, call in enumerate(pending) if idx != target_index]

        run_id = state["run_id"]
        job_id = state.get("job_id")
        thread_id = state["thread_id"]
        step = int(state.get("step_count", 0))
        tool_call_id = str(target_call.get("id") or "")
        tool_name = str(target_call.get("name") or CREATE_INCIDENT_TOOL_NAME)
        raw_args = target_call.get("args", {})
        prior_usage = dict(state.get("usage") or {})

        existing_run = await self._storage.get_run(run_id)
        if existing_run is not None and existing_run.status == RunStatus.CANCELLED:
            return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

        proposed_args = CreateIncidentInput.model_validate(raw_args).model_dump(mode="json")
        idempotency_key = build_incident_idempotency_key(
            run_id=run_id,
            thread_id=thread_id,
            job_id=job_id,
            tool_call_id=tool_call_id,
            proposed_args=proposed_args,
            step=step,
        )

        approval = await self._ensure_pending_approval(
            state=state,
            run_id=run_id,
            job_id=job_id,
            thread_id=thread_id,
            step=step,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            proposed_args=proposed_args,
            idempotency_key=idempotency_key,
            prior_usage=prior_usage,
        )
        if approval is None:
            return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

        resume_value: Any = interrupt(
            {
                "type": "approval_required",
                "approval_id": approval.approval_id,
                "run_id": run_id,
                "thread_id": thread_id,
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "idempotency_key": approval.idempotency_key,
                "proposed_args": approval.proposed_args,
                "reasoning": approval.reasoning,
            }
        )

        latest_run = await self._storage.get_run(run_id)
        if latest_run is not None and latest_run.status == RunStatus.CANCELLED:
            return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

        decision_data = resume_value if isinstance(resume_value, dict) else {}
        current_job_id = str(decision_data.get("job_id") or job_id or "") or None
        resume_started_at = (
            str(decision_data["started_at"])
            if decision_data.get("started_at") is not None
            else None
        )
        resume_deadline_at = (
            str(decision_data["deadline_at"])
            if decision_data.get("deadline_at") is not None
            else None
        )
        decision = ApprovalDecision(str(decision_data["decision"]))
        reviewer = decision_data.get("reviewer")
        note = decision_data.get("note")
        latest_approval = await self._storage.get_approval(approval.approval_id) or approval

        with bind_log_context(
            run_id=run_id,
            job_id=current_job_id,
            thread_id=thread_id,
            step=step,
        ):
            if decision == ApprovalDecision.REJECT:
                return await self._handle_rejection(
                    run_id=run_id,
                    current_job_id=current_job_id,
                    step=step,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    latest_approval=latest_approval,
                    reviewer=reviewer,
                    note=note,
                    remaining_pending=remaining_pending,
                    resume_started_at=resume_started_at,
                    resume_deadline_at=resume_deadline_at,
                )
            return await self._handle_approval_and_execute(
                state=state,
                run_id=run_id,
                current_job_id=current_job_id,
                thread_id=thread_id,
                step=step,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                latest_approval=latest_approval,
                decision=decision,
                reviewer=reviewer,
                note=note,
                raw_edited_args=decision_data.get("edited_args"),
                prior_usage=prior_usage,
                remaining_pending=remaining_pending,
                resume_started_at=resume_started_at,
                resume_deadline_at=resume_deadline_at,
            )

    async def _ensure_pending_approval(
        self,
        *,
        state: AgentGraphState,
        run_id: str,
        job_id: str | None,
        thread_id: str,
        step: int,
        tool_call_id: str,
        tool_name: str,
        proposed_args: dict[str, Any],
        idempotency_key: str,
        prior_usage: dict[str, Any],
    ) -> ApprovalRecord | None:
        """Create a PENDING approval and pause the run idempotently before interrupt()."""
        existing = await self._storage.get_approval_by_idempotency_key(idempotency_key)
        if existing is not None:
            return existing

        approval_reasoning = _resolve_approval_reasoning(state.get("turn_reasoning"), proposed_args)
        candidate = ApprovalRecord(
            run_id=run_id,
            thread_id=thread_id,
            tool_call_id=tool_call_id or None,
            tool_name=tool_name,
            proposed_args=proposed_args,
            idempotency_key=idempotency_key,
            reasoning=approval_reasoning,
            status=ApprovalStatus.PENDING,
        )
        approval = await self._storage.create_approval(candidate)
        if approval.approval_id != candidate.approval_id:
            return approval

        paused_run = await self._storage.update_run_if_status(
            run_id,
            expected_statuses=ACTIVE_RUN_STATUSES,
            status=RunStatus.WAITING_APPROVAL,
            pending_approval_id=approval.approval_id,
            latest_reasoning=state.get("turn_reasoning") or state.get("latest_reasoning"),
            step_count=step,
            usage=RunUsage.model_validate(prior_usage),
        )
        if paused_run is None:
            await self._storage.cancel_pending_approvals_for_run(run_id)
            return None

        with bind_log_context(run_id=run_id, job_id=job_id, thread_id=thread_id, step=step):
            await self._trace_recorder.record(
                run_id=run_id,
                job_id=job_id,
                step=step,
                event_type=TraceEventType.APPROVAL_REQUESTED,
                reasoning=approval_reasoning,
                tool_name=tool_name,
                input_payload={
                    "approval_id": approval.approval_id,
                    "idempotency_key": approval.idempotency_key,
                    "tool_call_id": tool_call_id,
                    "proposed_args": approval.proposed_args,
                },
            )
            logger.info(
                "Paused run awaiting human approval for create_incident",
                extra={
                    "event": "approval_requested",
                    "approval_id": approval.approval_id,
                    "tool_name": tool_name,
                },
            )
        return approval

    async def _handle_rejection(
        self,
        *,
        run_id: str,
        current_job_id: str | None,
        step: int,
        tool_call_id: str,
        tool_name: str,
        latest_approval: ApprovalRecord,
        reviewer: Any,
        note: Any,
        remaining_pending: list[dict[str, Any]],
        resume_started_at: str | None,
        resume_deadline_at: str | None,
    ) -> dict[str, Any]:
        """Persist human rejection and return a structured rejection ToolMessage."""
        if latest_approval.status == ApprovalStatus.PENDING:
            updated_approval = await self._storage.update_approval(
                latest_approval.approval_id,
                status=ApprovalStatus.REJECTED,
                reviewer=reviewer,
                decision_note=note,
                decided_at=utc_now(),
            )
            if updated_approval is not None:
                latest_approval = updated_approval
            await self._trace_recorder.record(
                run_id=run_id,
                job_id=current_job_id,
                step=step,
                event_type=TraceEventType.APPROVAL_DECIDED,
                tool_name=tool_name,
                input_payload={
                    "approval_id": latest_approval.approval_id,
                    "decision": ApprovalDecision.REJECT.value,
                    "reviewer": reviewer,
                    "note": note,
                    "proposed_args": latest_approval.proposed_args,
                },
                output_payload={"status": ApprovalStatus.REJECTED.value},
            )
            logger.info(
                "Human reviewer rejected create_incident",
                extra={
                    "event": "approval_decided",
                    "approval_id": latest_approval.approval_id,
                    "decision": ApprovalDecision.REJECT.value,
                },
            )

        resumed_run = await self._storage.update_run_if_status(
            run_id,
            expected_statuses=ACTIVE_RUN_STATUSES,
            status=RunStatus.RUNNING,
            pending_approval_id=None,
        )
        if resumed_run is None:
            return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

        rejection_reason = note or "Incident creation request was rejected by the human reviewer."
        rejection_obs = {
            "ok": False,
            "approved": False,
            "decision": ApprovalDecision.REJECT.value,
            "status": ApprovalStatus.REJECTED.value,
            "approval_id": latest_approval.approval_id,
            "tool_name": tool_name,
            "reviewer": latest_approval.reviewer,
            "reason": rejection_reason,
            "note": latest_approval.decision_note,
            "proposed_args": latest_approval.proposed_args,
            "message": (
                f"Human reviewer rejected create_incident ({latest_approval.approval_id}). "
                f"Reason: {rejection_reason}"
            ),
        }
        update: dict[str, Any] = {
            "messages": [
                ToolMessage(
                    content=json.dumps(rejection_obs, sort_keys=True),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ],
            "job_id": current_job_id or "",
            "pending_tool_calls": remaining_pending,
            "status": RunStatus.RUNNING.value,
        }
        if resume_started_at is not None:
            update["started_at"] = resume_started_at
        if resume_deadline_at is not None:
            update["deadline_at"] = resume_deadline_at
        return update

    async def _handle_approval_and_execute(
        self,
        *,
        state: AgentGraphState,
        run_id: str,
        current_job_id: str | None,
        thread_id: str,
        step: int,
        tool_call_id: str,
        tool_name: str,
        latest_approval: ApprovalRecord,
        decision: ApprovalDecision,
        reviewer: Any,
        note: Any,
        raw_edited_args: Any,
        prior_usage: dict[str, Any],
        remaining_pending: list[dict[str, Any]],
        resume_started_at: str | None,
        resume_deadline_at: str | None,
    ) -> dict[str, Any]:
        """Persist human approval/edit, execute create_incident, and return observation."""
        if decision == ApprovalDecision.EDIT:
            if not isinstance(raw_edited_args, dict) or not raw_edited_args:
                raise ValueError("edited_args must be provided when decision is 'edit'")
            merged_raw = {**latest_approval.proposed_args, **raw_edited_args}
            final_args = CreateIncidentInput.model_validate(merged_raw).model_dump(mode="json")
            persisted_edited_args: dict[str, Any] | None = {
                key: final_args[key] for key in raw_edited_args if key in final_args
            }
        else:
            final_args = CreateIncidentInput.model_validate(
                latest_approval.proposed_args
            ).model_dump(mode="json")
            persisted_edited_args = None

        if latest_approval.status == ApprovalStatus.PENDING:
            updated_approval = await self._storage.update_approval(
                latest_approval.approval_id,
                status=ApprovalStatus.APPROVED,
                edited_args=persisted_edited_args,
                final_args=final_args,
                reviewer=reviewer,
                decision_note=note,
                decided_at=utc_now(),
            )
            if updated_approval is not None:
                latest_approval = updated_approval
            await self._trace_recorder.record(
                run_id=run_id,
                job_id=current_job_id,
                step=step,
                event_type=TraceEventType.APPROVAL_DECIDED,
                tool_name=tool_name,
                input_payload={
                    "approval_id": latest_approval.approval_id,
                    "decision": decision.value,
                    "reviewer": reviewer,
                    "note": note,
                    "proposed_args": latest_approval.proposed_args,
                    "edited_args": persisted_edited_args,
                    "final_args": final_args,
                },
                output_payload={"status": ApprovalStatus.APPROVED.value},
            )
            logger.info(
                "Human reviewer approved create_incident",
                extra={
                    "event": "approval_decided",
                    "approval_id": latest_approval.approval_id,
                    "decision": decision.value,
                },
            )

        resumed_run = await self._storage.update_run_if_status(
            run_id,
            expected_statuses=ACTIVE_RUN_STATUSES,
            status=RunStatus.RUNNING,
            pending_approval_id=None,
        )
        if resumed_run is None:
            return {"pending_tool_calls": [], "status": RunStatus.CANCELLED.value}

        tool_timeout = float(
            state.get("tool_timeout_seconds", self._settings.default_tool_timeout_seconds)
        )
        raw_faults = state.get("debug_faults") or {}
        debug_faults = {
            name: FaultRule.model_validate(rule) for name, rule in raw_faults.items()
        }
        effective_deadline_raw = resume_deadline_at or state.get("deadline_at")
        effective_deadline = (
            datetime.fromisoformat(effective_deadline_raw) if effective_deadline_raw else None
        )
        exec_context = ToolExecutionContext(
            run_id=run_id,
            job_id=current_job_id,
            thread_id=thread_id,
            step=step,
            tool_call_id=tool_call_id,
            timeout_seconds=tool_timeout,
            deadline_at=effective_deadline,
            debug_faults=debug_faults,
            approval_id=latest_approval.approval_id,
        )
        exec_result = await self._tool_executor.execute(tool_name, final_args, exec_context)

        updated_usage = add_usage(
            prior_usage,
            tool_calls=1,
            latency_ms=exec_result.duration_ms,
        )
        if exec_result.error is not None and exec_result.error.code == ErrorCode.TIMED_OUT:
            await self._trace_recorder.record(
                run_id=run_id,
                job_id=current_job_id,
                step=step,
                event_type=TraceEventType.LIMIT_REACHED,
                tool_name=tool_name,
                duration_ms=exec_result.duration_ms,
                output_payload={
                    "limit": "max_duration_seconds",
                    "status": RunStatus.TIMED_OUT.value,
                },
                error=exec_result.error,
            )
            return {
                "job_id": current_job_id or "",
                "pending_tool_calls": [],
                "usage": updated_usage,
                "status": RunStatus.TIMED_OUT.value,
                "error": exec_result.error.model_dump(mode="json"),
            }

        if exec_result.ok and exec_result.output is not None:
            was_edited = (decision == ApprovalDecision.EDIT) or bool(latest_approval.edited_args)
            decision_label = "edited_and_approved" if was_edited else "approved"
            incident_payload = dict(exec_result.output)
            status_note = (
                "Human approval has already been completed and the incident ticket has been "
                "created. No further approval is required; incident.status == 'OPEN' means the "
                "newly created ticket is active and open for engineering triage (not pending "
                "approval)."
            )
            if was_edited:
                status_note += (
                    " The human reviewer adjusted one or more incident fields before approving; "
                    "reflect final_args accurately in your response."
                )
            enriched_obs: dict[str, Any] = {
                **incident_payload,
                "ok": True,
                "approved": True,
                "approval_status": ApprovalStatus.APPROVED.value,
                "decision": decision_label,
                "was_edited": was_edited,
                "approval_id": latest_approval.approval_id,
                "reviewer": latest_approval.reviewer,
                "decision_note": latest_approval.decision_note,
                "proposed_args": latest_approval.proposed_args,
                "edited_args": latest_approval.edited_args,
                "final_args": final_args,
                "incident": incident_payload,
                "status_note": status_note,
            }
            tool_observation_content = json.dumps(enriched_obs, sort_keys=True)
        else:
            tool_observation_content = exec_result.to_observation_json()

        update: dict[str, Any] = {
            "messages": [
                ToolMessage(
                    content=tool_observation_content,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ],
            "job_id": current_job_id or "",
            "pending_tool_calls": remaining_pending,
            "usage": updated_usage,
            "status": RunStatus.RUNNING.value,
        }
        if resume_started_at is not None:
            update["started_at"] = resume_started_at
        if resume_deadline_at is not None:
            update["deadline_at"] = resume_deadline_at
        return update
