"""Deterministic scripted and mock LLM adapter for offline runs and tests."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from ops_harness.llm.base import (
    ModelResponse,
    TokenUsage,
    ToolCallSpec,
    extract_reasoning_and_answer,
)

TurnEntry = ModelResponse | Exception | Callable[[Sequence[BaseMessage]], ModelResponse]

_KNOWN_SERVICES: tuple[str, ...] = (
    "payments-api",
    "notification-dispatcher",
    "search-indexer",
    "checkout-service",
    "inventory-service",
    "api-gateway",
    "fraud-scoring-service",
    "webhook-relay",
    "analytics-pipeline",
    "reporting-export-service",
    "auth-service",
    "billing-api",
    "catalog-service",
    "cart-service",
    "pricing-engine",
    "user-profile-service",
    "ledger-service",
    "redis-cache",
    "event-bus",
)

_AMBIGUOUS_OBJECTIVE_CUES: tuple[str, ...] = (
    "things seem slow",
    "something seems slow",
    "something is slow",
    "everything is slow",
    "slow right now",
    "something is broken",
    "something is wrong",
    "roll back the latest",
    "rollback the latest",
    "latest release",
    "anything down",
    "what is broken",
    "ambiguous",
)


def _extract_tool_names(tools: Sequence[Any]) -> set[str]:
    names: set[str] = set()
    for tool in tools:
        name = getattr(tool, "name", None)
        if isinstance(name, str) and name:
            names.add(name)
    return names


_ESCALATION_PATTERN = re.compile(
    r"\b(create|open|file|raise|log)\s+(an?\s+)?(?:sev[1-4]\s+)?incident\b"
    r"|\bescalat(?:e|ing)\b"
    r"|\bescalation\b(?!\s+(?:policy|policies|criteria|standards?|protocols?|runbooks?|guides?|procedures?|rules?))",
    flags=re.IGNORECASE,
)

_EXPLICIT_ESCALATION_ACTION_PATTERN = re.compile(
    r"\b(create|open|file|raise|log)\s+(an?\s+)?(?:sev[1-4]\s+)?incident\b|\bescalat(?:e|ing)\b",
    flags=re.IGNORECASE,
)

_READONLY_POLICY_QUESTION_PATTERN = re.compile(
    r"^\s*(?:what|where|when|how|explain|describe|summarize|list|show)\b.*"
    r"\b(?:policy|policies|criteria|standards?|protocol|runbook|playbook|procedure|guide|sop)\b",
    flags=re.IGNORECASE,
)

_KB_LOOKUP_PATTERN = re.compile(
    r"\b(how\s+do\s+(?:we|i)|how\s+to|what\s+is\s+(?:our|the)|where\s+is\s+(?:our|the))\b"
    r"|\b(runbook|playbook|policy|policies|procedure|procedures|guide|documentation|docs|sop|"
    r"knowledge\s+base|checklist|rotate|rotation|failover|mtls|certificate|certificates|"
    r"sev[1-4]|rollback)\b",
    flags=re.IGNORECASE,
)

_NON_SERVICE_HYPHENATED: frozenset[str] = frozenset(
    {
        "multi-region",
        "cross-region",
        "read-only",
        "real-time",
        "on-call",
        "non-healthy",
        "end-to-end",
        "self-hosted",
        "zero-key",
        "follow-up",
        "dead-letter",
        "high-latency",
        "low-latency",
        "two-stage",
        "side-effect",
        "side-effecting",
        "pre-deploy",
    }
)

_UNKNOWN_SERVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s+"
        r"(?:status|health|telemetry|metrics|latency|error\s+rate|uptime|outage|degradation)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:status|health|telemetry|metrics|latency|error\s+rate|uptime)\s+"
        r"(?:of|for|on)\s+([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s+"
        r"(?:is\s+)?(?:healthy|degraded|down|crashing|failing|experiencing)\b",
        flags=re.IGNORECASE,
    ),
)


def _wants_incident_escalation(objective: str) -> bool:
    if not _ESCALATION_PATTERN.search(objective):
        return False
    return not (
        _READONLY_POLICY_QUESTION_PATTERN.search(objective)
        and not _EXPLICIT_ESCALATION_ACTION_PATTERN.search(objective)
    )


def _is_kb_lookup_objective(objective: str) -> bool:
    return bool(_KB_LOOKUP_PATTERN.search(objective))


def _detect_service_name(objective: str) -> str | None:
    lowered = objective.lower()
    for service in _KNOWN_SERVICES:
        if re.search(rf"(?<![a-z0-9-]){re.escape(service)}(?![a-z0-9-])", lowered):
            return service
    return None


def _detect_unknown_service_name(objective: str) -> str | None:
    if _detect_service_name(objective) is not None:
        return None
    lowered = objective.lower()
    for pattern in _UNKNOWN_SERVICE_PATTERNS:
        for match in pattern.finditer(lowered):
            candidate = match.group(1)
            if candidate not in _NON_SERVICE_HYPHENATED and candidate not in _KNOWN_SERVICES:
                return candidate
    return None


def _is_ambiguous_objective(objective: str) -> bool:
    if _detect_service_name(objective) is not None:
        return False
    if _detect_unknown_service_name(objective) is not None:
        return False
    lowered = objective.lower()
    return any(cue in lowered for cue in _AMBIGUOUS_OBJECTIVE_CUES)


class ScriptedModelAdapter:
    """Deterministic ModelAdapter supporting queued test turns and objective fallback."""

    def __init__(self, turns: Sequence[TurnEntry] = ()) -> None:
        self._turns: deque[TurnEntry] = deque(turns)

    @property
    def provider_name(self) -> str:
        return "mock"

    def queue_turns(self, *turns: TurnEntry) -> None:
        """Append scripted responses, callables, or exceptions to the turn queue."""
        self._turns.extend(turns)

    async def ainvoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[Any] = (),
        callbacks: Sequence[Any] = (),
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del callbacks, timeout_seconds

        if self._turns:
            entry = self._turns.popleft()
            if isinstance(entry, Exception):
                raise entry
            response = entry(messages) if callable(entry) else entry
            return self._normalize_response(response)

        return self._default_response(messages, tools=tools)

    def _normalize_response(self, response: ModelResponse) -> ModelResponse:
        if response.reasoning is None and response.content:
            reasoning, answer = extract_reasoning_and_answer(response.content)
            if reasoning is not None:
                return response.model_copy(
                    update={
                        "reasoning": reasoning,
                        "content": answer,
                        "raw_content": response.raw_content or response.content,
                        "model_name": response.model_name or "mock-scripted",
                    }
                )
        return response.model_copy(
            update={"model_name": response.model_name or "mock-scripted"}
        )

    @staticmethod
    def _build_diagnostic_tool_turn(
        *,
        service_name: str,
        reasoning: str,
        msg_seq: int,
        input_tokens: int,
    ) -> ModelResponse:
        output_tokens = 28
        return ModelResponse(
            content="",
            reasoning=reasoning,
            tool_calls=[
                ToolCallSpec(
                    id=f"mock_status_{service_name}_{msg_seq}",
                    name="get_service_status",
                    args={"service_name": service_name},
                ),
                ToolCallSpec(
                    id=f"mock_kb_{service_name}_{msg_seq}",
                    name="search_knowledge_base",
                    args={"query": f"{service_name} runbook severity", "limit": 3},
                ),
            ],
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            raw_content=f"<reasoning>{reasoning}</reasoning>",
            model_name="mock-deterministic",
        )

    def _default_response(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[Any] = (),
    ) -> ModelResponse:
        objective = ""
        last_human_idx = -1
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                objective = str(msg.content)
                last_human_idx = idx

        tool_messages = [
            msg
            for msg in messages[last_human_idx + 1 :]
            if isinstance(msg, ToolMessage)
        ]
        available_tools = _extract_tool_names(tools)
        target_service = _detect_service_name(objective)
        unknown_service = (
            _detect_unknown_service_name(objective) if target_service is None else None
        )
        msg_seq = len(messages)

        if (
            not tool_messages
            and target_service is not None
            and "get_service_status" in available_tools
            and "search_knowledge_base" in available_tools
        ):
            return self._build_diagnostic_tool_turn(
                service_name=target_service,
                reasoning=(
                    f"Inspecting live telemetry for {target_service} and searching internal "
                    "runbooks to ground the diagnosis."
                ),
                msg_seq=msg_seq,
                input_tokens=max(16, len(objective.split()) * 4),
            )

        if (
            not tool_messages
            and target_service is None
            and unknown_service is not None
            and "get_service_status" in available_tools
        ):
            unknown_tool_calls: list[ToolCallSpec] = [
                ToolCallSpec(
                    id=f"mock_status_{unknown_service}_{msg_seq}",
                    name="get_service_status",
                    args={"service_name": unknown_service},
                )
            ]
            include_kb = (
                "search_knowledge_base" in available_tools
                and _is_kb_lookup_objective(objective)
            )
            if include_kb:
                unknown_tool_calls.append(
                    ToolCallSpec(
                        id=f"mock_kb_{unknown_service}_{msg_seq}",
                        name="search_knowledge_base",
                        args={"query": objective, "limit": 3},
                    )
                )
            reasoning = (
                f"Checking live telemetry for '{unknown_service}' and searching the internal "
                "knowledge base for matching documentation."
                if include_kb
                else f"Checking live telemetry for '{unknown_service}'."
            )
            input_tokens = max(16, len(objective.split()) * 4)
            output_tokens = 28 if include_kb else 22
            return ModelResponse(
                content="",
                reasoning=reasoning,
                tool_calls=unknown_tool_calls,
                usage=TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                ),
                raw_content=f"<reasoning>{reasoning}</reasoning>",
                model_name="mock-deterministic",
            )

        if (
            not tool_messages
            and target_service is None
            and "ask_user" in available_tools
            and _is_ambiguous_objective(objective)
        ):
            reasoning = (
                "The operator objective does not identify a specific service or scope; "
                "requesting clarification via ask_user before inspecting telemetry."
            )
            input_tokens = max(14, len(objective.split()) * 4)
            output_tokens = 24
            return ModelResponse(
                content="",
                reasoning=reasoning,
                tool_calls=[
                    ToolCallSpec(
                        id=f"mock_ask_user_service_{msg_seq}",
                        name="ask_user",
                        args={
                            "question": "Which service should I investigate or take action on?",
                            "context": (
                                f"Received ambiguous objective '{objective}' without a "
                                "specific service name."
                            ),
                            "suggested_options": [
                                "payments-api",
                                "checkout-service",
                                "api-gateway",
                            ],
                        },
                    )
                ],
                usage=TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                ),
                raw_content=f"<reasoning>{reasoning}</reasoning>",
                model_name="mock-deterministic",
            )

        if tool_messages:
            has_read_observations = any(
                msg.name in {"get_service_status", "search_knowledge_base"}
                for msg in tool_messages
            )
            clarified_service = self._extract_service_from_ask_user(tool_messages)
            if (
                not has_read_observations
                and "get_service_status" in available_tools
                and "search_knowledge_base" in available_tools
                and clarified_service is not None
            ):
                return self._build_diagnostic_tool_turn(
                    service_name=clarified_service,
                    reasoning=(
                        f"Operator clarified target service '{clarified_service}'; inspecting "
                        "live telemetry and consulting internal runbooks."
                    ),
                    msg_seq=msg_seq,
                    input_tokens=max(20, len(objective.split()) * 4 + 16),
                )

            has_incident_result = any(msg.name == "create_incident" for msg in tool_messages)
            if (
                not has_incident_result
                and "create_incident" in available_tools
                and _wants_incident_escalation(objective)
            ):
                return self._propose_incident_from_observations(
                    objective=objective,
                    target_service=target_service or clarified_service,
                    tool_messages=tool_messages,
                    msg_seq=msg_seq,
                )

            return self._synthesize_tool_observations(objective, tool_messages)

        if (
            not tool_messages
            and target_service is None
            and "search_knowledge_base" in available_tools
            and _is_kb_lookup_objective(objective)
        ):
            reasoning = (
                "Searching the internal knowledge base for runbooks or policies matching the "
                "operator's question."
            )
            input_tokens = max(16, len(objective.split()) * 4)
            output_tokens = 24
            return ModelResponse(
                content="",
                reasoning=reasoning,
                tool_calls=[
                    ToolCallSpec(
                        id=f"mock_kb_query_{msg_seq}",
                        name="search_knowledge_base",
                        args={"query": objective, "limit": 3},
                    )
                ],
                usage=TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                ),
                raw_content=f"<reasoning>{reasoning}</reasoning>",
                model_name="mock-deterministic",
            )

        if (
            target_service is None
            and "create_incident" in available_tools
            and _wants_incident_escalation(objective)
        ):
            reasoning = (
                "Operator explicitly requested incident escalation; proposing create_incident "
                "for human approval."
            )
            return ModelResponse(
                content="",
                reasoning=reasoning,
                tool_calls=[
                    ToolCallSpec(
                        id=f"mock_inc_generic_{msg_seq}",
                        name="create_incident",
                        args={
                            "title": f"Operational incident: {objective[:100]}",
                            "description": f"Escalated per operator request: {objective}",
                            "severity": "SEV2",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=20, output_tokens=30, total_tokens=50),
                raw_content=f"<reasoning>{reasoning}</reasoning>",
                model_name="mock-deterministic",
            )

        reasoning = f"Analyzed operator objective '{objective}' using deterministic mock reasoning."
        answer = f"Investigation complete for objective: {objective}"
        input_tokens = max(10, len(objective.split()) * 4)
        output_tokens = max(12, len(answer.split()) * 4)
        return ModelResponse(
            content=answer,
            reasoning=reasoning,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            raw_content=f"<reasoning>{reasoning}</reasoning>\n{answer}",
            model_name="mock-deterministic",
        )

    def _propose_incident_from_observations(
        self,
        *,
        objective: str,
        target_service: str | None,
        tool_messages: Sequence[ToolMessage],
        msg_seq: int,
    ) -> ModelResponse:
        service_name = target_service or "service"
        health_status = "degraded"
        latency = None
        error_rate = None
        for msg in tool_messages:
            try:
                payload = json.loads(str(msg.content))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("found") is True:
                service_name = str(payload.get("service_name") or service_name)
                health_status = str(payload.get("status") or health_status)
                latency = payload.get("latency_p95_ms")
                error_rate = payload.get("error_rate_pct")

        severity = (
            "SEV1"
            if health_status == "outage"
            else ("SEV2" if health_status == "degraded" else "SEV3")
        )
        telemetry = (
            f"Telemetry shows status={health_status}, p95_latency={latency}ms, "
            f"error_rate={error_rate}%."
            if latency is not None and error_rate is not None
            else f"Observed service status={health_status} for {service_name}."
        )
        reasoning = (
            f"Confirmed {service_name} is {health_status}; proposing {severity} incident "
            "via create_incident for human approval."
        )
        return ModelResponse(
            content="",
            reasoning=reasoning,
            tool_calls=[
                ToolCallSpec(
                    id=f"mock_inc_{service_name}_{msg_seq}",
                    name="create_incident",
                    args={
                        "title": f"{service_name} {health_status} incident",
                        "description": f"{telemetry} Objective: {objective}",
                        "severity": severity,
                    },
                )
            ],
            usage=TokenUsage(input_tokens=48, output_tokens=36, total_tokens=84),
            raw_content=f"<reasoning>{reasoning}</reasoning>",
            model_name="mock-deterministic",
        )

    def _extract_service_from_ask_user(
        self,
        tool_messages: Sequence[ToolMessage],
    ) -> str | None:
        for msg in reversed(tool_messages):
            if msg.name != "ask_user":
                continue
            try:
                payload = json.loads(str(msg.content))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("answer"), str):
                detected = _detect_service_name(payload["answer"])
                if detected is not None:
                    return detected
        return None

    def _synthesize_tool_observations(
        self,
        objective: str,
        tool_messages: Sequence[ToolMessage],
    ) -> ModelResponse:
        status_summary: str | None = None
        runbook_summary: str | None = None
        error_summaries: list[str] = []
        incident_summary: str | None = None
        clarification_summary: str | None = None

        for msg in tool_messages:
            try:
                payload = json.loads(str(msg.content))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("status") == "REJECTED" and payload.get("approved") is False:
                reason = payload.get("reason") or "rejected by reviewer"
                incident_summary = (
                    f"Incident creation was rejected by human reviewer ({reason}); "
                    "no incident was created."
                )
                continue
            if payload.get("ok") is False:
                raw_err = payload.get("error")
                err: dict[str, Any] = raw_err if isinstance(raw_err, dict) else {}
                tool_name = str(payload.get("tool_name") or msg.name or "tool")
                err_code = str(err.get("code") or "TOOL_ERROR")
                err_msg = str(err.get("message") or "Tool execution failed")
                error_summaries.append(f"Tool '{tool_name}' failed ({err_code}): {err_msg}.")
                continue
            if "incident_id" in payload and "severity" in payload:
                incident_summary = (
                    f"Created {payload['severity']} incident {payload['incident_id']} "
                    f"('{payload.get('title', '')}')."
                )
            elif "found" in payload and "service_name" in payload:
                if payload["found"]:
                    status_summary = (
                        f"{payload['service_name']} is currently {payload['status']} "
                        f"(p95 latency: {payload['latency_p95_ms']}ms, "
                        f"error rate: {payload['error_rate_pct']}%)."
                    )
                else:
                    status_summary = str(payload.get("error") or "Service not found.")
            elif "hits" in payload and isinstance(payload["hits"], list):
                if payload["hits"]:
                    top = payload["hits"][0]
                    if isinstance(top, dict) and top.get("title"):
                        category = str(top.get("category") or "runbook")
                        label = "Relevant policy" if category == "policy" else "Relevant runbook"
                        runbook_summary = f"{label}: '{top['title']}'."
                else:
                    searched_query = str(payload.get("query") or objective)
                    runbook_summary = (
                        "No matching documentation was found in the internal knowledge base "
                        f"for '{searched_query}'."
                    )
            elif "question" in payload and "answer" in payload:
                clarification_summary = f"Clarified scope: {payload['answer']}."

        parts = [
            part
            for part in (status_summary, runbook_summary, incident_summary, *error_summaries)
            if part
        ]
        if not parts and clarification_summary:
            parts.append(clarification_summary)
        answer = (
            " ".join(parts)
            if parts
            else f"Completed tool-assisted investigation for objective: {objective}"
        )
        reasoning = (
            f"Synthesized {len(tool_messages)} validated tool observation(s) "
            f"for objective '{objective}'."
        )
        input_tokens = max(24, len(objective.split()) * 4 + len(tool_messages) * 20)
        output_tokens = max(16, len(answer.split()) * 4)
        return ModelResponse(
            content=answer,
            reasoning=reasoning,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            raw_content=f"<reasoning>{reasoning}</reasoning>\n{answer}",
            model_name="mock-deterministic",
        )
