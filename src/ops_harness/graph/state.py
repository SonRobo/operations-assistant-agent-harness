"""LangGraph state schema shared across all graph nodes."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentGraphState(TypedDict, total=False):
    """Serializable LangGraph state persisted via MemorySaver or MongoDBSaver."""

    messages: Annotated[list[BaseMessage], add_messages]
    run_id: str
    job_id: str
    thread_id: str
    step_count: int
    max_steps: int
    tool_timeout_seconds: float
    started_at: str
    deadline_at: str
    malformed_retry_count: int
    max_malformed_retries: int
    malformed_feedback: dict[str, Any] | None
    tool_call_history: list[str]
    pending_tool_calls: list[dict[str, Any]]
    turn_reasoning: str | None
    latest_reasoning: str | None
    final_response: str | None
    status: str
    error: dict[str, Any] | None
    usage: dict[str, Any]
    debug_faults: dict[str, Any]
