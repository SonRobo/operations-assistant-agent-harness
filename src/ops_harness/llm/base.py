"""ModelAdapter protocol, typed response contract, and reasoning parser."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

_TAG_PATTERN = re.compile(
    r"<(?P<tag>analysis|reasoning|thought)>(?P<body>.*?)</(?P=tag)>",
    flags=re.IGNORECASE | re.DOTALL,
)


class TokenUsage(BaseModel):
    """Normalized token counts emitted by any ModelAdapter."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


class ToolCallSpec(BaseModel):
    """Normalized tool call requested by a model turn."""

    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    """Structured response returned by ModelAdapter.ainvoke."""

    content: str = ""
    reasoning: str | None = None
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    raw_content: str | None = None
    model_name: str | None = None
    stop_reason: str | None = None
    stop_details: dict[str, Any] | None = None
    malformed: bool = False
    malformed_reason: str | None = None


def extract_reasoning_and_answer(raw_text: str) -> tuple[str | None, str]:
    """Extract structured reasoning and clean answer text from inline model output."""
    text = raw_text.strip()
    if not text:
        return None, ""

    match = _TAG_PATTERN.search(text)
    if match:
        reasoning = match.group("body").strip()
        remainder = _TAG_PATTERN.sub("", text).strip()
        return reasoning or None, remainder

    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "reasoning" in parsed and "answer" in parsed:
            reasoning_val = str(parsed["reasoning"]).strip() or None
            answer_val = str(parsed["answer"]).strip()
            return reasoning_val, answer_val

    return None, text


@dataclass(frozen=True)
class ContextWindowTrimResult:
    """Sliding-window prompt slice sent to the LLM while checkpoints keep full history."""

    messages: list[BaseMessage]
    dropped_count: int
    estimated_tokens: int

    @property
    def trimmed(self) -> bool:
        return self.dropped_count > 0


def estimate_message_tokens(message: BaseMessage) -> int:
    """Estimate token count deterministically (~4 chars/token + message framing overhead)."""
    content = message.content
    char_count = (
        len(content) if isinstance(content, str) else len(json.dumps(content, default=str))
    )
    if isinstance(message, AIMessage) and message.tool_calls:
        char_count += len(json.dumps(message.tool_calls, default=str))
    if getattr(message, "name", None):
        char_count += len(str(message.name))
    return max(1, math.ceil(char_count / 4)) + 4


def _group_atomic_blocks(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """Keep each AIMessage(tool_calls) paired atomically with its following ToolMessages."""
    blocks: list[list[BaseMessage]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            block: list[BaseMessage] = [msg]
            idx += 1
            while idx < total and isinstance(messages[idx], ToolMessage):
                block.append(messages[idx])
                idx += 1
            blocks.append(block)
        else:
            blocks.append([msg])
            idx += 1
    return blocks


def _partition_conversation_turns(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """Split non-system messages into complete turns anchored at each HumanMessage."""
    turns: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) and current:
            turns.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        turns.append(current)
    return turns


def trim_messages_to_token_budget(
    messages: Sequence[BaseMessage],
    max_tokens: int,
) -> ContextWindowTrimResult:
    """Keep leading SystemMessages plus the latest complete turns fitting within max_tokens.

    Preserves Anthropic/LangGraph tool-protocol invariants:
    - Leading SystemMessages are always retained.
    - The kept conversation always starts on a HumanMessage boundary when one exists.
    - Every AIMessage with tool_calls stays atomically paired with its ToolMessages.
    """
    msg_list = list(messages)
    if not msg_list:
        return ContextWindowTrimResult(messages=[], dropped_count=0, estimated_tokens=0)

    split_idx = 0
    while split_idx < len(msg_list) and isinstance(msg_list[split_idx], SystemMessage):
        split_idx += 1
    system_msgs = msg_list[:split_idx]
    conv_msgs = msg_list[split_idx:]

    system_tokens = sum(estimate_message_tokens(m) for m in system_msgs)
    if not conv_msgs:
        return ContextWindowTrimResult(
            messages=system_msgs,
            dropped_count=0,
            estimated_tokens=system_tokens,
        )

    remaining_budget = max(0, max_tokens - system_tokens)
    turns = _partition_conversation_turns(conv_msgs)

    kept_turns_rev: list[list[BaseMessage]] = []
    used_tokens = 0
    for turn in reversed(turns):
        turn_tokens = sum(estimate_message_tokens(m) for m in turn)
        if used_tokens + turn_tokens <= remaining_budget:
            kept_turns_rev.append(turn)
            used_tokens += turn_tokens
        else:
            break

    if kept_turns_rev:
        kept_turns_rev.reverse()
        kept_conv = [m for turn in kept_turns_rev for m in turn]
    else:
        # Even the single latest turn exceeds the budget: anchor on its HumanMessage
        # and keep the newest complete atomic tool/assistant blocks that fit.
        latest_turn = turns[-1]
        if isinstance(latest_turn[0], HumanMessage):
            anchor = latest_turn[0]
            tail_budget = max(0, remaining_budget - estimate_message_tokens(anchor))
            blocks = _group_atomic_blocks(latest_turn[1:])
            kept_blocks_rev: list[list[BaseMessage]] = []
            tail_used = 0
            for block in reversed(blocks):
                block_tokens = sum(estimate_message_tokens(m) for m in block)
                if not kept_blocks_rev or tail_used + block_tokens <= tail_budget:
                    kept_blocks_rev.append(block)
                    tail_used += block_tokens
                else:
                    break
            kept_blocks_rev.reverse()
            kept_conv = [anchor, *(m for block in kept_blocks_rev for m in block)]
        else:
            blocks = _group_atomic_blocks(latest_turn)
            kept_conv = list(blocks[-1])

    final_messages = [*system_msgs, *kept_conv]
    final_tokens = sum(estimate_message_tokens(m) for m in final_messages)
    return ContextWindowTrimResult(
        messages=final_messages,
        dropped_count=len(msg_list) - len(final_messages),
        estimated_tokens=final_tokens,
    )


class ModelAdapter(Protocol):
    """Unified async interface implemented by mock and live LLM adapters."""

    @property
    def provider_name(self) -> str: ...

    async def ainvoke(
        self,
        messages: Sequence[BaseMessage],
        *,
        tools: Sequence[Any] = (),
        callbacks: Sequence[Any] = (),
        timeout_seconds: float | None = None,
    ) -> ModelResponse: ...
