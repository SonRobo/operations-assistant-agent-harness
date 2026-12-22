"""Internal ask_user tool schema and registry registration for operator clarification."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ops_harness.domain.errors import ErrorCode, HarnessError
from ops_harness.domain.models import clean_optional_str
from ops_harness.tools.registry import (
    ToolCategory,
    ToolExecutionContext,
    ToolRegistry,
    ToolSpec,
)

ASK_USER_TOOL_NAME = "ask_user"


class AskUserInput(BaseModel):
    """Strict Pydantic v2 input schema for the internal ask_user clarification tool."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000,
        description="Clear, concise clarifying question to present to the operator.",
    )
    context: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional context explaining why clarification is needed before proceeding.",
    )
    suggested_options: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Optional list of concrete suggested answers or service names to choose from.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty or whitespace")
        return stripped

    @field_validator("context")
    @classmethod
    def normalize_context(cls, value: str | None) -> str | None:
        return clean_optional_str(value)

    @field_validator("suggested_options")
    @classmethod
    def validate_suggested_options(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("suggested_options items must not be empty or whitespace")
            cleaned.append(stripped)
        return cleaned


class AskUserOutput(BaseModel):
    """Strict Pydantic v2 output schema returned to the LLM after operator reply."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    context: str | None = None
    suggested_options: list[str] = Field(default_factory=list)

    @field_validator("answer")
    @classmethod
    def answer_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("answer must not be empty or whitespace")
        return stripped


async def _ask_user_direct_execution_guard(
    _args: AskUserInput,
    _context: ToolExecutionContext,
) -> AskUserOutput:
    raise HarnessError(
        ErrorCode.INVALID_STATE_TRANSITION,
        "ask_user must be executed via the ask_user_gate interrupt node",
    )


def register_ask_user_tool(registry: ToolRegistry, *, replace: bool = False) -> ToolRegistry:
    """Register the internal ask_user tool spec in ToolRegistry (idempotent when replace=False)."""
    if not replace and registry.has(ASK_USER_TOOL_NAME):
        return registry
    registry.register(
        ToolSpec(
            name=ASK_USER_TOOL_NAME,
            description=(
                "Ask the operator a clarifying question when an operational objective is "
                "ambiguous or missing critical details (such as target service, environment, "
                "or scope). Pauses execution in WAITING_INPUT until the operator replies."
            ),
            input_model=AskUserInput,
            output_model=AskUserOutput,
            handler=_ask_user_direct_execution_guard,
            category=ToolCategory.HUMAN_INPUT,
            retryable=False,
            requires_approval=False,
        ),
        replace=replace,
    )
    return registry
