"""Tool registry, strict Pydantic I/O executor, fault injection, and operational tools."""

from ops_harness.tools.faults import (
    PermanentToolError,
    TransientToolError,
    invoke_with_faults,
)
from ops_harness.tools.incident_tool import (
    CREATE_INCIDENT_TOOL_NAME,
    CreateIncidentInput,
    CreateIncidentOutput,
    build_incident_idempotency_key,
    register_incident_tool,
)
from ops_harness.tools.read_tools import (
    DeploymentSummary,
    GetServiceStatusInput,
    GetServiceStatusOutput,
    KnowledgeBaseHit,
    SearchKnowledgeBaseInput,
    SearchKnowledgeBaseOutput,
    build_default_tool_registry,
    register_read_tools,
)
from ops_harness.tools.registry import (
    ToolCategory,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolExecutor,
    ToolHandler,
    ToolRegistry,
    ToolSpec,
)

__all__ = [
    "CREATE_INCIDENT_TOOL_NAME",
    "CreateIncidentInput",
    "CreateIncidentOutput",
    "DeploymentSummary",
    "GetServiceStatusInput",
    "GetServiceStatusOutput",
    "KnowledgeBaseHit",
    "PermanentToolError",
    "SearchKnowledgeBaseInput",
    "SearchKnowledgeBaseOutput",
    "ToolCategory",
    "ToolExecutionContext",
    "ToolExecutionResult",
    "ToolExecutor",
    "ToolHandler",
    "ToolRegistry",
    "ToolSpec",
    "TransientToolError",
    "build_default_tool_registry",
    "build_incident_idempotency_key",
    "invoke_with_faults",
    "register_incident_tool",
    "register_read_tools",
]
