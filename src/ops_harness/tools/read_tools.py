"""Read-only operational tools: search_knowledge_base and get_service_status."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ops_harness.domain.models import truncate_at_word_boundary
from ops_harness.storage.protocol import StorageBundle
from ops_harness.tools.registry import (
    ToolCategory,
    ToolExecutionContext,
    ToolRegistry,
    ToolSpec,
)

ServiceHealthState = Literal["healthy", "degraded", "outage", "maintenance", "not_found"]


class SearchKnowledgeBaseInput(BaseModel):
    """Validated input schema for search_knowledge_base."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Search keywords or phrase for internal runbooks, architecture notes, "
            "or SEV1-SEV4 severity policies."
        ),
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of ranked knowledge base documents to return.",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace")
        return stripped

    @field_validator("limit", mode="before")
    @classmethod
    def reject_bool_limit(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("limit must be an integer, not a boolean")
        return value


class KnowledgeBaseHit(BaseModel):
    """Single ranked knowledge base document hit."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    service: str | None = None
    category: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    snippet: str = Field(min_length=1)
    content: str = Field(min_length=1)
    relevance_score: float = Field(gt=0)
    updated_at: datetime


class SearchKnowledgeBaseOutput(BaseModel):
    """Validated output schema for search_knowledge_base."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    total_hits: int = Field(ge=0)
    hits: list[KnowledgeBaseHit] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_hit_count(self) -> SearchKnowledgeBaseOutput:
        if self.total_hits != len(self.hits):
            raise ValueError("total_hits must match len(hits)")
        return self


class GetServiceStatusInput(BaseModel):
    """Validated input schema for get_service_status."""

    model_config = ConfigDict(extra="forbid")

    service_name: str = Field(
        min_length=1,
        max_length=120,
        description=(
            "Exact microservice name to inspect (e.g., 'payments-api', 'checkout-service')."
        ),
    )

    @field_validator("service_name")
    @classmethod
    def service_name_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("service_name must not be empty or whitespace")
        return stripped


class DeploymentSummary(BaseModel):
    """Recent release deployment record attached to a service status snapshot."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    deployed_at: str = Field(min_length=1)
    deployed_by: str = Field(min_length=1)
    summary: str = Field(min_length=1)


class GetServiceStatusOutput(BaseModel):
    """Validated output schema for get_service_status (both found and not_found responses)."""

    model_config = ConfigDict(extra="forbid")

    found: bool
    service_name: str = Field(min_length=1)
    status: ServiceHealthState
    owner_team: str | None = None
    latency_p95_ms: float | None = Field(default=None, ge=0)
    error_rate_pct: float | None = Field(default=None, ge=0, le=100)
    uptime_24h_pct: float | None = Field(default=None, ge=0, le=100)
    dependencies: list[str] = Field(default_factory=list)
    recent_deployments: list[DeploymentSummary] = Field(default_factory=list)
    notes: str = ""
    updated_at: datetime | None = None
    error: str | None = None
    available_services: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_found_invariants(self) -> GetServiceStatusOutput:
        if self.found:
            if self.status == "not_found":
                raise ValueError("status cannot be 'not_found' when found=True")
            if (
                self.owner_team is None
                or self.latency_p95_ms is None
                or self.error_rate_pct is None
                or self.uptime_24h_pct is None
                or self.updated_at is None
            ):
                raise ValueError("Telemetry fields are required when found=True")
        else:
            if self.status != "not_found":
                raise ValueError("status must be 'not_found' when found=False")
            if not self.error:
                raise ValueError("error message is required when found=False")
        return self


def register_read_tools(registry: ToolRegistry, storage: StorageBundle) -> ToolRegistry:
    """Register search_knowledge_base and get_service_status backed by storage."""

    async def _search_knowledge_base(
        args: SearchKnowledgeBaseInput,
        _context: ToolExecutionContext,
    ) -> dict[str, object]:
        matches = await storage.search_knowledge_base(args.query, limit=args.limit)
        hits = [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "service": doc.service,
                "category": doc.category,
                "tags": list(doc.tags),
                "snippet": truncate_at_word_boundary(doc.content, 240),
                "content": doc.content,
                "relevance_score": round(float(score), 4),
                "updated_at": doc.updated_at,
            }
            for doc, score in matches
        ]
        return {
            "query": args.query,
            "total_hits": len(hits),
            "hits": hits,
        }

    async def _get_service_status(
        args: GetServiceStatusInput,
        _context: ToolExecutionContext,
    ) -> dict[str, object]:
        record = await storage.get_service(args.service_name)
        if record is None:
            catalog = await storage.list_services()
            return {
                "found": False,
                "service_name": args.service_name,
                "status": "not_found",
                "error": (
                    f"Service '{args.service_name}' was not found in the operational "
                    "service catalog."
                ),
                "available_services": [svc.service_name for svc in catalog],
            }

        return {
            "found": True,
            "service_name": record.service_name,
            "status": record.status,
            "owner_team": record.owner_team,
            "latency_p95_ms": record.latency_p95_ms,
            "error_rate_pct": record.error_rate_pct,
            "uptime_24h_pct": record.uptime_24h_pct,
            "dependencies": list(record.dependencies),
            "recent_deployments": list(record.recent_deployments),
            "notes": record.notes,
            "updated_at": record.updated_at,
        }

    registry.register(
        ToolSpec(
            name="search_knowledge_base",
            description=(
                "Search internal operations runbooks, architecture notes, and SEV1-SEV4 "
                "severity policies by keyword query."
            ),
            input_model=SearchKnowledgeBaseInput,
            output_model=SearchKnowledgeBaseOutput,
            handler=_search_knowledge_base,
            category=ToolCategory.READ_ONLY,
            retryable=True,
            requires_approval=False,
        )
    )
    registry.register(
        ToolSpec(
            name="get_service_status",
            description=(
                "Fetch live service telemetry including health status, p95 latency, "
                "error rate, uptime, dependencies, and recent deployments. Note: datastore "
                "backends (such as '*-db') are not monitored as standalone catalog services."
            ),
            input_model=GetServiceStatusInput,
            output_model=GetServiceStatusOutput,
            handler=_get_service_status,
            category=ToolCategory.READ_ONLY,
            retryable=True,
            requires_approval=False,
        )
    )
    return registry


def build_default_tool_registry(storage: StorageBundle) -> ToolRegistry:
    """Create a ToolRegistry populated with the core operational read-only tools."""
    registry = ToolRegistry()
    return register_read_tools(registry, storage)
