"""Application settings loaded from environment variables."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Canonical configuration for API and Worker processes."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App & Storage
    storage_backend: Literal["mongo", "memory"] = "mongo"
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "ops_harness"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173"
    )

    # Worker
    worker_poll_interval_seconds: float = Field(default=0.5, gt=0)
    worker_lease_seconds: int = Field(default=60, gt=0)
    worker_heartbeat_seconds: float = Field(default=15.0, gt=0)

    # Guardrails & Hard Caps
    default_max_steps: int = Field(default=12, gt=0)
    hard_max_steps: int = Field(default=30, gt=0)
    default_max_duration_seconds: float = Field(default=120.0, gt=0)
    hard_max_duration_seconds: float = Field(default=300.0, gt=0)
    default_tool_timeout_seconds: float = Field(default=10.0, gt=0)
    hard_tool_timeout_seconds: float = Field(default=30.0, gt=0)
    tool_max_retries: int = Field(default=2, ge=0)
    tool_retry_base_delay_seconds: float = Field(default=0.25, ge=0)
    max_malformed_retries: int = Field(default=2, ge=0)
    doom_loop_threshold: int = Field(default=3, ge=2)
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_retry_base_delay_seconds: float = Field(default=0.5, ge=0)
    max_context_tokens: int = Field(default=16000, ge=256)

    # LLM Provider
    llm_provider: Literal["mock", "anthropic_vertex", "openai"] = "mock"
    anthropic_model: str = "claude-sonnet-4-5@20250929"
    anthropic_vertex_project_id: str | None = None
    cloud_ml_region: str = "global"
    anthropic_vertex_base_url: str | None = None
    anthropic_auth_token: str | None = Field(default=None, repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None

    # Opik Observability
    opik_enabled: bool = False
    opik_api_key: str | None = Field(default=None, repr=False)
    opik_workspace: str | None = None
    opik_project_name: str = "ops-assistant-harness"
    opik_url_override: str | None = None

    # Dataset Seeding & Publishing
    hf_dataset_repo: str | None = None
    hf_token: str | None = Field(default=None, repr=False)
    seed_on_startup: bool = True

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a deduplicated list."""
        origins: list[str] = []
        for raw in self.api_cors_origins.split(","):
            cleaned = raw.strip()
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins
