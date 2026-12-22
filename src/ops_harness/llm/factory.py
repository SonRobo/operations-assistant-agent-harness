"""Factory constructing the configured ModelAdapter."""

from __future__ import annotations

from ops_harness.config import Settings
from ops_harness.domain.errors import ConfigurationError
from ops_harness.llm.base import ModelAdapter
from ops_harness.llm.openai_compat import OpenAIModelAdapter
from ops_harness.llm.scripted import ScriptedModelAdapter
from ops_harness.llm.vertex import VertexAnthropicModelAdapter


def build_model_adapter(settings: Settings) -> ModelAdapter:
    """Instantiate the configured LLM provider adapter."""
    if settings.llm_provider == "mock":
        return ScriptedModelAdapter()
    if settings.llm_provider == "anthropic_vertex":
        return VertexAnthropicModelAdapter.from_settings(settings)
    if settings.llm_provider == "openai":
        return OpenAIModelAdapter.from_settings(settings)
    raise ConfigurationError(
        f"Unsupported or unconfigured LLM provider: '{settings.llm_provider}'"
    )
