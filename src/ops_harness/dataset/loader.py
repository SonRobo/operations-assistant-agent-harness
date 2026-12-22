"""Dataset loader supporting HuggingFace Hub with seamless offline local fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ops_harness.domain.enums import Severity
from ops_harness.domain.models import KnowledgeBaseDoc, ServiceStatusRecord, clean_optional_str

logger = logging.getLogger(__name__)

DATASET_FILES: dict[str, str] = {
    "knowledge_base": "knowledge_base.jsonl",
    "services": "services.jsonl",
    "eval_scenarios": "eval_scenarios.jsonl",
}


def _resolve_default_dataset_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[3] / "dataset"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "dataset"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return repo_candidate


DEFAULT_DATASET_DIR: Path = _resolve_default_dataset_dir()


class HFDownloader(Protocol):
    """Boundary callable compatible with huggingface_hub.hf_hub_download."""

    def __call__(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        token: str | None = None,
    ) -> str: ...


class EvalScenario(BaseModel):
    """Structured evaluation scenario record from eval_scenarios.jsonl."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(min_length=1)
    category: Literal[
        "diagnostics",
        "incident_escalation",
        "clarification",
        "fault_handling",
        "limits",
    ]
    objective: str = Field(min_length=1)
    expected_tools: list[str] = Field(default_factory=list)
    expected_outcome: str = Field(min_length=1)
    expected_severity: Severity | None = None
    debug_faults: dict[str, Any] | None = None
    config_override: dict[str, Any] | None = None
    notes: str = ""


class LoadedDataset(BaseModel):
    """Validated in-memory representation of all three operational dataset splits."""

    knowledge_base: list[KnowledgeBaseDoc]
    services: list[ServiceStatusRecord]
    eval_scenarios: list[EvalScenario]
    source: Literal["huggingface", "local"]
    repo_id: str | None = None


def _parse_jsonl[ModelT: BaseModel](path: Path, model_cls: type[ModelT]) -> list[ModelT]:
    items: list[ModelT] = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path.name} line {line_no}: {exc}") from exc
        items.append(model_cls.model_validate(payload))
    return items


def _default_hf_download(
    *,
    repo_id: str,
    filename: str,
    repo_type: str,
    token: str | None = None,
) -> str:
    from huggingface_hub import hf_hub_download

    return str(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            token=token,
        )
    )


def _load_from_paths(
    kb_path: Path,
    services_path: Path,
    scenarios_path: Path,
    *,
    source: Literal["huggingface", "local"],
    repo_id: str | None = None,
) -> LoadedDataset:
    return LoadedDataset(
        knowledge_base=_parse_jsonl(kb_path, KnowledgeBaseDoc),
        services=_parse_jsonl(services_path, ServiceStatusRecord),
        eval_scenarios=_parse_jsonl(scenarios_path, EvalScenario),
        source=source,
        repo_id=repo_id,
    )


def load_dataset(
    *,
    hf_dataset_repo: str | None = None,
    hf_token: str | None = None,
    local_dataset_dir: Path | None = None,
    hf_downloader: HFDownloader | None = None,
) -> LoadedDataset:
    """Load the multi-split ops dataset from HuggingFace Hub with automatic local fallback."""
    repo = clean_optional_str(hf_dataset_repo)
    token = clean_optional_str(hf_token)
    if repo is not None:
        downloader = hf_downloader or _default_hf_download
        try:
            kb_file = Path(
                downloader(
                    repo_id=repo,
                    filename=DATASET_FILES["knowledge_base"],
                    repo_type="dataset",
                    token=token,
                )
            )
            svc_file = Path(
                downloader(
                    repo_id=repo,
                    filename=DATASET_FILES["services"],
                    repo_type="dataset",
                    token=token,
                )
            )
            eval_file = Path(
                downloader(
                    repo_id=repo,
                    filename=DATASET_FILES["eval_scenarios"],
                    repo_type="dataset",
                    token=token,
                )
            )
            return _load_from_paths(
                kb_file,
                svc_file,
                eval_file,
                source="huggingface",
                repo_id=repo,
            )
        except Exception as exc:
            logger.warning(
                "Failed to load dataset from HuggingFace Hub; falling back to local bundled JSONL",
                extra={
                    "event": "dataset_hf_fallback",
                    "hf_dataset_repo": repo,
                    "error": str(exc),
                },
            )

    dataset_dir = local_dataset_dir or DEFAULT_DATASET_DIR
    return _load_from_paths(
        dataset_dir / DATASET_FILES["knowledge_base"],
        dataset_dir / DATASET_FILES["services"],
        dataset_dir / DATASET_FILES["eval_scenarios"],
        source="local",
        repo_id=None,
    )
