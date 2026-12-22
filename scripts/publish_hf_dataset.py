#!/usr/bin/env python3
"""Standalone one-command utility to publish the bundled ops dataset to HuggingFace Hub.

Usage:
    HF_TOKEN=hf_xxx HF_DATASET_REPO=<org-or-user>/ops-assistant-mock-dataset \
        uv run python scripts/publish_hf_dataset.py
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from ops_harness.dataset.loader import DATASET_FILES, DEFAULT_DATASET_DIR, load_dataset


class HfDatasetApiProtocol(Protocol):
    """Minimal subset of huggingface_hub.HfApi used for publishing dataset folders."""

    def create_repo(
        self,
        *,
        repo_id: str,
        token: str | None = None,
        private: bool = False,
        repo_type: str = "dataset",
        exist_ok: bool = True,
    ) -> Any: ...

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str,
        repo_type: str = "dataset",
        token: str | None = None,
        commit_message: str | None = None,
    ) -> Any: ...


def validate_dataset_folder(dataset_dir: Path) -> None:
    """Ensure all dataset splits and the HuggingFace Dataset Card exist and parse cleanly."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    card_path = dataset_dir / "README.md"
    if not card_path.is_file():
        raise FileNotFoundError(f"Missing HuggingFace Dataset Card: {card_path}")

    for filename in DATASET_FILES.values():
        split_path = dataset_dir / filename
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing dataset split file: {split_path}")

    # Strictly validate every JSONL row against Pydantic schemas before uploading
    load_dataset(local_dataset_dir=dataset_dir)


def publish_dataset(
    *,
    repo_id: str,
    token: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    private: bool = False,
    commit_message: str = "Upload Operations Assistant Agent Harness mock dataset",
    api: HfDatasetApiProtocol | None = None,
) -> str:
    """Validate and upload the bundled dataset folder to HuggingFace Hub."""
    clean_repo = repo_id.strip()
    clean_token = token.strip()
    if not clean_repo:
        raise ValueError("Missing target HuggingFace repo_id (pass --repo-id or HF_DATASET_REPO).")
    if not clean_token:
        raise ValueError("Missing HuggingFace HF_TOKEN (pass --token or set HF_TOKEN).")

    validate_dataset_folder(dataset_dir)

    client: Any
    if api is not None:
        client = api
    else:
        from huggingface_hub import HfApi

        client = HfApi(token=clean_token)

    repo_url = client.create_repo(
        repo_id=clean_repo,
        token=clean_token,
        private=private,
        repo_type="dataset",
        exist_ok=True,
    )
    client.upload_folder(
        repo_id=clean_repo,
        folder_path=str(dataset_dir),
        repo_type="dataset",
        token=clean_token,
        commit_message=commit_message,
    )
    return str(repo_url)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish the bundled ops-harness mock dataset to HuggingFace Hub.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target HuggingFace dataset repo ID (defaults to HF_DATASET_REPO env var).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HuggingFace write token (defaults to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to the local dataset directory containing README.md and *.jsonl files.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HuggingFace dataset repository as private.",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload Operations Assistant Agent Harness mock dataset",
        help="Commit message for the HuggingFace dataset upload.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = _build_parser().parse_args(argv)
    repo_id = args.repo_id or os.getenv("HF_DATASET_REPO", "")
    token = args.token or os.getenv("HF_TOKEN", "")
    try:
        url = publish_dataset(
            repo_id=repo_id,
            token=token,
            dataset_dir=args.dataset_dir,
            private=args.private,
            commit_message=args.commit_message,
        )
    except Exception as exc:
        print(f"Error publishing dataset: {exc}", file=sys.stderr)
        return 1

    print(f"Successfully published dataset to {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
