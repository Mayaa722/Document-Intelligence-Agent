"""Load config.yaml into the objects the team code already accepts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from agent import AgentConfig
from pdf_processing import PipelineConfig

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AppConfig:
    agent: AgentConfig
    model: str
    ollama_url: str
    timeout_s: float
    chroma_dir: Path
    upload: PipelineConfig


def load_config(path: Path = ROOT / "config.yaml") -> AppConfig:
    """Read the yaml file. Non-empty environment variables win over the llm section."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    llm = data["llm"]
    return AppConfig(
        agent=AgentConfig(**data["agent"]),
        model=os.environ.get("QWEN_MODEL") or llm["model"],
        ollama_url=os.environ.get("OLLAMA_URL") or llm["url"],
        timeout_s=float(os.environ.get("LLM_TIMEOUT_S") or llm["timeout_s"]),
        chroma_dir=ROOT / data["storage"]["chroma_dir"],
        upload=PipelineConfig(**data["upload"]),
    )


def index_settings() -> dict:
    """Chunking and embedding settings, read from Manar's modules for display and logs."""
    # Imported here because these modules load chromadb and torch, which CI does not have.
    import prepare_chunks
    import retrieval

    return {
        "chunk_size": prepare_chunks.CHUNK_SIZE,
        "chunk_overlap": prepare_chunks.CHUNK_OVERLAP,
        "embedding_model": retrieval.EMBEDDING_MODEL,
        "embedding_revision": retrieval.MODEL_REVISION,
    }
