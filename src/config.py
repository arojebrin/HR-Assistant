from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    llm_model: str = "llama3.2:latest"
    embedding_model: str = "all-minilm:22m"
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_k: int = 4
    chroma_dir: Path = Path(".chroma")
    collection_name: str = "candidate_resumes"
