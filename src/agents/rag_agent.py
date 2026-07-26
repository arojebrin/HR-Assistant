from __future__ import annotations

from langchain_chroma import Chroma

from src.config import AppConfig
from src.models import CandidateDocument
from src.vector_store import ResumeVectorStore


class RAGAgent:

    def __init__(self, config: AppConfig):

        self.vector_store = ResumeVectorStore(config)

    def build_index(
        self,
        candidates: list[CandidateDocument],
    ) -> Chroma:

        return self.vector_store.index(candidates)

    def retrieve_context(
        self,
        store: Chroma,
        candidate: CandidateDocument,
        query: str,
    ) -> str:

        return self.vector_store.retrieve_candidate_context(
            store,
            candidate,
            query,
        )