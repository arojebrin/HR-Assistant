from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import AppConfig
from src.models import CandidateDocument


class ResumeVectorStore:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.embeddings = OllamaEmbeddings(
            model=config.embedding_model
        )

    def index(self, candidates: list[CandidateDocument]) -> Chroma:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        documents: list[Document] = []

        for candidate in candidates:
            chunks = splitter.split_text(candidate.raw_text)

            for chunk_number, chunk in enumerate(chunks, start=1):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "candidate": candidate.name,
                            "file_name": candidate.file_name,
                            "chunk": chunk_number,
                        },
                    )
                )

        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.config.chroma_dir),
            collection_name=self.config.collection_name,
        )

        return vector_store

    def retrieve_candidate_context(
        self,
        vector_store: Chroma,
        candidate: CandidateDocument,
        query: str,
    ) -> str:

        retriever = vector_store.as_retriever(
            search_kwargs={
                "k": self.config.retrieval_k,
                "filter": {
                    "file_name": candidate.file_name
                },
            }
        )

        documents = retriever.invoke(query)

        return "\n\n".join(
            document.page_content
            for document in documents
        )