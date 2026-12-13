"""Semantic retrieval and similarity threshold validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.embeddings import EmbeddingService
from src.preprocessing import Document
from src.vector_store import FAISSVectorStore

logger = logging.getLogger("rag_chatbot.retriever")


@dataclass
class RetrievedSource:
    """A retrieved document along with its cosine similarity score."""

    doc_id: str
    source_id: str
    text: str
    score: float
    question: str = ""
    answer: str = ""
    category: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_document(cls, doc: Document, score: float) -> RetrievedSource:
        return cls(
            doc_id=doc.doc_id,
            source_id=doc.source_id,
            text=doc.text,
            score=score,
            question=doc.question,
            answer=doc.answer,
            category=doc.category,
            metadata=dict(doc.metadata),
        )


@dataclass
class RetrievalResult:
    """Result of semantic retrieval with threshold filtering diagnostics."""

    query: str
    matches: list[RetrievedSource]
    all_candidates: list[RetrievedSource]
    max_score: float
    threshold: float
    top_k: int

    @property
    def has_relevant_context(self) -> bool:
        return len(self.matches) > 0


class SemanticRetriever:
    """Retrieves top-k semantically similar dataset documents above a threshold."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FAISSVectorStore,
        top_k: int = 3,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = max(1, top_k)
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Embed the user query, search FAISS, and apply similarity threshold validation."""
        cleaned_query = (query or "").strip()
        k = max(1, top_k if top_k is not None else self.top_k)
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        if not cleaned_query:
            return RetrievalResult(
                query=cleaned_query,
                matches=[],
                all_candidates=[],
                max_score=0.0,
                threshold=threshold,
                top_k=k,
            )

        query_vec = self.embedding_service.embed_query(cleaned_query)
        raw_results = self.vector_store.search(query_vec, top_k=k)

        candidates = [
            RetrievedSource.from_document(doc, score) for doc, score in raw_results
        ]
        max_score = max((c.score for c in candidates), default=0.0)
        matches = [c for c in candidates if c.score >= threshold]

        logger.info(
            "Retrieval for '%s': top_k=%d, max_score=%.4f, threshold=%.2f, accepted=%d/%d",
            cleaned_query[:80],
            k,
            max_score,
            threshold,
            len(matches),
            len(candidates),
        )

        return RetrievalResult(
            query=cleaned_query,
            matches=matches,
            all_candidates=candidates,
            max_score=max_score,
            threshold=threshold,
            top_k=k,
        )
