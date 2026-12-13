"""FAISS IndexFlatIP vector database with synchronized metadata persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from src.preprocessing import Document

logger = logging.getLogger("rag_chatbot.vector_store")


class VectorStoreError(RuntimeError):
    """Raised when building, querying, saving, or loading the FAISS index fails."""


class FAISSVectorStore:
    """Wrapper around FAISS IndexFlatIP storing normalized embeddings and Documents."""

    INDEX_FILENAME = "dataset.index"
    METADATA_FILENAME = "metadata.json"

    def __init__(self) -> None:
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[Document] = []
        self.dimension: int = 0
        self.dataset_signature: str = ""
        self.embedding_model: str = ""

    @property
    def size(self) -> int:
        return len(self.documents)

    def build(
        self,
        embeddings: np.ndarray,
        documents: Sequence[Document],
        dataset_signature: str = "",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        """Build a fresh FAISS IndexFlatIP index synchronized with document metadata."""
        if not documents:
            raise VectorStoreError("Cannot build vector store with zero documents.")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise VectorStoreError(f"Expected 2D embedding matrix, got shape {vectors.shape}.")
        if vectors.shape[0] != len(documents):
            raise VectorStoreError(
                f"Embedding count ({vectors.shape[0]}) does not match document count ({len(documents)})."
            )

        # Ensure unit L2 norm and C-contiguous memory layout for FAISS inner-product search
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        vectors = np.ascontiguousarray(vectors / norms, dtype=np.float32)

        dim = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self.index = index
        self.documents = list(documents)
        self.dimension = dim
        self.dataset_signature = dataset_signature
        self.embedding_model = embedding_model

        logger.info(
            "Built FAISS IndexFlatIP: %d vectors, dimension=%d",
            self.index.ntotal,
            self.dimension,
        )

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[tuple[Document, float]]:
        """Return top-k (Document, cosine_similarity_score) pairs sorted descending."""
        if self.index is None or self.index.ntotal == 0:
            raise VectorStoreError("FAISS index is empty or not initialized.")

        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query dimension ({q.shape[1]}) does not match index dimension ({self.dimension})."
            )

        norm = np.linalg.norm(q, axis=1, keepdims=True)
        norm = np.where(norm == 0.0, 1.0, norm)
        q = np.ascontiguousarray(q / norm, dtype=np.float32)

        k = min(max(1, top_k), self.index.ntotal)
        scores, indices = self.index.search(q, k)

        results: list[tuple[Document, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            clamped_score = float(max(-1.0, min(1.0, score)))
            results.append((self.documents[int(idx)], clamped_score))
        return results

    def save(self, directory: Path | str) -> None:
        """Persist FAISS index and synchronized document metadata to disk."""
        if self.index is None:
            raise VectorStoreError("No FAISS index available to save.")

        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / self.INDEX_FILENAME
        meta_path = target_dir / self.METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))
        payload = {
            "dataset_signature": self.dataset_signature,
            "embedding_model": self.embedding_model,
            "dimension": self.dimension,
            "count": len(self.documents),
            "documents": [asdict(doc) for doc in self.documents],
        }
        meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved FAISS index and metadata to %s", target_dir)

    @classmethod
    def load(
        cls,
        directory: Path | str,
        expected_signature: str | None = None,
        expected_embedding_model: str | None = None,
    ) -> FAISSVectorStore | None:
        """Load a persisted FAISS index if it exists and matches the expected signature."""
        target_dir = Path(directory)
        index_path = target_dir / cls.INDEX_FILENAME
        meta_path = target_dir / cls.METADATA_FILENAME

        if not index_path.exists() or not meta_path.exists():
            return None

        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if expected_signature and payload.get("dataset_signature") != expected_signature:
                logger.info("Cached FAISS index signature mismatch; rebuild required.")
                return None
            if (
                expected_embedding_model
                and payload.get("embedding_model") != expected_embedding_model
            ):
                logger.info("Cached FAISS embedding model mismatch; rebuild required.")
                return None

            index = faiss.read_index(str(index_path))
            docs = [Document(**item) for item in payload.get("documents", [])]
            if index.ntotal != len(docs) or index.ntotal == 0:
                logger.warning("Persisted FAISS index and metadata are out of sync; ignoring cache.")
                return None

            store = cls()
            store.index = index
            store.documents = docs
            store.dimension = int(payload.get("dimension", index.d))
            store.dataset_signature = str(payload.get("dataset_signature", ""))
            store.embedding_model = str(payload.get("embedding_model", ""))
            logger.info("Loaded cached FAISS index (%d vectors) from %s", index.ntotal, target_dir)
            return store
        except Exception as exc:
            logger.warning("Failed to load cached FAISS index from %s: %s", target_dir, exc)
            return None
