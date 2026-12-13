"""Sentence Transformer embedding generation and model caching."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("rag_chatbot.embeddings")

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


class EmbeddingError(RuntimeError):
    """Raised when loading the embedding model or encoding text fails."""


def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per model name."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        logger.info("Loading SentenceTransformer model: %s", model_name)
        model = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name] = model
        return model
    except Exception as exc:
        logger.exception("Failed to load embedding model '%s'", model_name)
        raise EmbeddingError(f"Could not load embedding model '{model_name}': {exc}") from exc


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize vectors to unit L2 norm in float32 for cosine similarity via inner product."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class EmbeddingService:
    """Generates normalized vector embeddings for documents and user queries."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = get_embedding_model(model_name)

    @property
    def dimension(self) -> int:
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingError("Embedding dimension could not be determined.")
        return int(dim)

    def embed_documents(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        """Generate normalized float32 embeddings for a list of document strings."""
        if not texts:
            raise EmbeddingError("Cannot generate embeddings for an empty document list.")

        cleaned = [str(t).strip() for t in texts]
        try:
            vectors = self._model.encode(
                cleaned,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return _l2_normalize(vectors)
        except Exception as exc:
            logger.exception("Document embedding generation failed")
            raise EmbeddingError(f"Failed to embed dataset documents: {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding of shape (1, dim) for a user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Query text cannot be empty.")

        try:
            vector = self._model.encode(
                [cleaned],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return _l2_normalize(vector)
        except Exception as exc:
            logger.exception("Query embedding generation failed")
            raise EmbeddingError(f"Failed to embed query: {exc}") from exc
