"""End-to-end RAG chatbot orchestration and multi-layer hallucination prevention."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from src.config import AppConfig, FALLBACK_RESPONSE, load_config
from src.data_loader import DatasetLoadResult, load_dataset
from src.embeddings import EmbeddingService
from src.llm import GroqLLMClient, LLMError
from src.preprocessing import DatasetStats, PreprocessResult, preprocess_dataset
from src.retriever import RetrievalResult, RetrievedSource, SemanticRetriever
from src.vector_store import FAISSVectorStore

logger = logging.getLogger("rag_chatbot.chatbot")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "here", "how", "i",
    "if", "in", "into", "is", "it", "its", "may", "might", "more", "most", "must",
    "no", "not", "of", "on", "or", "our", "out", "provided", "dataset", "record",
    "records", "information", "found", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
}

_UNGROUNDED_MARKERS = (
    "as an ai",
    "as a language model",
    "from my general knowledge",
    "based on my training data",
    "outside the dataset",
)


@dataclass
class ChatResponse:
    """Structured response returned by RAGChatbot.ask()."""

    question: str
    answer: str
    is_fallback: bool
    sources: list[RetrievedSource] = field(default_factory=list)
    all_candidates: list[RetrievedSource] = field(default_factory=list)
    max_similarity: float = 0.0
    threshold_used: float = 0.35
    fallback_reason: str = ""


@dataclass
class IndexedDatasetInfo:
    """Metadata describing the currently indexed dataset in memory."""

    dataset_name: str
    file_format: str
    signature: str
    stats: DatasetStats
    embedding_model: str
    vector_count: int
    vector_dimension: int


def _tokenize_content(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens excluding common English stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def validate_grounded_answer(
    raw_answer: str,
    sources: list[RetrievedSource],
) -> tuple[str, bool, str]:
    """
    Layer C hallucination prevention: validate that the LLM output is non-empty,
    has supporting sources, and shares grounded lexical evidence with the context.

    Returns (final_answer, is_fallback, reason).
    """
    answer = (raw_answer or "").strip()
    if not answer:
        return FALLBACK_RESPONSE, True, "Empty LLM response."

    if not sources:
        return FALLBACK_RESPONSE, True, "No retrieved supporting records."

    normalized = re.sub(r"\s+", " ", answer).strip().rstrip(".")
    fallback_stem = FALLBACK_RESPONSE.rstrip(".")
    if normalized.lower() == fallback_stem.lower():
        return FALLBACK_RESPONSE, True, "LLM determined context insufficient."

    # If the model included the fallback sentence as the entire answer with minor filler
    if fallback_stem.lower() in answer.lower() and len(answer) <= len(FALLBACK_RESPONSE) + 30:
        return FALLBACK_RESPONSE, True, "LLM returned fallback refusal."

    lower_answer = answer.lower()
    if any(marker in lower_answer for marker in _UNGROUNDED_MARKERS):
        logger.warning("Rejected LLM answer containing external-knowledge marker.")
        return FALLBACK_RESPONSE, True, "Answer referenced external/non-dataset knowledge."

    context_text = " ".join(src.text for src in sources)
    context_tokens = _tokenize_content(context_text)
    answer_tokens = _tokenize_content(answer)

    # Conservative check: if the answer contains substantive words but shares zero overlap
    # with the retrieved context, treat it as ungrounded.
    if answer_tokens and not (answer_tokens & context_tokens):
        logger.warning(
            "Rejected LLM answer with zero content-token overlap against retrieved context."
        )
        return FALLBACK_RESPONSE, True, "No lexical overlap between answer and retrieved context."

    return answer, False, ""


class RAGChatbot:
    """Complete RAG pipeline coordinating loading, indexing, retrieval, and grounded QA."""

    def __init__(
        self,
        config: AppConfig | None = None,
        llm_client: GroqLLMClient | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.config = config or load_config()
        self.embedding_service = embedding_service or EmbeddingService(
            model_name=self.config.embedding_model
        )
        self._llm_client = llm_client
        self._override_api_key: str | None = None
        self._override_model: str | None = None
        self.vector_store: FAISSVectorStore | None = None
        self.retriever: SemanticRetriever | None = None
        self.dataset_info: IndexedDatasetInfo | None = None

    def _get_llm_client(self) -> GroqLLMClient:
        if self._llm_client is None:
            active_key = (
                self._override_api_key
                if self._override_api_key is not None
                else self.config.groq_api_key
            )
            active_model = (
                self._override_model
                if self._override_model is not None
                else self.config.groq_model
            )
            self._llm_client = GroqLLMClient(
                api_key=active_key,
                model=active_model,
                timeout_seconds=self.config.groq_timeout_seconds,
            )
        return self._llm_client

    def configure_llm(self, api_key: str | None = None, model: str | None = None) -> None:
        """Update Groq API key or model dynamically without forcing immediate initialization."""
        if api_key is not None:
            self._override_api_key = api_key.strip()
        if model is not None:
            self._override_model = model.strip()
        self._llm_client = None

    @staticmethod
    def _compute_signature(dataset_name: str, documents_text: list[str]) -> str:
        hasher = hashlib.sha256()
        hasher.update(dataset_name.encode("utf-8"))
        for doc_text in documents_text:
            hasher.update(b"\n")
            hasher.update(doc_text.encode("utf-8"))
        return hasher.hexdigest()[:16]

    def index_dataset(
        self,
        source: str | Path | BinaryIO,
        filename: str | None = None,
        use_cache: bool = True,
        save_index: bool = True,
    ) -> IndexedDatasetInfo:
        """Load, clean, chunk, embed, and index a CSV/JSON dataset into FAISS."""
        load_result: DatasetLoadResult = load_dataset(source, filename=filename)
        prep_result: PreprocessResult = preprocess_dataset(
            load_result.df,
            max_chunk_chars=self.config.max_chunk_chars,
            chunk_overlap_chars=self.config.chunk_overlap_chars,
        )

        signature = self._compute_signature(
            load_result.dataset_name,
            [doc.text for doc in prep_result.documents],
        )

        store: FAISSVectorStore | None = None
        if use_cache:
            store = FAISSVectorStore.load(
                self.config.vector_store_dir,
                expected_signature=signature,
                expected_embedding_model=self.config.embedding_model,
            )

        if store is None:
            texts = [doc.text for doc in prep_result.documents]
            embeddings = self.embedding_service.embed_documents(texts)
            store = FAISSVectorStore()
            store.build(
                embeddings=embeddings,
                documents=prep_result.documents,
                dataset_signature=signature,
                embedding_model=self.config.embedding_model,
            )
            if save_index:
                try:
                    store.save(self.config.vector_store_dir)
                except OSError as exc:
                    logger.warning("Could not persist FAISS index to disk (%s); continuing in-memory.", exc)

        self.vector_store = store
        self.retriever = SemanticRetriever(
            embedding_service=self.embedding_service,
            vector_store=store,
            top_k=self.config.top_k,
            similarity_threshold=self.config.similarity_threshold,
        )
        self.dataset_info = IndexedDatasetInfo(
            dataset_name=load_result.dataset_name,
            file_format=load_result.file_format,
            signature=signature,
            stats=prep_result.stats,
            embedding_model=self.config.embedding_model,
            vector_count=store.size,
            vector_dimension=store.dimension,
        )
        return self.dataset_info

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        model_override: str | None = None,
    ) -> ChatResponse:
        """Answer a user question strictly from the indexed dataset."""
        if self.retriever is None or self.vector_store is None:
            raise RuntimeError("No dataset is currently indexed. Please load a dataset first.")

        cleaned_q = (question or "").strip()
        effective_k = top_k if top_k is not None else self.config.top_k
        effective_thresh = (
            similarity_threshold
            if similarity_threshold is not None
            else self.config.similarity_threshold
        )

        if not cleaned_q:
            return ChatResponse(
                question="",
                answer=FALLBACK_RESPONSE,
                is_fallback=True,
                threshold_used=effective_thresh,
                fallback_reason="Empty user question.",
            )

        # Layer A: Semantic Retrieval + Similarity Threshold Validation
        retrieval: RetrievalResult = self.retriever.retrieve(
            cleaned_q,
            top_k=effective_k,
            similarity_threshold=effective_thresh,
        )

        if not retrieval.has_relevant_context:
            return ChatResponse(
                question=cleaned_q,
                answer=FALLBACK_RESPONSE,
                is_fallback=True,
                sources=[],
                all_candidates=retrieval.all_candidates,
                max_similarity=retrieval.max_score,
                threshold_used=effective_thresh,
                fallback_reason=(
                    f"Maximum similarity score ({retrieval.max_score:.4f}) is below "
                    f"threshold ({effective_thresh:.2f})."
                ),
            )

        # Layer B: Strict Grounded LLM Prompting
        llm = self._get_llm_client()
        raw_answer = llm.generate_answer(
            question=cleaned_q,
            sources=retrieval.matches,
            model_override=model_override,
        )

        # Layer C: Post-generation Grounding Validation
        final_answer, is_fallback, reason = validate_grounded_answer(
            raw_answer=raw_answer,
            sources=retrieval.matches,
        )

        # Layer D: Source Tracking (only attach sources to grounded non-fallback answers)
        return ChatResponse(
            question=cleaned_q,
            answer=final_answer,
            is_fallback=is_fallback,
            sources=[] if is_fallback else retrieval.matches,
            all_candidates=retrieval.all_candidates,
            max_similarity=retrieval.max_score,
            threshold_used=effective_thresh,
            fallback_reason=reason,
        )
