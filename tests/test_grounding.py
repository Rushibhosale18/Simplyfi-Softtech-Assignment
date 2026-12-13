"""Automated tests for grounding, fallback enforcement, and hallucination prevention."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.chatbot import RAGChatbot, validate_grounded_answer
from src.config import AppConfig, FALLBACK_RESPONSE
from src.embeddings import EmbeddingService
from src.llm import LLMError
from src.retriever import RetrievedSource


@pytest.fixture(scope="module")
def shared_embedder() -> EmbeddingService:
    return EmbeddingService("all-MiniLM-L6-v2")


def _make_config(tmp_path: Path, threshold: float = 0.35) -> AppConfig:
    return AppConfig(
        groq_api_key="dummy_key_for_mocked_tests",
        groq_model="openai/gpt-oss-120b",
        groq_timeout_seconds=15,
        embedding_model="all-MiniLM-L6-v2",
        default_dataset_path=Path(__file__).resolve().parent.parent / "data" / "college_faq.csv",
        vector_store_dir=tmp_path / "vector_store",
        top_k=3,
        similarity_threshold=threshold,
        max_chunk_chars=800,
        chunk_overlap_chars=100,
    )


def test_out_of_dataset_question_skips_llm_and_returns_exact_fallback(
    tmp_path: Path, shared_embedder: EmbeddingService
) -> None:
    mock_llm = MagicMock()
    chatbot = RAGChatbot(
        config=_make_config(tmp_path),
        llm_client=mock_llm,
        embedding_service=shared_embedder,
    )
    chatbot.index_dataset(chatbot.config.default_dataset_path, use_cache=False, save_index=False)

    response = chatbot.ask("What is the capital city of Japan?")

    assert response.answer == FALLBACK_RESPONSE
    assert response.is_fallback is True
    assert response.sources == []
    mock_llm.generate_answer.assert_not_called()


def test_supported_question_returns_grounded_answer_and_sources(
    tmp_path: Path, shared_embedder: EmbeddingService
) -> None:
    mock_llm = MagicMock()
    mock_llm.generate_answer.return_value = (
        "Students must maintain at least 75% attendance in each theory and laboratory course."
    )

    chatbot = RAGChatbot(
        config=_make_config(tmp_path),
        llm_client=mock_llm,
        embedding_service=shared_embedder,
    )
    chatbot.index_dataset(chatbot.config.default_dataset_path, use_cache=False, save_index=False)

    response = chatbot.ask("How much attendance is required to write exams?")

    assert response.is_fallback is False
    assert "75%" in response.answer
    assert any(src.source_id == "FAQ-010" for src in response.sources)
    mock_llm.generate_answer.assert_called_once()


def test_answer_validation_rejects_ungrounded_llm_hallucination() -> None:
    sources = [
        RetrievedSource(
            doc_id="FAQ-010",
            source_id="FAQ-010",
            text="Question: Minimum attendance?\nAnswer: Students must maintain 75% attendance.",
            score=0.78,
        )
    ]

    # Case 1: Zero overlap hallucinated answer
    ans1, is_fb1, _ = validate_grounded_answer("Bananas grow on tropical palm trees.", sources)
    assert ans1 == FALLBACK_RESPONSE
    assert is_fb1 is True

    # Case 2: External knowledge disclaimer
    ans2, is_fb2, _ = validate_grounded_answer(
        "From my general knowledge, universities usually require 75% attendance.", sources
    )
    assert ans2 == FALLBACK_RESPONSE
    assert is_fb2 is True

    # Case 3: Empty response
    ans3, is_fb3, _ = validate_grounded_answer("   ", sources)
    assert ans3 == FALLBACK_RESPONSE
    assert is_fb3 is True


def test_missing_api_key_still_allows_threshold_fallback_and_errors_when_llm_needed(
    tmp_path: Path, shared_embedder: EmbeddingService
) -> None:
    cfg = _make_config(tmp_path)
    no_key_cfg = AppConfig(
        groq_api_key="",
        groq_model=cfg.groq_model,
        groq_timeout_seconds=cfg.groq_timeout_seconds,
        embedding_model=cfg.embedding_model,
        default_dataset_path=cfg.default_dataset_path,
        vector_store_dir=cfg.vector_store_dir,
        top_k=cfg.top_k,
        similarity_threshold=cfg.similarity_threshold,
        max_chunk_chars=cfg.max_chunk_chars,
        chunk_overlap_chars=cfg.chunk_overlap_chars,
    )
    chatbot = RAGChatbot(config=no_key_cfg, embedding_service=shared_embedder)
    chatbot.index_dataset(no_key_cfg.default_dataset_path, use_cache=False, save_index=False)

    # Out-of-dataset question should return exact fallback without needing Groq API key
    out_resp = chatbot.ask("Who won the FIFA World Cup in 2022?")
    assert out_resp.answer == FALLBACK_RESPONSE
    assert out_resp.is_fallback is True

    # Supported question requires Groq LLM -> raises clear LLMError when API key is missing
    with pytest.raises(LLMError):
        chatbot.ask("What is the annual tuition fee for the B.Tech program?")
