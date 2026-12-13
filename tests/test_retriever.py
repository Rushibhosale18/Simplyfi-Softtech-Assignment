"""Automated tests for embeddings, FAISS vector indexing, and semantic retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_dataset
from src.embeddings import EmbeddingService
from src.preprocessing import preprocess_dataset
from src.retriever import SemanticRetriever
from src.vector_store import FAISSVectorStore


@pytest.fixture(scope="module")
def faq_retriever(tmp_path_factory: pytest.TempPathFactory) -> SemanticRetriever:
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
    loaded = load_dataset(dataset_path)
    prep = preprocess_dataset(loaded.df)

    embedder = EmbeddingService("all-MiniLM-L6-v2")
    vectors = embedder.embed_documents([doc.text for doc in prep.documents])

    store = FAISSVectorStore()
    store.build(
        embeddings=vectors,
        documents=prep.documents,
        dataset_signature="test_sig",
        embedding_model="all-MiniLM-L6-v2",
    )

    # Verify save/load synchronization roundtrip
    save_dir = tmp_path_factory.mktemp("faiss_cache")
    store.save(save_dir)
    reloaded = FAISSVectorStore.load(
        save_dir,
        expected_signature="test_sig",
        expected_embedding_model="all-MiniLM-L6-v2",
    )
    assert reloaded is not None
    assert reloaded.size == len(prep.documents)

    return SemanticRetriever(
        embedding_service=embedder,
        vector_store=reloaded,
        top_k=3,
        similarity_threshold=0.35,
    )


def test_embeddings_are_unit_normalized(faq_retriever: SemanticRetriever) -> None:
    vec = faq_retriever.embedding_service.embed_query("What is the tuition fee?")
    assert vec.shape == (1, 384)
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-4


def test_direct_and_paraphrased_semantic_retrieval(faq_retriever: SemanticRetriever) -> None:
    # Direct question
    res_direct = faq_retriever.retrieve("What is the annual tuition fee for the B.Tech program?")
    assert res_direct.has_relevant_context
    assert res_direct.matches[0].source_id == "FAQ-006"
    assert res_direct.matches[0].score > 0.60

    # Paraphrased question without exact phrasing
    res_para = faq_retriever.retrieve("How much money do I have to pay yearly for engineering classes?")
    assert res_para.has_relevant_context
    top_ids = [m.source_id for m in res_para.matches]
    assert "FAQ-006" in top_ids


def test_unrelated_question_rejected_by_threshold(faq_retriever: SemanticRetriever) -> None:
    res_unrelated = faq_retriever.retrieve("Who won the FIFA World Cup in 2022?")
    assert res_unrelated.has_relevant_context is False
    assert res_unrelated.max_score < 0.35
    assert res_unrelated.matches == []


def test_top_k_limit_respected(faq_retriever: SemanticRetriever) -> None:
    res = faq_retriever.retrieve("Tell me about hostel rooms and library timings", top_k=2)
    assert len(res.all_candidates) == 2
