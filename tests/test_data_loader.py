"""Automated tests for dataset loading and preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_loader import DatasetLoadError, load_dataset, load_dataset_from_bytes
from src.preprocessing import chunk_text, preprocess_dataset


def test_load_default_college_faq_csv() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "college_faq.csv"
    result = load_dataset(dataset_path)

    assert result.dataset_name == "college_faq.csv"
    assert result.file_format == "csv"
    assert result.raw_row_count >= 30
    assert {"id", "category", "question", "answer"}.issubset(set(result.columns))

    prep = preprocess_dataset(result.df)
    assert prep.stats.cleaned_records == result.raw_row_count
    assert prep.stats.is_faq_schema is True
    assert len(prep.stats.sample_questions) == 3
    assert all(doc.source_id.startswith("FAQ-") for doc in prep.documents)


def test_load_json_array_and_wrapper_formats() -> None:
    records = [
        {"id": "1", "question": "What is library timing?", "answer": "8 AM to 10 PM."},
        {"id": "2", "question": "Is Wi-Fi free?", "answer": "Yes, campus-wide Wi-Fi is free."},
    ]
    res_array = load_dataset_from_bytes(json.dumps(records).encode("utf-8"), "faq.json")
    assert res_array.file_format == "json"
    assert res_array.raw_row_count == 2

    wrapped = {"faqs": records}
    res_wrapped = load_dataset_from_bytes(json.dumps(wrapped).encode("utf-8"), "wrapped.json")
    assert res_wrapped.raw_row_count == 2


def test_unsupported_or_empty_files_raise_error() -> None:
    with pytest.raises(DatasetLoadError):
        load_dataset_from_bytes(b"hello", "notes.txt")

    with pytest.raises(DatasetLoadError):
        load_dataset_from_bytes(b"", "empty.csv")

    with pytest.raises(DatasetLoadError):
        load_dataset_from_bytes(b"{bad json", "broken.json")


def test_preprocessing_removes_missing_and_duplicate_records() -> None:
    csv_bytes = (
        "id,question,answer\n"
        "Q1,What is the hostel fee?,INR 55000 per year.\n"
        "Q2,What is the hostel fee?,INR 55000 per year.\n"
        "Q3,Missing answer row,\n"
        "Q4,N/A,null\n"
        ", , \n"
    ).encode("utf-8")

    loaded = load_dataset_from_bytes(csv_bytes, "messy.csv")
    prep = preprocess_dataset(loaded.df)

    assert prep.stats.raw_records == 5
    assert prep.stats.empty_removed == 3
    assert prep.stats.duplicates_removed == 1
    assert prep.stats.cleaned_records == 1
    assert prep.documents[0].source_id == "Q1"


def test_long_record_chunking_preserves_source_id() -> None:
    long_answer = " ".join(["This is a detailed policy sentence."] * 40)
    csv_bytes = f'id,question,answer\nLONG-1,"Explain the policy?","{long_answer}"\n'.encode("utf-8")
    loaded = load_dataset_from_bytes(csv_bytes, "long.csv")
    prep = preprocess_dataset(loaded.df, max_chunk_chars=250, chunk_overlap_chars=40)

    assert len(prep.documents) > 1
    assert all(doc.source_id == "LONG-1" for doc in prep.documents)
    assert len(chunk_text(long_answer, max_chars=250, overlap_chars=40)) > 1


def test_non_faq_general_csv_schema() -> None:
    csv_bytes = (
        "course_code,title,credits,instructor\n"
        "CS101,Introduction to Python,4,Dr. Mehta\n"
        "CS202,Data Structures,4,Prof. Kulkarni\n"
    ).encode("utf-8")

    loaded = load_dataset_from_bytes(csv_bytes, "courses.csv")
    prep = preprocess_dataset(loaded.df)

    assert prep.stats.is_faq_schema is False
    assert prep.stats.cleaned_records == 2
    assert "Introduction to Python" in prep.documents[0].text
    assert len(prep.stats.sample_questions) == 2
