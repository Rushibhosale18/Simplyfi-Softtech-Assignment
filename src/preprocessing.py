"""Dataset cleaning, column detection, and document chunk preparation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

logger = logging.getLogger("rag_chatbot.preprocessing")

_EMPTY_MARKERS = {"", "nan", "none", "null", "n/a", "na", "nil", "-"}
_ID_COLUMN_CANDIDATES = ("id", "row_id", "faq_id", "record_id", "doc_id", "index")
_QUESTION_COLUMN_CANDIDATES = ("question", "questions", "q", "query", "prompt", "faq_question", "title")
_ANSWER_COLUMN_CANDIDATES = ("answer", "answers", "a", "response", "reply", "faq_answer", "solution")
_CATEGORY_COLUMN_CANDIDATES = ("category", "topic", "department", "section", "tag", "type")


@dataclass
class Document:
    """Searchable text chunk mapped back to its original dataset record."""

    doc_id: str
    source_id: str
    chunk_index: int
    total_chunks: int
    text: str
    question: str = ""
    answer: str = ""
    category: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetStats:
    """Summary statistics from dataset cleaning and document preparation."""

    raw_records: int
    cleaned_records: int
    empty_removed: int
    duplicates_removed: int
    total_documents: int
    columns: list[str]
    is_faq_schema: bool
    question_column: str | None = None
    answer_column: str | None = None
    category_column: str | None = None
    sample_questions: list[str] = field(default_factory=list)


@dataclass
class PreprocessResult:
    """Output of dataset preprocessing and document creation."""

    cleaned_df: pd.DataFrame
    documents: list[Document]
    stats: DatasetStats


def _clean_cell(value: Any) -> str:
    """Convert any cell value (scalar, list, dict, NaN) into a clean string."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        try:
            text = json.dumps(value, ensure_ascii=False)
        except TypeError:
            text = str(value)
    else:
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass
        text = str(value)

    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in _EMPTY_MARKERS:
        return ""
    return text


def _find_matching_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """Find the first column matching candidate names (case-insensitive)."""
    lower_map = {col.lower().strip(): col for col in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    # Secondary substring check for slightly varied headers like 'faq_question_text'
    for col in columns:
        col_lower = col.lower().strip()
        for candidate in candidates:
            if len(candidate) > 2 and candidate in col_lower:
                return col
    return None


def chunk_text(text: str, max_chars: int = 800, overlap_chars: int = 100) -> list[str]:
    """Split long text into overlapping word-boundary chunks without losing content."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []

    chunks: list[str] = []
    start = 0
    length = len(clean)

    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            # Prefer breaking on sentence or word boundary
            sentence_break = max(clean.rfind(". ", start, end), clean.rfind("\n", start, end))
            if sentence_break > start + int(max_chars * 0.5):
                end = sentence_break + 1
            else:
                space_break = clean.rfind(" ", start, end)
                if space_break > start + int(max_chars * 0.5):
                    end = space_break

        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start

    return chunks


def _build_sample_questions(
    cleaned_df: pd.DataFrame,
    question_col: str | None,
    is_faq_schema: bool,
    limit: int = 3,
) -> list[str]:
    """Generate sample user questions grounded in the actual loaded dataset."""
    if cleaned_df.empty:
        return []

    samples: list[str] = []
    step = max(1, len(cleaned_df) // limit)
    indices = [min(i * step, len(cleaned_df) - 1) for i in range(limit)]
    # Ensure distinct indices if dataset has >= limit rows
    seen_idx: set[int] = set()
    unique_indices: list[int] = []
    for idx in indices:
        while idx in seen_idx and idx + 1 < len(cleaned_df):
            idx += 1
        if idx not in seen_idx:
            seen_idx.add(idx)
            unique_indices.append(idx)

    if is_faq_schema and question_col:
        for idx in unique_indices:
            q_val = str(cleaned_df.iloc[idx][question_col]).strip()
            if q_val and q_val not in samples:
                samples.append(q_val)
        return samples[:limit]

    # Non-FAQ tabular/JSON dataset: pick representative descriptive column
    non_id_cols = [
        c for c in cleaned_df.columns if c.lower().strip() not in _ID_COLUMN_CANDIDATES
    ]
    focus_col = non_id_cols[0] if non_id_cols else cleaned_df.columns[0]
    for idx in unique_indices:
        val = str(cleaned_df.iloc[idx][focus_col]).strip()
        if val:
            short_val = val[:60] + ("..." if len(val) > 60 else "")
            samples.append(f"What information does the dataset have about {short_val}?")
    return samples[:limit]


def preprocess_dataset(
    df: pd.DataFrame,
    max_chunk_chars: int = 800,
    chunk_overlap_chars: int = 100,
) -> PreprocessResult:
    """Clean a raw DataFrame and convert valid records into searchable Documents."""
    if df is None or df.empty:
        raise ValueError("Cannot preprocess an empty dataset.")

    raw_count = len(df)
    work_df = df.copy()
    work_df.columns = [str(c).strip() for c in work_df.columns]

    # Clean every cell into normalized strings
    for col in work_df.columns:
        work_df[col] = work_df[col].map(_clean_cell)

    columns = list(work_df.columns)
    id_col = _find_matching_column(columns, _ID_COLUMN_CANDIDATES)
    question_col = _find_matching_column(columns, _QUESTION_COLUMN_CANDIDATES)
    answer_col = _find_matching_column(columns, _ANSWER_COLUMN_CANDIDATES)
    category_col = _find_matching_column(columns, _CATEGORY_COLUMN_CANDIDATES)

    # Consider FAQ schema only if both question-like and answer-like columns exist and differ
    is_faq_schema = bool(
        question_col and answer_col and question_col != answer_col
    )

    content_cols = [c for c in columns if c != id_col] or columns

    # Remove rows with no meaningful content
    has_content_mask = work_df[content_cols].apply(
        lambda row: any(bool(val) for val in row), axis=1
    )
    if is_faq_schema and question_col and answer_col:
        # Require both question and answer to be non-empty for FAQ records
        has_faq_mask = (work_df[question_col] != "") & (work_df[answer_col] != "")
        has_content_mask = has_content_mask & has_faq_mask

    empty_removed = int((~has_content_mask).sum())
    work_df = work_df[has_content_mask].reset_index(drop=True)

    if work_df.empty:
        raise ValueError("No valid non-empty records remain after cleaning the dataset.")

    # Deduplicate on normalized content columns (case-insensitive)
    dedup_key_df = work_df[content_cols].apply(lambda s: s.str.lower().str.strip())
    before_dedup = len(work_df)
    keep_mask = ~dedup_key_df.duplicated(keep="first")
    work_df = work_df[keep_mask].reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(work_df))

    # Assign unique traceable source_id per cleaned row
    used_ids: set[str] = set()
    documents: list[Document] = []

    for row_idx, row in work_df.iterrows():
        raw_id = row[id_col] if id_col else ""
        if raw_id and raw_id not in used_ids:
            source_id = raw_id
        else:
            source_id = f"ROW-{row_idx + 1:03d}"
            while source_id in used_ids:
                source_id = f"{source_id}_{row_idx + 1}"
        used_ids.add(source_id)

        row_dict = {col: row[col] for col in columns if row[col]}
        row_dict["source_id"] = source_id

        if is_faq_schema and question_col and answer_col:
            q_text = row[question_col]
            a_text = row[answer_col]
            c_text = row[category_col] if category_col else ""

            parts = []
            if c_text:
                parts.append(f"Category: {c_text}")
            parts.append(f"Question: {q_text}")
            parts.append(f"Answer: {a_text}")
            # Include any extra informative non-empty columns
            handled = {id_col, question_col, answer_col, category_col}
            for extra_col in columns:
                if extra_col not in handled and row[extra_col]:
                    parts.append(f"{extra_col}: {row[extra_col]}")
            full_text = "\n".join(parts)
        else:
            q_text = row[question_col] if question_col else ""
            a_text = row[answer_col] if answer_col else ""
            c_text = row[category_col] if category_col else ""
            parts = [
                f"{col}: {row[col]}"
                for col in columns
                if col != id_col and row[col]
            ]
            full_text = "\n".join(parts)
            if not q_text and parts:
                q_text = parts[0]
            if not a_text and len(parts) > 1:
                a_text = " | ".join(parts[1:])

        chunks = chunk_text(
            full_text,
            max_chars=max_chunk_chars,
            overlap_chars=chunk_overlap_chars,
        )
        total_chunks = len(chunks)
        for c_idx, chunk in enumerate(chunks):
            doc_id = (
                source_id if total_chunks == 1 else f"{source_id}#chunk_{c_idx + 1}"
            )
            documents.append(
                Document(
                    doc_id=doc_id,
                    source_id=source_id,
                    chunk_index=c_idx,
                    total_chunks=total_chunks,
                    text=chunk,
                    question=q_text,
                    answer=a_text,
                    category=c_text,
                    metadata=row_dict,
                )
            )

    sample_questions = _build_sample_questions(
        work_df, question_col=question_col, is_faq_schema=is_faq_schema
    )

    stats = DatasetStats(
        raw_records=raw_count,
        cleaned_records=len(work_df),
        empty_removed=empty_removed,
        duplicates_removed=duplicates_removed,
        total_documents=len(documents),
        columns=columns,
        is_faq_schema=is_faq_schema,
        question_column=question_col,
        answer_column=answer_col,
        category_column=category_col,
        sample_questions=sample_questions,
    )

    logger.info(
        "Preprocessed dataset: %d raw -> %d clean (%d empty removed, %d duplicates removed), %d documents",
        stats.raw_records,
        stats.cleaned_records,
        stats.empty_removed,
        stats.duplicates_removed,
        stats.total_documents,
    )
    return PreprocessResult(cleaned_df=work_df, documents=documents, stats=stats)
