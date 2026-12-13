"""Dataset loading utilities for CSV and JSON files."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

logger = logging.getLogger("rag_chatbot.data_loader")

SUPPORTED_EXTENSIONS = {".csv", ".json"}
JSON_WRAPPER_KEYS = ("data", "records", "items", "faqs", "questions", "rows", "entries")


class DatasetLoadError(ValueError):
    """Raised when a dataset file is invalid, unsupported, or unreadable."""


@dataclass
class DatasetLoadResult:
    """Container for a loaded raw dataset and metadata."""

    df: pd.DataFrame
    dataset_name: str
    file_format: str
    columns: list[str]
    raw_row_count: int


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode raw bytes trying UTF-8 (with BOM support) then Latin-1."""
    if not raw_bytes or not raw_bytes.strip():
        raise DatasetLoadError("The provided dataset file is empty.")
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DatasetLoadError("Unable to decode the dataset file with supported text encodings.")


def _parse_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV bytes into a DataFrame while handling common encoding issues."""
    text = _decode_bytes(raw_bytes)
    try:
        df = pd.read_csv(io.StringIO(text), dtype=object, keep_default_na=True)
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("The CSV file contains no rows or columns.") from exc
    except Exception as exc:
        raise DatasetLoadError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise DatasetLoadError("The CSV file contains no columns.")
    return df


def _extract_json_records(payload: Any) -> list[dict[str, Any]]:
    """Normalize supported JSON structures into a list of flat-friendly dicts."""
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        matched_list = None
        for key in JSON_WRAPPER_KEYS:
            if isinstance(payload.get(key), list):
                matched_list = payload[key]
                break
        if matched_list is not None:
            records = matched_list
        elif len(payload) == 1 and isinstance(next(iter(payload.values())), list):
            records = next(iter(payload.values()))
        else:
            records = [payload]
    else:
        raise DatasetLoadError(
            "JSON dataset must be an array of objects or an object containing a record list."
        )

    if not records:
        raise DatasetLoadError("The JSON dataset contains no records.")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(records):
        if isinstance(item, dict):
            normalized.append(item)
        else:
            normalized.append({"value": item, "row_number": idx + 1})
    return normalized


def _parse_json_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse standard JSON or newline-delimited JSON (NDJSON) bytes into a DataFrame."""
    text = _decode_bytes(raw_bytes).strip()
    try:
        payload = json.loads(text)
        records = _extract_json_records(payload)
    except json.JSONDecodeError:
        # Attempt NDJSON (one JSON object per non-empty line)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise DatasetLoadError("The JSON file is empty.")
        records = []
        try:
            for line in lines:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise DatasetLoadError("Each NDJSON line must be a JSON object.")
                records.append(obj)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(f"Invalid JSON format: {exc}") from exc

    df = pd.json_normalize(records, sep=".")
    if df.empty and len(df.columns) == 0:
        raise DatasetLoadError("The JSON dataset produced an empty table.")
    return df


def load_dataset_from_bytes(raw_bytes: bytes, filename: str) -> DatasetLoadResult:
    """Load a CSV or JSON dataset from raw bytes and a filename."""
    clean_name = Path(filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetLoadError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a .csv or .json file."
        )

    df = _parse_csv_bytes(raw_bytes) if ext == ".csv" else _parse_json_bytes(raw_bytes)
    df.columns = [str(col).strip() for col in df.columns]

    logger.info(
        "Loaded dataset '%s' (%s): %d rows, %d columns",
        clean_name,
        ext.lstrip("."),
        len(df),
        len(df.columns),
    )
    return DatasetLoadResult(
        df=df,
        dataset_name=clean_name,
        file_format=ext.lstrip("."),
        columns=list(df.columns),
        raw_row_count=len(df),
    )


def load_dataset(source: str | Path | BinaryIO, filename: str | None = None) -> DatasetLoadResult:
    """Load a CSV or JSON dataset from a file path or binary stream."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DatasetLoadError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
        return load_dataset_from_bytes(raw_bytes, filename or path.name)

    if filename is None:
        filename = getattr(source, "name", None)
    if not filename:
        raise DatasetLoadError("Filename is required when loading from a file stream.")

    raw_bytes = source.read()
    if isinstance(raw_bytes, str):
        raw_bytes = raw_bytes.encode("utf-8")
    return load_dataset_from_bytes(raw_bytes, filename)
