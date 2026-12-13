"""Application configuration and logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

FALLBACK_RESPONSE = "I could not find this information in the provided dataset."


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide logging once and return the package logger."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    logger = logging.getLogger("rag_chatbot")
    logger.setLevel(level)
    return logger


def _parse_int(value: str | None, default: int, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
        return max(minimum, parsed)
    except ValueError:
        logging.getLogger("rag_chatbot").warning(
            "Invalid integer value '%s'; falling back to %d", value, default
        )
        return default


def _parse_float(
    value: str | None, default: float, minimum: float = 0.0, maximum: float = 1.0
) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
        return min(maximum, max(minimum, parsed))
    except ValueError:
        logging.getLogger("rag_chatbot").warning(
            "Invalid float value '%s'; falling back to %.2f", value, default
        )
        return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration loaded from environment variables and defaults."""

    groq_api_key: str
    groq_model: str
    groq_timeout_seconds: int
    embedding_model: str
    default_dataset_path: Path
    vector_store_dir: Path
    top_k: int
    similarity_threshold: float
    max_chunk_chars: int
    chunk_overlap_chars: int


def load_config(env_path: Path | None = None) -> AppConfig:
    """Load configuration from `.env` (if present) and environment variables."""
    target_env = env_path or (BASE_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)
    else:
        load_dotenv(override=False)

    dataset_rel = os.getenv("DEFAULT_DATASET_PATH", "data/college_faq.csv").strip()
    vector_dir_rel = os.getenv("VECTOR_STORE_DIR", "vector_store").strip()

    dataset_path = Path(dataset_rel)
    if not dataset_path.is_absolute():
        dataset_path = BASE_DIR / dataset_path

    vector_store_dir = Path(vector_dir_rel)
    if not vector_store_dir.is_absolute():
        vector_store_dir = BASE_DIR / vector_store_dir

    return AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        or "openai/gpt-oss-120b",
        groq_timeout_seconds=_parse_int(os.getenv("GROQ_TIMEOUT_SECONDS"), 30, minimum=5),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
        or "all-MiniLM-L6-v2",
        default_dataset_path=dataset_path,
        vector_store_dir=vector_store_dir,
        top_k=_parse_int(os.getenv("TOP_K"), 3, minimum=1),
        similarity_threshold=_parse_float(
            os.getenv("SIMILARITY_THRESHOLD"), 0.35, minimum=0.0, maximum=1.0
        ),
        max_chunk_chars=_parse_int(os.getenv("MAX_CHUNK_CHARS"), 800, minimum=150),
        chunk_overlap_chars=_parse_int(os.getenv("CHUNK_OVERLAP_CHARS"), 100, minimum=0),
    )
