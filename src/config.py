"""Configuration management for the Agentic RAG Admission Guidance system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration loaded from environment variables."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    chroma_db_dir: Path = BASE_DIR / os.getenv("CHROMA_DB_DIR", "chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "toronto_admission_rag")
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    max_retrieval_retries: int = int(os.getenv("MAX_RETRIEVAL_RETRIES", "2"))
    results_dir: Path = BASE_DIR / "results"
    supported_university: str = "University of Toronto"
    expected_document_count: int = 3735
    expected_embedding_dim: int = 384

    @property
    def has_valid_api_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key not in {"your_gemini_api_key_here", "PASTE_KEY_HERE"}
            and len(self.gemini_api_key) > 10
        )


def get_config() -> AppConfig:
    """Reload .env and return a fresh AppConfig instance."""
    load_dotenv(BASE_DIR / ".env", override=True)
    return AppConfig(
        chroma_db_dir=BASE_DIR / os.getenv("CHROMA_DB_DIR", "chroma_db"),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "toronto_admission_rag"),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        max_retrieval_retries=int(os.getenv("MAX_RETRIEVAL_RETRIES", "2")),
    )
