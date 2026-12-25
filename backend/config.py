
"""Centralized configuration management for DocuChat Pro."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

REFUSAL_MESSAGE = (
    "I don't know. The uploaded documents do not contain sufficient information "
    "to answer this question."
)


def _get_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


@dataclass
class Settings:
    """Application runtime configuration loaded from environment variables."""

    # Gemini / OpenAI-Compatible LLM Settings
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    )
    gemini_base_url: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_BASE_URL",
            os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        )
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-2.5-flash"))
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _get_int("LLM_MAX_TOKENS", 1024))

    # Embedding & Reranker Models
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )
    embedding_batch_size: int = field(
        default_factory=lambda: _get_int("EMBEDDING_BATCH_SIZE", 32)
    )

    # Chunking Settings (measured in tokens)
    chunk_size_tokens: int = field(default_factory=lambda: _get_int("CHUNK_SIZE_TOKENS", 500))
    chunk_overlap_tokens: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP_TOKENS", 75))

    # Retrieval & Reranking Settings
    semantic_top_k: int = field(default_factory=lambda: _get_int("SEMANTIC_TOP_K", 10))
    bm25_top_k: int = field(default_factory=lambda: _get_int("BM25_TOP_K", 10))
    rrf_k: int = field(default_factory=lambda: _get_int("RRF_K", 60))
    rerank_top_k: int = field(default_factory=lambda: _get_int("RERANK_TOP_K", 5))
    min_rerank_score: float = field(default_factory=lambda: _get_float("MIN_RERANK_SCORE", -5.0))

    # Storage & Security Limits
    upload_dir: str = field(default_factory=lambda: os.getenv("UPLOAD_DIR", "data/uploads"))
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "data/chroma")
    )
    chroma_collection_name: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "docuchat_pro_chunks")
    )
    max_file_size_mb: int = field(default_factory=lambda: _get_int("MAX_FILE_SIZE_MB", 25))
    max_files_per_upload: int = field(
        default_factory=lambda: _get_int("MAX_FILES_PER_UPLOAD", 10)
    )

    # Conversational Memory
    max_history_turns: int = field(default_factory=lambda: _get_int("MAX_HISTORY_TURNS", 6))

    # Backward-compatible property aliases for existing modules
    @property
    def openai_api_key(self) -> str:
        return self.gemini_api_key

    @property
    def openai_base_url(self) -> str:
        return self.gemini_base_url

    def ensure_directories(self) -> None:
        """Create required persistence directories if they do not exist."""
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)

    @property
    def is_llm_configured(self) -> bool:
        """Return True if a Gemini API key is set or a local OpenAI-compatible server is used."""
        placeholders = {
            "",
            "your_gemini_api_key_here",
            "your_openai_compatible_api_key_here",
        }
        if self.gemini_api_key.strip() not in placeholders:
            return True
        if (
            self.gemini_base_url
            and "googleapis.com" not in self.gemini_base_url
            and "api.openai.com" not in self.gemini_base_url
        ):
            return True
        return False


def get_settings() -> Settings:
    """Return a fresh Settings instance populated from the environment."""
    settings = Settings()
    settings.ensure_directories()
    return settings