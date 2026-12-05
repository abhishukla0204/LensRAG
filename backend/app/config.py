"""Application configuration backed by environment variables and `.env`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings with zero-cost local defaults."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Required for live LLM calls ---
    gemini_api_key: str = Field(default="", description="Google AI Studio API key")

    # --- Current 2026 Gemini Models ---
    gemini_model: str = Field(default="gemini-helium")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_thinking_level: str = Field(default="low")

    # Embedding mode:
    # - "summary" (Option 3 default): Vision LLM summarizes tables/images -> gemini-embedding-001
    # - "native" (Option 1): gemini-embedding-2 natively embeds text and images together
    embedding_mode: Literal["summary", "native"] = Field(default="summary")
    embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    # --- Optional Groq offloading for fast grader/rewriter ---
    grader_provider: Literal["gemini", "groq"] = Field(default="gemini")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="qwen/qwen3.8-27b")

    # --- Qdrant Vector Store ---
    qdrant_path: str = Field(default="./data/qdrant")
    qdrant_url: str = Field(default="")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="multimodal_rag")

    # --- Document Store & LangGraph Checkpointer ---
    sqlite_db_path: str = Field(default="./data/docstore.db")
    checkpoint_db_path: str = Field(default="./data/checkpoints.db")
    database_url: str = Field(default="")

    # --- Ingestion & Retrieval ---
    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    top_k: int = Field(default=6, ge=1, le=20)
    max_retrieval_retries: int = Field(default=1, ge=0, le=3)
    max_grounded_retries: int = Field(default=1, ge=0, le=2)
    max_image_width: int = Field(default=1024, ge=256, le=2048)
    min_extracted_image_px: int = Field(default=100, ge=32, le=512)
    enable_hybrid_search: bool = Field(default=True)
    enable_groundedness_check: bool = Field(default=True)
    enable_web_fallback: bool = Field(default=False)
    tavily_api_key: str = Field(default="")

    # --- LangSmith Observability ---
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="multimodal-agentic-rag")

    # --- API Server ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000"
    )
    max_upload_size_mb: int = Field(default=25, ge=1, le=100)

    def resolved_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def qdrant_dir(self) -> Path:
        return self.resolved_path(self.qdrant_path)

    @property
    def sqlite_path(self) -> Path:
        return self.resolved_path(self.sqlite_db_path)

    @property
    def checkpoint_path(self) -> Path:
        return self.resolved_path(self.checkpoint_db_path)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def has_gemini_key(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    def configure_observability(self) -> None:
        """Propagate LangSmith env vars only when explicitly enabled."""
        if self.langsmith_tracing and self.langsmith_api_key.strip():
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.strip()
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project.strip()
        else:
            os.environ.pop("LANGSMITH_TRACING", None)
            os.environ.pop("LANGCHAIN_TRACING_V2", None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.configure_observability()
    return settings
