"""Environment-driven configuration using Pydantic Settings."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Vector backend
    vector_backend: Literal["pgvector", "qdrant"] = "qdrant"
    database_url: str = "postgresql://autopipe:autopipe@localhost:5432/autopipe_rag"

    # Qdrant backend (set qdrant_url for server mode; leave empty for embedded disk/memory)
    qdrant_url: str = ""
    qdrant_path: str = "data/qdrant"
    qdrant_collection: str = "autopipe_chunks"
    ledger_db_path: str = "data/ledger.db"

    # Embeddings
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Cross-encoder reranker
    reranker_enabled: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Generation
    llm_provider: Literal["claude", "extractive"] = "extractive"
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-20250514"

    # Guardrails & defaults (calibrated on eval/golden_set.jsonl: answerable rerank >= 0.866, unanswerable <= 0.030)
    evidence_min_dense_score: float = 0.58
    evidence_min_rerank_score: float = 0.25
    rrf_k: int = 60
    daily_budget_usd: float = 2.50
    default_top_k: int = 5
    max_chunk_words: int = 240
    chunk_overlap_words: int = 35
