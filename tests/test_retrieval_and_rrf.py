"""Tests for RRF fusion, Qdrant hybrid retrieval, metadata filters, and optional live pgvector."""

from __future__ import annotations

import os
import pathlib

import pytest

from autopipe_rag.ingest.embeddings import HashEmbedder
from autopipe_rag.ingest.pipeline import ingest_documents, load_markdown_directory
from autopipe_rag.retrieval.base import RetrievedChunk, rrf_fuse
from autopipe_rag.retrieval.pgvector_store import PgVectorStore
from autopipe_rag.retrieval.qdrant_store import QdrantStore

CORPUS_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_corpus"


def _make_hit(cid: str, dense: float | None = None, lexical: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id="d1",
        source_path="d1.md",
        section_heading="Sec",
        content="body",
        doc_type="project_doc",
        role_tags=["ai_engineering"],
        dense_score=dense,
        lexical_score=lexical,
    )


def test_rrf_fuse_promotes_shared_consensus_chunk():
    dense = [_make_hit("c_dense_only", dense=0.9), _make_hit("c_both", dense=0.8)]
    lexical = [_make_hit("c_lex_only", lexical=9.0), _make_hit("c_both", lexical=7.5)]
    fused = rrf_fuse(dense, lexical, top_k=3, rrf_k=60)
    assert fused[0].chunk_id == "c_both"
    assert fused[0].dense_score == 0.8
    assert fused[0].lexical_score == 7.5
    assert fused[0].rrf_score is not None and fused[0].rrf_score > 0


def test_qdrant_store_hybrid_search_and_filters():
    store = QdrantStore(embedding_dim=128, qdrant_path=":memory:", ledger_db_path=":memory:")
    store.initialize()
    embedder = HashEmbedder(dim=128)
    try:
        ingest_documents(store, embedder, load_markdown_directory(CORPUS_DIR))
        q = "Apache Kafka KRaft mode without ZooKeeper"
        q_emb = embedder.embed_query(q)

        dense_hits = store.search_dense(q_emb, top_k=5)
        lex_hits = store.search_lexical(q, top_k=5)
        hyb_hits = store.search_hybrid(q, q_emb, top_k=5)

        assert dense_hits and lex_hits and hyb_hits
        assert hyb_hits[0].chunk_id == "creatorpulse-marketpulse::marketpulse-analytics-kafka"

        # Role tag filter restricts results strictly to matching docs
        ai_only = store.search_hybrid(
            "Snowflake Airbyte",
            embedder.embed_query("Snowflake Airbyte"),
            top_k=5,
            role_tags=["ai_prompt_eval"],
        )
        assert all("ai_prompt_eval" in h.role_tags for h in ai_only)

        # doc_type filter restricts to story_bullet
        story_only = store.search_lexical(
            "Caleb University Azure", top_k=5, doc_type="story_bullet"
        )
        assert story_only and all(h.doc_type == "story_bullet" for h in story_only)
    finally:
        store.close()


def test_pgvector_filter_clause_builder():
    sql, params = PgVectorStore._filter_clauses(
        "project_doc", ["ai_engineering", "data_engineering"]
    )
    assert "d.is_active = TRUE" in sql
    assert "d.doc_type = %s" in sql
    assert "d.role_tags && %s::text[]" in sql
    assert params == ["project_doc", ["ai_engineering", "data_engineering"]]


@pytest.mark.skipif(
    not os.environ.get("RUN_PGVECTOR_TESTS"),
    reason="Set RUN_PGVECTOR_TESTS=1 with live PostgreSQL 17 + pgvector DATABASE_URL to run.",
)
def test_pgvector_live_roundtrip():
    db_url = os.environ["DATABASE_URL"]
    store = PgVectorStore(database_url=db_url, embedding_dim=384)
    store.initialize()
    embedder = HashEmbedder(dim=384)
    try:
        summary = ingest_documents(
            store, embedder, load_markdown_directory(CORPUS_DIR), prune_missing=True
        )
        assert summary.added + summary.updated + summary.skipped == 8
        assert store.stats().active_chunks == 28

        q = "Apache Kafka KRaft mode without ZooKeeper"
        hits = store.search_hybrid(q, embedder.embed_query(q), top_k=5)
        assert hits
        assert hits[0].chunk_id == "creatorpulse-marketpulse::marketpulse-analytics-kafka"
    finally:
        store.close()
