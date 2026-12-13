"""Tests for heading-aware Markdown chunking and SHA-256 idempotent ingestion."""

from __future__ import annotations

import pathlib

from autopipe_rag.ingest.chunker import chunk_document, parse_document
from autopipe_rag.ingest.embeddings import HashEmbedder
from autopipe_rag.ingest.pipeline import ingest_documents, load_markdown_directory
from autopipe_rag.retrieval.qdrant_store import QdrantStore

CORPUS_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_corpus"


def test_parse_frontmatter_and_heading_chunks():
    raw = """---
doc_id: demo-doc
doc_type: project_doc
role_tags: [ai_engineering, data_engineering]
---
# Demo Title

## Section One
First section content with Snowflake and dbt Core.

## Section Two
Second section content with FastAPI and pgvector.
"""
    doc = parse_document("demo.md", raw)
    assert doc.doc_id == "demo-doc"
    assert doc.doc_type == "project_doc"
    assert doc.role_tags == ["ai_engineering", "data_engineering"]
    assert doc.title == "Demo Title"

    chunks = chunk_document(doc)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "demo-doc::section-one"
    assert chunks[1].chunk_id == "demo-doc::section-two"


def test_long_section_window_overlap():
    words = " ".join(f"word{i}" for i in range(120))
    doc = parse_document("long.md", f"# Big\n\n## Long Section\n{words}", doc_id="long")
    chunks = chunk_document(doc, max_words=50, overlap_words=10)
    assert len(chunks) == 3
    assert chunks[0].chunk_id.endswith("-0")
    assert chunks[1].chunk_id.endswith("-1")
    # Overlap check: tail of chunk 0 appears at head of chunk 1
    tail = chunks[0].content.split()[-10:]
    head = chunks[1].content.split()[:10]
    assert tail == head


def test_sha256_idempotent_ingestion_update_and_prune(tmp_path: pathlib.Path):
    doc_a = tmp_path / "a.md"
    doc_b = tmp_path / "b.md"
    doc_a.write_text("# A\n\n## Alpha\nKafka KRaft streaming pipeline.", encoding="utf-8")
    doc_b.write_text("# B\n\n## Beta\nClickHouse data contracts.", encoding="utf-8")

    store = QdrantStore(embedding_dim=128, qdrant_path=":memory:", ledger_db_path=":memory:")
    store.initialize()
    embedder = HashEmbedder(dim=128)
    try:
        # 1. Initial ingest adds both
        s1 = ingest_documents(
            store, embedder, load_markdown_directory(tmp_path), prune_missing=True
        )
        assert (s1.added, s1.updated, s1.skipped, s1.deactivated) == (2, 0, 0, 0)
        assert store.stats().active_documents == 2

        # 2. Re-ingest with no changes skips both (0 chunks written)
        s2 = ingest_documents(
            store, embedder, load_markdown_directory(tmp_path), prune_missing=True
        )
        assert (s2.added, s2.updated, s2.skipped, s2.chunks_written) == (0, 0, 2, 0)

        # 3. Modify only a.md -> updates 1, skips 1
        doc_a.write_text("# A\n\n## Alpha\nUpdated Kafka KRaft + PySpark.", encoding="utf-8")
        s3 = ingest_documents(
            store, embedder, load_markdown_directory(tmp_path), prune_missing=True
        )
        assert (s3.added, s3.updated, s3.skipped) == (0, 1, 1)

        # 4. Delete b.md with prune_missing=True -> deactivates b.md and removes from search
        doc_b.unlink()
        s4 = ingest_documents(
            store, embedder, load_markdown_directory(tmp_path), prune_missing=True
        )
        assert (s4.skipped, s4.deactivated) == (1, 1)
        assert store.stats().active_documents == 1
        hits = store.search_lexical("ClickHouse data contracts", top_k=5)
        assert hits == []
    finally:
        store.close()


def test_sample_corpus_loads_cleanly():
    docs = load_markdown_directory(CORPUS_DIR)
    assert len(docs) == 8
    chunks = [c for d in docs for c in chunk_document(d)]
    assert len(chunks) == 28
    # All chunk IDs must be unique
    assert len({c.chunk_id for c in chunks}) == len(chunks)
