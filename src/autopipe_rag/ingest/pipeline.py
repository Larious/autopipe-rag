"""SHA-256 idempotent document ingestion pipeline."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

from autopipe_rag.ingest.chunker import ParsedDocument, chunk_document, parse_document
from autopipe_rag.ingest.embeddings import Embedder
from autopipe_rag.retrieval.base import ChunkRecord, VectorStore


@dataclass
class IngestSummary:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    deactivated: int = 0
    chunks_written: int = 0


def load_markdown_directory(directory: pathlib.Path) -> list[ParsedDocument]:
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")
    docs: list[ParsedDocument] = []
    for md_path in sorted(directory.rglob("*.md")):
        rel = md_path.relative_to(directory).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        docs.append(parse_document(source_path=rel, raw_content=raw))
    return docs


def ingest_documents(
    store: VectorStore,
    embedder: Embedder,
    documents: list[ParsedDocument],
    *,
    prune_missing: bool = False,
    max_chunk_words: int = 240,
    overlap_words: int = 35,
) -> IngestSummary:
    """Upsert changed/new docs by SHA-256, skip unchanged docs, and optionally tombstone deletions."""
    summary = IngestSummary()
    existing = store.get_document_hashes()
    seen_paths: set[str] = set()

    for doc in documents:
        seen_paths.add(doc.source_path)
        prev = existing.get(doc.source_path)
        if prev is not None:
            _prev_id, prev_hash, prev_active = prev
            if prev_hash == doc.content_sha256 and prev_active:
                summary.skipped += 1
                continue
            summary.updated += 1
        else:
            summary.added += 1

        drafts = chunk_document(doc, max_words=max_chunk_words, overlap_words=overlap_words)
        texts = [f"{d.section_heading}\n{d.content}" for d in drafts]
        vectors = embedder.embed_documents(texts)

        records = [
            ChunkRecord(
                chunk_id=draft.chunk_id,
                doc_id=draft.doc_id,
                chunk_index=draft.chunk_index,
                source_path=doc.source_path,
                section_heading=draft.section_heading,
                content=draft.content,
                token_count=draft.token_count,
                doc_type=doc.doc_type,
                role_tags=doc.role_tags,
                embedding=vec,
                metadata=draft.metadata,
            )
            for draft, vec in zip(drafts, vectors, strict=True)
        ]
        store.upsert_document(
            doc_id=doc.doc_id,
            source_path=doc.source_path,
            content_sha256=doc.content_sha256,
            doc_type=doc.doc_type,
            role_tags=doc.role_tags,
            chunks=records,
        )
        summary.chunks_written += len(records)

    if prune_missing:
        for old_path, (_old_id, _old_hash, is_active) in existing.items():
            if is_active and old_path not in seen_paths:
                store.deactivate_document(old_path)
                summary.deactivated += 1

    return summary
