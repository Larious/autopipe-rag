"""VectorStore protocol, core records, and shared Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    source_path: str
    section_heading: str
    content: str
    token_count: int
    doc_type: str
    role_tags: list[str]
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source_path: str
    section_heading: str
    content: str
    doc_type: str
    role_tags: list[str]
    dense_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryLogEntry:
    request_id: str
    endpoint: str
    query_text: str
    retriever_mode: str
    top_dense_score: float | None
    top_rerank_score: float | None
    verdict: str
    cited_chunk_ids: list[str]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class StoreStats:
    active_documents: int
    active_chunks: int


@dataclass
class MetricsSummary:
    total_queries: int
    answered_queries: int
    abstained_queries: int
    p50_latency_ms: float
    p95_latency_ms: float
    today_spend_usd: float


class VectorStore(Protocol):
    backend_name: str

    def initialize(self) -> None: ...

    def close(self) -> None: ...

    def get_document_hashes(self) -> dict[str, tuple[str, str, bool]]:
        """Return mapping of source_path -> (doc_id, content_sha256, is_active)."""
        ...

    def upsert_document(
        self,
        doc_id: str,
        source_path: str,
        content_sha256: str,
        doc_type: str,
        role_tags: list[str],
        chunks: list[ChunkRecord],
    ) -> None: ...

    def deactivate_document(self, source_path: str) -> None: ...

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def search_lexical(
        self,
        query_text: str,
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def search_hybrid(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int,
        rrf_k: int = 60,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def stats(self) -> StoreStats: ...

    def log_query(self, entry: QueryLogEntry) -> None: ...

    def get_metrics(self) -> MetricsSummary: ...


def rrf_fuse(
    dense_hits: list[RetrievedChunk],
    lexical_hits: list[RetrievedChunk],
    top_k: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion merging dense and lexical rankings while keeping component scores."""
    merged: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        merged[hit.chunk_id] = RetrievedChunk(
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            source_path=hit.source_path,
            section_heading=hit.section_heading,
            content=hit.content,
            doc_type=hit.doc_type,
            role_tags=list(hit.role_tags),
            dense_score=hit.dense_score,
            lexical_score=hit.lexical_score,
            metadata=dict(hit.metadata),
        )

    for rank, hit in enumerate(lexical_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        if hit.chunk_id in merged:
            merged[hit.chunk_id].lexical_score = hit.lexical_score
        else:
            merged[hit.chunk_id] = RetrievedChunk(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                source_path=hit.source_path,
                section_heading=hit.section_heading,
                content=hit.content,
                doc_type=hit.doc_type,
                role_tags=list(hit.role_tags),
                dense_score=hit.dense_score,
                lexical_score=hit.lexical_score,
                metadata=dict(hit.metadata),
            )

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    out: list[RetrievedChunk] = []
    for cid, rrf_score in ranked:
        item = merged[cid]
        item.rrf_score = round(rrf_score, 6)
        out.append(item)
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)
