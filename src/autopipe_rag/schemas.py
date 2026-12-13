"""Strict Pydantic v2 request and response schemas for the AutoPipe RAG API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrieverMode = Literal["dense", "lexical", "hybrid", "hybrid_rerank"]


class IngestDocumentInput(BaseModel):
    doc_id: str | None = Field(default=None, description="Optional stable document identifier.")
    source_path: str = Field(..., min_length=1, description="Logical source path or URI.")
    content: str = Field(..., min_length=1, description="Raw Markdown or text content.")
    doc_type: str = Field(default="project_doc", description="Document category.")
    role_tags: list[str] = Field(default_factory=list, description="Target role tags.")


class IngestRequest(BaseModel):
    directory: str | None = Field(
        default=None,
        description="Optional server-side directory of Markdown files to ingest.",
    )
    documents: list[IngestDocumentInput] = Field(
        default_factory=list,
        description="Direct document payloads to ingest.",
    )
    prune_missing: bool = Field(
        default=False,
        description="When ingesting a directory, mark missing prior docs inactive.",
    )


class IngestResponse(BaseModel):
    added: int
    updated: int
    skipped: int
    deactivated: int
    chunks_written: int
    active_documents: int
    active_chunks: int


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrieverMode = Field(default="hybrid_rerank")
    doc_type: str | None = Field(default=None)
    role_tags: list[str] | None = Field(default=None)


class RetrievedChunkOut(BaseModel):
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
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    query: str
    mode: RetrieverMode
    latency_ms: float
    results: list[RetrievedChunkOut]


class CitationOut(BaseModel):
    chunk_id: str
    source_path: str
    section_heading: str
    quote: str


class ConfidenceGateOut(BaseModel):
    passed: bool
    reason: str
    top_dense_score: float | None = None
    top_rerank_score: float | None = None
    min_dense_threshold: float
    min_rerank_threshold: float


class UsageOut(BaseModel):
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str


class AnswerRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: RetrieverMode = Field(default="hybrid_rerank")
    doc_type: str | None = Field(default=None)
    role_tags: list[str] | None = Field(default=None)


class AnswerResponse(BaseModel):
    request_id: str
    status: Literal["answered", "insufficient_evidence", "budget_exceeded"]
    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    verification_passed: bool
    confidence_gate: ConfidenceGateOut
    usage: UsageOut


class MatchRoleRequest(BaseModel):
    job_title: str = Field(..., min_length=2, max_length=200)
    requirements: list[str] = Field(..., min_length=1, max_length=20)
    top_k_per_req: int = Field(default=3, ge=1, le=10)
    mode: RetrieverMode = Field(default="hybrid_rerank")


class RequirementMatchOut(BaseModel):
    requirement: str
    status: Literal["matched", "gap"]
    top_dense_score: float | None = None
    top_rerank_score: float | None = None
    evidence_summary: str
    citations: list[CitationOut] = Field(default_factory=list)


class MatchRoleResponse(BaseModel):
    job_title: str
    matched_count: int
    gap_count: int
    coverage_ratio: float
    matches: list[RequirementMatchOut]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    backend: str
    embedding_provider: str
    llm_provider: str
    active_documents: int
    active_chunks: int


class MetricsResponse(BaseModel):
    total_queries: int
    answered_queries: int
    abstained_queries: int
    abstention_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    today_spend_usd: float
    daily_budget_usd: float
    active_documents: int
    active_chunks: int
