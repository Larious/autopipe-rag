"""RAGService orchestrating ingestion, 4-mode retrieval, guardrails, generation, and telemetry."""

from __future__ import annotations

import pathlib
import time
import uuid

from autopipe_rag.config import Settings
from autopipe_rag.generation.claude_client import AnswerGenerator, create_generator
from autopipe_rag.generation.verifier import check_evidence_gate, verify_citations
from autopipe_rag.ingest.chunker import parse_document
from autopipe_rag.ingest.embeddings import Embedder, create_embedder
from autopipe_rag.ingest.pipeline import ingest_documents, load_markdown_directory
from autopipe_rag.retrieval.base import QueryLogEntry, RetrievedChunk, VectorStore
from autopipe_rag.retrieval.pgvector_store import PgVectorStore
from autopipe_rag.retrieval.qdrant_store import QdrantStore
from autopipe_rag.retrieval.reranker import Reranker, create_reranker
from autopipe_rag.schemas import (
    AnswerRequest,
    AnswerResponse,
    ConfidenceGateOut,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MatchRoleRequest,
    MatchRoleResponse,
    MetricsResponse,
    RequirementMatchOut,
    RetrievedChunkOut,
    RetrieveRequest,
    RetrieveResponse,
    UsageOut,
)


def create_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "pgvector":
        return PgVectorStore(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
    return QdrantStore(
        embedding_dim=settings.embedding_dim,
        collection_name=settings.qdrant_collection,
        qdrant_url=settings.qdrant_url,
        qdrant_path=settings.qdrant_path,
        ledger_db_path=settings.ledger_db_path,
    )


class RAGService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: AnswerGenerator | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or create_store(settings)
        self.embedder = embedder or create_embedder(
            provider=settings.embedding_provider,
            model_name=settings.embedding_model,
            dim=settings.embedding_dim,
        )
        self.reranker = reranker or create_reranker(
            enabled=settings.reranker_enabled,
            model_name=settings.reranker_model,
        )
        self.generator = generator or create_generator(
            provider=settings.llm_provider,
            api_key=settings.anthropic_api_key,
            model=settings.claude_model,
        )

    def startup(self) -> None:
        self.store.initialize()

    def shutdown(self) -> None:
        self.store.close()

    def ingest(self, req: IngestRequest) -> IngestResponse:
        parsed = []
        if req.directory:
            parsed.extend(load_markdown_directory(pathlib.Path(req.directory)))
        for item in req.documents:
            parsed.append(
                parse_document(
                    source_path=item.source_path,
                    raw_content=item.content,
                    doc_id=item.doc_id,
                    doc_type=item.doc_type,
                    role_tags=item.role_tags,
                )
            )
        summary = ingest_documents(
            self.store,
            self.embedder,
            parsed,
            prune_missing=req.prune_missing,
            max_chunk_words=self.settings.max_chunk_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        stats = self.store.stats()
        return IngestResponse(
            added=summary.added,
            updated=summary.updated,
            skipped=summary.skipped,
            deactivated=summary.deactivated,
            chunks_written=summary.chunks_written,
            active_documents=stats.active_documents,
            active_chunks=stats.active_chunks,
        )

    def retrieve_raw(
        self,
        query: str,
        top_k: int,
        mode: str = "hybrid_rerank",
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> tuple[list[RetrievedChunk], bool]:
        if mode == "lexical":
            return (
                self.store.search_lexical(
                    query_text=query,
                    top_k=top_k,
                    doc_type=doc_type,
                    role_tags=role_tags,
                ),
                False,
            )

        q_emb = self.embedder.embed_query(query)
        if mode == "dense":
            return (
                self.store.search_dense(
                    query_embedding=q_emb,
                    top_k=top_k,
                    doc_type=doc_type,
                    role_tags=role_tags,
                ),
                False,
            )

        if mode == "hybrid":
            return (
                self.store.search_hybrid(
                    query_text=query,
                    query_embedding=q_emb,
                    top_k=top_k,
                    rrf_k=self.settings.rrf_k,
                    doc_type=doc_type,
                    role_tags=role_tags,
                ),
                False,
            )

        # hybrid_rerank: over-fetch candidates via hybrid RRF, then cross-encoder rerank
        pool_k = max(top_k * 3, 12)
        candidates = self.store.search_hybrid(
            query_text=query,
            query_embedding=q_emb,
            top_k=pool_k,
            rrf_k=self.settings.rrf_k,
            doc_type=doc_type,
            role_tags=role_tags,
        )
        if self.reranker.enabled:
            return self.reranker.rerank(query, candidates, top_k=top_k), True
        return candidates[:top_k], False

    def retrieve(self, req: RetrieveRequest) -> RetrieveResponse:
        t0 = time.perf_counter()
        hits, _ = self.retrieve_raw(
            query=req.query,
            top_k=req.top_k,
            mode=req.mode,
            doc_type=req.doc_type,
            role_tags=req.role_tags,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrieveResponse(
            query=req.query,
            mode=req.mode,
            latency_ms=latency_ms,
            results=[
                RetrievedChunkOut(
                    chunk_id=h.chunk_id,
                    doc_id=h.doc_id,
                    source_path=h.source_path,
                    section_heading=h.section_heading,
                    content=h.content,
                    doc_type=h.doc_type,
                    role_tags=h.role_tags,
                    dense_score=h.dense_score,
                    lexical_score=h.lexical_score,
                    rrf_score=h.rrf_score,
                    rerank_score=h.rerank_score,
                    metadata=h.metadata,
                )
                for h in hits
            ],
        )

    def answer(self, req: AnswerRequest) -> AnswerResponse:
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:12]}"

        # Daily spend budget guard
        metrics = self.store.get_metrics()
        if metrics.today_spend_usd >= self.settings.daily_budget_usd:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            gate = ConfidenceGateOut(
                passed=False,
                reason=(
                    f"Daily spend cap reached (${metrics.today_spend_usd:.4f} / "
                    f"${self.settings.daily_budget_usd:.2f})."
                ),
                min_dense_threshold=self.settings.evidence_min_dense_score,
                min_rerank_threshold=self.settings.evidence_min_rerank_score,
            )
            self.store.log_query(
                QueryLogEntry(
                    request_id=request_id,
                    endpoint="/v1/answer",
                    query_text=req.query,
                    retriever_mode=req.mode,
                    top_dense_score=None,
                    top_rerank_score=None,
                    verdict="budget_exceeded",
                    cited_chunk_ids=[],
                    latency_ms=latency_ms,
                )
            )
            return AnswerResponse(
                request_id=request_id,
                status="budget_exceeded",
                answer="Daily API spend cap reached; request blocked by budget guard.",
                citations=[],
                verification_passed=False,
                confidence_gate=gate,
                usage=UsageOut(latency_ms=latency_ms, provider=self.generator.provider_name),
            )

        hits, reranked = self.retrieve_raw(
            query=req.query,
            top_k=req.top_k,
            mode=req.mode,
            doc_type=req.doc_type,
            role_tags=req.role_tags,
        )
        gate = check_evidence_gate(
            hits,
            min_dense_score=self.settings.evidence_min_dense_score,
            min_rerank_score=self.settings.evidence_min_rerank_score,
            reranked=reranked,
        )

        if not gate.passed:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.store.log_query(
                QueryLogEntry(
                    request_id=request_id,
                    endpoint="/v1/answer",
                    query_text=req.query,
                    retriever_mode=req.mode,
                    top_dense_score=gate.top_dense_score,
                    top_rerank_score=gate.top_rerank_score,
                    verdict="insufficient_evidence",
                    cited_chunk_ids=[],
                    latency_ms=latency_ms,
                )
            )
            return AnswerResponse(
                request_id=request_id,
                status="insufficient_evidence",
                answer=(
                    "Insufficient verified evidence in the indexed corpus to support a grounded "
                    f"answer. ({gate.reason})"
                ),
                citations=[],
                verification_passed=True,
                confidence_gate=gate,
                usage=UsageOut(latency_ms=latency_ms, provider="abstain_gate"),
            )

        gen = self.generator.generate(req.query, hits)
        if gen.status != "answered":
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.store.log_query(
                QueryLogEntry(
                    request_id=request_id,
                    endpoint="/v1/answer",
                    query_text=req.query,
                    retriever_mode=req.mode,
                    top_dense_score=gate.top_dense_score,
                    top_rerank_score=gate.top_rerank_score,
                    verdict="insufficient_evidence",
                    cited_chunk_ids=[],
                    latency_ms=latency_ms,
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                )
            )
            return AnswerResponse(
                request_id=request_id,
                status="insufficient_evidence",
                answer=gen.answer,
                citations=[],
                verification_passed=True,
                confidence_gate=gate,
                usage=UsageOut(
                    latency_ms=latency_ms,
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    provider=gen.provider,
                ),
            )

        ver = verify_citations(gen.answer, gen.citations, hits)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not ver.passed:
            self.store.log_query(
                QueryLogEntry(
                    request_id=request_id,
                    endpoint="/v1/answer",
                    query_text=req.query,
                    retriever_mode=req.mode,
                    top_dense_score=gate.top_dense_score,
                    top_rerank_score=gate.top_rerank_score,
                    verdict="insufficient_evidence",
                    cited_chunk_ids=[],
                    latency_ms=latency_ms,
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                )
            )
            return AnswerResponse(
                request_id=request_id,
                status="insufficient_evidence",
                answer=(
                    "Draft answer failed deterministic citation verification and was suppressed: "
                    + "; ".join(ver.errors)
                ),
                citations=[],
                verification_passed=False,
                confidence_gate=gate,
                usage=UsageOut(
                    latency_ms=latency_ms,
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                    provider=gen.provider,
                ),
            )

        self.store.log_query(
            QueryLogEntry(
                request_id=request_id,
                endpoint="/v1/answer",
                query_text=req.query,
                retriever_mode=req.mode,
                top_dense_score=gate.top_dense_score,
                top_rerank_score=gate.top_rerank_score,
                verdict="answered",
                cited_chunk_ids=[c.chunk_id for c in ver.valid_citations],
                latency_ms=latency_ms,
                input_tokens=gen.input_tokens,
                output_tokens=gen.output_tokens,
                estimated_cost_usd=gen.estimated_cost_usd,
            )
        )
        return AnswerResponse(
            request_id=request_id,
            status="answered",
            answer=gen.answer,
            citations=ver.valid_citations,
            verification_passed=True,
            confidence_gate=gate,
            usage=UsageOut(
                latency_ms=latency_ms,
                input_tokens=gen.input_tokens,
                output_tokens=gen.output_tokens,
                estimated_cost_usd=gen.estimated_cost_usd,
                provider=gen.provider,
            ),
        )

    def match_role(self, req: MatchRoleRequest) -> MatchRoleResponse:
        t0 = time.perf_counter()
        matches: list[RequirementMatchOut] = []
        matched_count = 0

        for criterion in req.requirements:
            ans = self.answer(
                AnswerRequest(
                    query=criterion,
                    top_k=req.top_k_per_req,
                    mode=req.mode,
                )
            )
            if ans.status == "answered":
                matched_count += 1
                matches.append(
                    RequirementMatchOut(
                        requirement=criterion,
                        status="matched",
                        top_dense_score=ans.confidence_gate.top_dense_score,
                        top_rerank_score=ans.confidence_gate.top_rerank_score,
                        evidence_summary=ans.answer,
                        citations=ans.citations,
                    )
                )
            else:
                matches.append(
                    RequirementMatchOut(
                        requirement=criterion,
                        status="gap",
                        top_dense_score=ans.confidence_gate.top_dense_score,
                        top_rerank_score=ans.confidence_gate.top_rerank_score,
                        evidence_summary=f"No verified corpus evidence ({ans.confidence_gate.reason})",
                        citations=[],
                    )
                )

        total = len(req.requirements)
        gap_count = total - matched_count
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return MatchRoleResponse(
            job_title=req.job_title,
            matched_count=matched_count,
            gap_count=gap_count,
            coverage_ratio=round(matched_count / total, 4) if total else 0.0,
            matches=matches,
            latency_ms=latency_ms,
        )

    def health(self) -> HealthResponse:
        st = self.store.stats()
        return HealthResponse(
            status="ok",
            backend=self.store.backend_name,
            embedding_provider=self.embedder.provider_name,
            llm_provider=self.generator.provider_name,
            active_documents=st.active_documents,
            active_chunks=st.active_chunks,
        )

    def metrics(self) -> MetricsResponse:
        m = self.store.get_metrics()
        st = self.store.stats()
        abstention_rate = (
            round(m.abstained_queries / m.total_queries, 4) if m.total_queries else 0.0
        )
        return MetricsResponse(
            total_queries=m.total_queries,
            answered_queries=m.answered_queries,
            abstained_queries=m.abstained_queries,
            abstention_rate=abstention_rate,
            p50_latency_ms=m.p50_latency_ms,
            p95_latency_ms=m.p95_latency_ms,
            today_spend_usd=m.today_spend_usd,
            daily_budget_usd=self.settings.daily_budget_usd,
            active_documents=st.active_documents,
            active_chunks=st.active_chunks,
        )
