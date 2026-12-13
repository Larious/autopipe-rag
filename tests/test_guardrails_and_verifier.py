"""Tests for evidence-threshold abstention gate, citation verification, budget guard, and Claude client."""

from __future__ import annotations

from types import SimpleNamespace

from autopipe_rag.config import Settings
from autopipe_rag.generation.claude_client import ClaudeAnswerGenerator, GeneratedAnswer
from autopipe_rag.generation.verifier import check_evidence_gate, verify_citations
from autopipe_rag.ingest.chunker import parse_document
from autopipe_rag.ingest.embeddings import HashEmbedder
from autopipe_rag.ingest.pipeline import ingest_documents
from autopipe_rag.retrieval.base import QueryLogEntry, RetrievedChunk
from autopipe_rag.retrieval.qdrant_store import QdrantStore
from autopipe_rag.retrieval.reranker import NoOpReranker
from autopipe_rag.schemas import AnswerRequest, CitationOut
from autopipe_rag.service import RAGService


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="oriel-credit::collections",
        doc_id="oriel-credit",
        source_path="oriel.md",
        section_heading="Collections Call List",
        content="Top 130 calls cover GBP 126,577 at risk compared to GBP 52,428 called alphabetically.",
        doc_type="project_doc",
        role_tags=["data_engineering"],
        dense_score=0.82,
        rerank_score=0.91,
    )


def test_evidence_gate_blocks_low_scores_and_empty_hits():
    assert not check_evidence_gate(
        [], min_dense_score=0.58, min_rerank_score=0.05, reranked=True
    ).passed

    weak_rerank = _sample_chunk()
    weak_rerank.rerank_score = 0.01
    g1 = check_evidence_gate(
        [weak_rerank], min_dense_score=0.58, min_rerank_score=0.05, reranked=True
    )
    assert not g1.passed
    assert "cross-encoder" in g1.reason

    weak_dense = _sample_chunk()
    weak_dense.dense_score = 0.35
    g2 = check_evidence_gate(
        [weak_dense], min_dense_score=0.58, min_rerank_score=0.05, reranked=False
    )
    assert not g2.passed
    assert "dense" in g2.reason

    good = _sample_chunk()
    assert check_evidence_gate(
        [good], min_dense_score=0.58, min_rerank_score=0.05, reranked=True
    ).passed


def test_citation_verifier_passes_valid_and_rejects_hallucinations():
    chunk = _sample_chunk()

    ok = verify_citations(
        answer_text="Top 130 calls protect GBP 126,577 [oriel-credit::collections].",
        citations=[
            CitationOut(
                chunk_id="oriel-credit::collections",
                source_path="oriel.md",
                section_heading="Collections Call List",
                quote="Top 130 calls cover GBP 126,577 at risk",
            )
        ],
        retrieved_chunks=[chunk],
    )
    assert ok.passed
    assert len(ok.valid_citations) == 1

    # Hallucinated chunk ID
    bad_id = verify_citations(
        answer_text="Claim [fake-doc::missing].",
        citations=[
            CitationOut(
                chunk_id="fake-doc::missing", source_path="", section_heading="", quote="anything"
            )
        ],
        retrieved_chunks=[chunk],
    )
    assert not bad_id.passed
    assert any("Hallucinated chunk_id" in e for e in bad_id.errors)

    # Fabricated quote not present verbatim in chunk
    bad_quote = verify_citations(
        answer_text="Claim [oriel-credit::collections].",
        citations=[
            CitationOut(
                chunk_id="oriel-credit::collections",
                source_path="oriel.md",
                section_heading="Collections Call List",
                quote="Top 500 calls saved GBP 9,000,000 in Kubernetes",
            )
        ],
        retrieved_chunks=[chunk],
    )
    assert not bad_quote.passed
    assert any("not verified verbatim" in e for e in bad_quote.errors)


class _HallucinatingGenerator:
    provider_name = "mock-hallucinator"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="answered",
            answer="Built Rust microservices [nonexistent::chunk].",
            citations=[
                CitationOut(
                    chunk_id="nonexistent::chunk",
                    source_path="ghost.md",
                    section_heading="Ghost",
                    quote="Built Rust microservices",
                )
            ],
            provider=self.provider_name,
        )


def test_service_suppresses_unverified_generator_output_and_enforces_budget():
    settings = Settings(
        vector_backend="qdrant",
        qdrant_path=":memory:",
        ledger_db_path=":memory:",
        embedding_provider="hash",
        embedding_dim=128,
        reranker_enabled=False,
        evidence_min_dense_score=0.10,
        daily_budget_usd=0.05,
    )
    store = QdrantStore(embedding_dim=128, qdrant_path=":memory:", ledger_db_path=":memory:")
    svc = RAGService(
        settings=settings,
        store=store,
        embedder=HashEmbedder(dim=128),
        reranker=NoOpReranker(),
        generator=_HallucinatingGenerator(),
    )
    svc.startup()
    try:
        doc = parse_document(
            "x.md", "# X\n\n## Snowflake\nSnowflake dbt Airbyte pipeline.", doc_id="x"
        )
        ingest_documents(store, svc.embedder, [doc])

        # Hallucinated citation must be suppressed -> insufficient_evidence
        ans = svc.answer(AnswerRequest(query="Snowflake dbt Airbyte", mode="hybrid"))
        assert ans.status == "insufficient_evidence"
        assert ans.verification_passed is False
        assert ans.citations == []

        # Push spend over daily cap -> budget_exceeded
        store.log_query(
            QueryLogEntry(
                request_id="req_spend",
                endpoint="/v1/answer",
                query_text="expensive",
                retriever_mode="hybrid",
                top_dense_score=0.9,
                top_rerank_score=None,
                verdict="answered",
                cited_chunk_ids=[],
                latency_ms=10.0,
                estimated_cost_usd=0.10,
            )
        )
        blocked = svc.answer(AnswerRequest(query="Snowflake dbt Airbyte", mode="hybrid"))
        assert blocked.status == "budget_exceeded"
    finally:
        svc.shutdown()


def test_claude_generator_parses_fenced_json_and_handles_invalid_json():
    gen = ClaudeAnswerGenerator.__new__(ClaudeAnswerGenerator)
    gen.model = "claude-sonnet-4-20250514"
    gen.provider_name = "claude:test"

    def _fake_create(**_kwargs):
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=500, output_tokens=100),
            content=[
                SimpleNamespace(
                    type="text",
                    text=(
                        '```json\n{"status": "answered", '
                        '"answer": "Top 130 calls cover GBP 126,577 [oriel-credit::collections].", '
                        '"citations": [{"chunk_id": "oriel-credit::collections", '
                        '"quote": "Top 130 calls cover GBP 126,577 at risk"}]}\n```'
                    ),
                )
            ],
        )

    gen._client = SimpleNamespace(messages=SimpleNamespace(create=_fake_create))
    res = gen.generate("collections lift?", [_sample_chunk()])
    assert res.status == "answered"
    assert res.input_tokens == 500
    assert res.estimated_cost_usd > 0
    assert len(res.citations) == 1

    # Malformed JSON -> safe abstention
    def _bad_json(**_kwargs):
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text="not json at all")],
        )

    gen._client = SimpleNamespace(messages=SimpleNamespace(create=_bad_json))
    bad = gen.generate("collections lift?", [_sample_chunk()])
    assert bad.status == "insufficient_evidence"
    assert bad.citations == []
