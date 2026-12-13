"""FastAPI integration tests covering all HTTP endpoints, error handling, and role matching."""

from __future__ import annotations

import pathlib

from fastapi.testclient import TestClient

from autopipe_rag.config import Settings
from autopipe_rag.generation.claude_client import ExtractiveGroundedGenerator
from autopipe_rag.ingest.embeddings import HashEmbedder
from autopipe_rag.main import create_app
from autopipe_rag.retrieval.qdrant_store import QdrantStore
from autopipe_rag.retrieval.reranker import NoOpReranker
from autopipe_rag.service import RAGService

CORPUS_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_corpus"


def _build_test_client() -> TestClient:
    settings = Settings(
        vector_backend="qdrant",
        qdrant_path=":memory:",
        ledger_db_path=":memory:",
        embedding_provider="hash",
        embedding_dim=128,
        reranker_enabled=False,
        llm_provider="extractive",
        evidence_min_dense_score=0.22,
    )
    svc = RAGService(
        settings=settings,
        store=QdrantStore(embedding_dim=128, qdrant_path=":memory:", ledger_db_path=":memory:"),
        embedder=HashEmbedder(dim=128),
        reranker=NoOpReranker(),
        generator=ExtractiveGroundedGenerator(),
    )
    return TestClient(create_app(settings=settings, service=svc))


def test_full_api_lifecycle():
    with _build_test_client() as client:
        # 1. Health check before ingest
        h0 = client.get("/health")
        assert h0.status_code == 200
        assert h0.json()["active_chunks"] == 0

        # 2. Validation & 404 errors on /v1/ingest
        assert client.post("/v1/ingest", json={}).status_code == 422
        assert client.post("/v1/ingest", json={"directory": "does/not/exist"}).status_code == 404

        # 3. Ingest full sample corpus
        ing = client.post("/v1/ingest", json={"directory": str(CORPUS_DIR)})
        assert ing.status_code == 200
        body = ing.json()
        assert body["added"] == 8
        assert body["active_chunks"] == 28

        # 4. Retrieve across modes
        for mode in ("dense", "lexical", "hybrid", "hybrid_rerank"):
            ret = client.post(
                "/v1/retrieve",
                json={"query": "Snowflake dbt Core star schema roles", "top_k": 3, "mode": mode},
            )
            assert ret.status_code == 200
            assert len(ret.json()["results"]) >= 1

        # 5. Grounded answer with verified citations
        ans = client.post(
            "/v1/answer",
            json={
                "query": "How does CreatorPulse use write_pandas and Snowflake roles?",
                "mode": "hybrid",
            },
        )
        assert ans.status_code == 200
        ab = ans.json()
        assert ab["status"] == "answered"
        assert ab["verification_passed"] is True
        assert len(ab["citations"]) >= 1

        # 6. Abstention on out-of-scope query
        abstain = client.post(
            "/v1/answer",
            json={"query": "Solidity Foundry smart contract audits on Ethereum", "mode": "hybrid"},
        )
        assert abstain.status_code == 200
        assert abstain.json()["status"] == "insufficient_evidence"
        assert abstain.json()["citations"] == []

        # 7. Role matcher distinguishes matched requirements vs genuine gaps
        mr = client.post(
            "/v1/match-role",
            json={
                "job_title": "AI & Data Engineer",
                "requirements": [
                    "Snowflake and dbt Core data warehousing",
                    "Apache Kafka KRaft streaming with PySpark",
                    "Solidity Foundry smart contracts on Ethereum mainnet",
                ],
                "mode": "hybrid",
            },
        )
        assert mr.status_code == 200
        mb = mr.json()
        assert mb["matched_count"] == 2
        assert mb["gap_count"] == 1
        assert mb["matches"][2]["status"] == "gap"

        # 8. Metrics endpoint reflects telemetry
        met = client.get("/v1/metrics")
        assert met.status_code == 200
        assert met.json()["total_queries"] >= 5
        assert met.json()["abstained_queries"] >= 2
