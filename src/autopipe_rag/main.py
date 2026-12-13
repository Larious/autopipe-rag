"""FastAPI microservice exposing hybrid RAG ingestion, retrieval, grounded Q&A, and role matching."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from autopipe_rag.config import Settings
from autopipe_rag.schemas import (
    AnswerRequest,
    AnswerResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MatchRoleRequest,
    MatchRoleResponse,
    MetricsResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from autopipe_rag.service import RAGService


def create_app(
    settings: Settings | None = None,
    service: RAGService | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    svc = service or RAGService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        svc.startup()
        try:
            yield
        finally:
            svc.shutdown()

    app = FastAPI(
        title="AutoPipe RAG API",
        version="0.1.0",
        description=(
            "Production-style FastAPI hybrid RAG service (PostgreSQL pgvector + Qdrant adapter) "
            "with SHA-256 idempotent ingestion, Reciprocal Rank Fusion, cross-encoder reranking, "
            "evidence-threshold abstention gates, and deterministic citation verification."
        ),
        lifespan=lifespan,
    )
    app.state.rag_service = svc

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        return svc.health()

    @app.get("/v1/metrics", response_model=MetricsResponse, tags=["ops"])
    def metrics() -> MetricsResponse:
        return svc.metrics()

    @app.post("/v1/ingest", response_model=IngestResponse, tags=["rag"])
    def ingest(req: IngestRequest) -> IngestResponse:
        if not req.directory and not req.documents:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'directory' or a non-empty 'documents' list.",
            )
        try:
            return svc.ingest(req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/retrieve", response_model=RetrieveResponse, tags=["rag"])
    def retrieve(req: RetrieveRequest) -> RetrieveResponse:
        return svc.retrieve(req)

    @app.post("/v1/answer", response_model=AnswerResponse, tags=["rag"])
    def answer(req: AnswerRequest) -> AnswerResponse:
        return svc.answer(req)

    @app.post("/v1/match-role", response_model=MatchRoleResponse, tags=["rag"])
    def match_role(req: MatchRoleRequest) -> MatchRoleResponse:
        return svc.match_role(req)

    return app


app = create_app()
