"""PostgreSQL 17 + pgvector hybrid store (HNSW cosine + tsvector GIN + SQL RRF)."""

from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from autopipe_rag.retrieval.base import (
    ChunkRecord,
    MetricsSummary,
    QueryLogEntry,
    RetrievedChunk,
    StoreStats,
    percentile,
)

SCHEMA_SQL_PATH = pathlib.Path(__file__).resolve().parents[3] / "sql" / "001_init.sql"


class PgVectorStore:
    """Production PostgreSQL 17 + pgvector backend with native hybrid RRF SQL."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self.backend_name = "pgvector"
        self._conn: psycopg.Connection[Any] | None = None

    def _get_conn(self) -> psycopg.Connection[Any]:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self.database_url, autocommit=False)
            register_vector(self._conn)
        return self._conn

    def initialize(self) -> None:
        conn = psycopg.connect(self.database_url, autocommit=True)
        try:
            sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
            if self.embedding_dim != 384:
                sql = sql.replace("vector(384)", f"vector({self.embedding_dim})")
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()
        self._get_conn()

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
            self._conn = None

    def get_document_hashes(self) -> dict[str, tuple[str, str, bool]]:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT source_path, doc_id, content_sha256, is_active FROM documents")
            return {row[0]: (row[1], row[2], bool(row[3])) for row in cur.fetchall()}

    def upsert_document(
        self,
        doc_id: str,
        source_path: str,
        content_sha256: str,
        doc_type: str,
        role_tags: list[str],
        chunks: list[ChunkRecord],
    ) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (doc_id, source_path, content_sha256, doc_type, role_tags, is_active, updated_at)
                VALUES (%s, %s, %s, %s, %s, TRUE, NOW())
                ON CONFLICT (source_path) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id,
                    content_sha256 = EXCLUDED.content_sha256,
                    doc_type = EXCLUDED.doc_type,
                    role_tags = EXCLUDED.role_tags,
                    is_active = TRUE,
                    updated_at = NOW()
                """,
                (doc_id, source_path, content_sha256, doc_type, role_tags),
            )
            cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
            for ch in chunks:
                cur.execute(
                    """
                    INSERT INTO chunks
                        (chunk_id, doc_id, chunk_index, section_heading, content, token_count, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.chunk_index,
                        ch.section_heading,
                        ch.content,
                        ch.token_count,
                        json.dumps(ch.metadata),
                        ch.embedding,
                    ),
                )
        conn.commit()

    def deactivate_document(self, source_path: str) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET is_active = FALSE, updated_at = NOW() WHERE source_path = %s",
                (source_path,),
            )
        conn.commit()

    @staticmethod
    def _filter_clauses(
        doc_type: str | None,
        role_tags: list[str] | None,
    ) -> tuple[str, list[Any]]:
        clauses = ["d.is_active = TRUE"]
        params: list[Any] = []
        if doc_type:
            clauses.append("d.doc_type = %s")
            params.append(doc_type)
        if role_tags:
            clauses.append("d.role_tags && %s::text[]")
            params.append(role_tags)
        return " AND ".join(clauses), params

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        where_sql, filter_params = self._filter_clauses(doc_type, role_tags)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, d.source_path, c.section_heading, c.content,
                   d.doc_type, d.role_tags, c.metadata,
                   1.0 - (c.embedding <=> %s::vector) AS dense_score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, [query_embedding, *filter_params, query_embedding, top_k])
            return [
                RetrievedChunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    source_path=r[2],
                    section_heading=r[3],
                    content=r[4],
                    doc_type=r[5],
                    role_tags=list(r[6] or []),
                    metadata=dict(r[7] or {}),
                    dense_score=round(float(r[8]), 6),
                )
                for r in cur.fetchall()
            ]

    def search_lexical(
        self,
        query_text: str,
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        where_sql, filter_params = self._filter_clauses(doc_type, role_tags)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, d.source_path, c.section_heading, c.content,
                   d.doc_type, d.role_tags, c.metadata,
                   ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)) AS lexical_score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {where_sql}
              AND c.tsv @@ websearch_to_tsquery('english', %s)
            ORDER BY lexical_score DESC
            LIMIT %s
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, [query_text, *filter_params, query_text, top_k])
            return [
                RetrievedChunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    source_path=r[2],
                    section_heading=r[3],
                    content=r[4],
                    doc_type=r[5],
                    role_tags=list(r[6] or []),
                    metadata=dict(r[7] or {}),
                    lexical_score=round(float(r[8]), 6),
                )
                for r in cur.fetchall()
            ]

    def search_hybrid(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int,
        rrf_k: int = 60,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Single-query PostgreSQL CTE combining pgvector HNSW + tsvector GIN via RRF."""
        where_sql, filter_params = self._filter_clauses(doc_type, role_tags)
        pool_k = max(top_k * 3, 20)
        sql = f"""
            WITH dense AS (
                SELECT c.chunk_id,
                       1.0 - (c.embedding <=> %s::vector) AS dense_score,
                       ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS dense_rank
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE {where_sql}
                LIMIT %s
            ),
            lexical AS (
                SELECT c.chunk_id,
                       ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)) AS lexical_score,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)) DESC
                       ) AS lexical_rank
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE {where_sql}
                  AND c.tsv @@ websearch_to_tsquery('english', %s)
                LIMIT %s
            ),
            fused AS (
                SELECT COALESCE(dense.chunk_id, lexical.chunk_id) AS chunk_id,
                       dense.dense_score,
                       lexical.lexical_score,
                       COALESCE(1.0 / (%s + dense.dense_rank), 0.0)
                         + COALESCE(1.0 / (%s + lexical.lexical_rank), 0.0) AS rrf_score
                FROM dense
                FULL OUTER JOIN lexical ON dense.chunk_id = lexical.chunk_id
            )
            SELECT c.chunk_id, c.doc_id, d.source_path, c.section_heading, c.content,
                   d.doc_type, d.role_tags, c.metadata,
                   f.dense_score, f.lexical_score, f.rrf_score
            FROM fused f
            JOIN chunks c ON c.chunk_id = f.chunk_id
            JOIN documents d ON d.doc_id = c.doc_id
            ORDER BY f.rrf_score DESC
            LIMIT %s
        """
        params: list[Any] = [
            query_embedding,
            query_embedding,
            *filter_params,
            pool_k,
            query_text,
            query_text,
            *filter_params,
            query_text,
            pool_k,
            rrf_k,
            rrf_k,
            top_k,
        ]
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                RetrievedChunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    source_path=r[2],
                    section_heading=r[3],
                    content=r[4],
                    doc_type=r[5],
                    role_tags=list(r[6] or []),
                    metadata=dict(r[7] or {}),
                    dense_score=round(float(r[8]), 6) if r[8] is not None else None,
                    lexical_score=round(float(r[9]), 6) if r[9] is not None else None,
                    rrf_score=round(float(r[10]), 6),
                )
                for r in cur.fetchall()
            ]

    def stats(self) -> StoreStats:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents WHERE is_active = TRUE")
            docs = int(cur.fetchone()[0])
            cur.execute(
                """
                SELECT COUNT(*) FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE d.is_active = TRUE
                """
            )
            chunks = int(cur.fetchone()[0])
        return StoreStats(active_documents=docs, active_chunks=chunks)

    def log_query(self, entry: QueryLogEntry) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_logs (
                    request_id, endpoint, query_text, retriever_mode,
                    top_dense_score, top_rerank_score, verdict, cited_chunk_ids,
                    latency_ms, input_tokens, output_tokens, estimated_cost_usd
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    entry.request_id,
                    entry.endpoint,
                    entry.query_text,
                    entry.retriever_mode,
                    entry.top_dense_score,
                    entry.top_rerank_score,
                    entry.verdict,
                    entry.cited_chunk_ids,
                    entry.latency_ms,
                    entry.input_tokens,
                    entry.output_tokens,
                    entry.estimated_cost_usd,
                ),
            )
        conn.commit()

    def get_metrics(self) -> MetricsSummary:
        conn = self._get_conn()
        today_utc = datetime.now(UTC).date()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT verdict, latency_ms, estimated_cost_usd, created_at FROM query_logs"
            )
            rows = cur.fetchall()
        latencies = [float(r[1]) for r in rows]
        answered = sum(1 for r in rows if r[0] == "answered")
        abstained = sum(1 for r in rows if r[0] == "insufficient_evidence")
        today_spend = sum(float(r[2]) for r in rows if r[3].date() == today_utc)
        return MetricsSummary(
            total_queries=len(rows),
            answered_queries=answered,
            abstained_queries=abstained,
            p50_latency_ms=percentile(latencies, 50),
            p95_latency_ms=percentile(latencies, 95),
            today_spend_usd=round(today_spend, 6),
        )
