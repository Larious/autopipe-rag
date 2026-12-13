"""Qdrant vector store (server or local embedded mode) + SQLite SHA-256 ledger + BM25 + RRF."""

from __future__ import annotations

import json
import pathlib
import re
import sqlite3
import uuid
from datetime import UTC, datetime

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from autopipe_rag.retrieval.base import (
    ChunkRecord,
    MetricsSummary,
    QueryLogEntry,
    RetrievedChunk,
    StoreStats,
    percentile,
    rrf_fuse,
)

BM25_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+")


def _tokenize_bm25(text: str) -> list[str]:
    return BM25_TOKEN_RE.findall(text.lower())


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    """Qdrant vector backend supporting both HTTP server and zero-Docker local embedded mode."""

    def __init__(
        self,
        embedding_dim: int = 384,
        collection_name: str = "autopipe_chunks",
        qdrant_url: str = "",
        qdrant_path: str = "data/qdrant",
        ledger_db_path: str = "data/ledger.db",
    ) -> None:
        self.embedding_dim = embedding_dim
        self.collection_name = collection_name
        self.qdrant_url = qdrant_url.strip()
        self.qdrant_path = qdrant_path
        self.ledger_db_path = ledger_db_path
        self.backend_name = "qdrant-server" if self.qdrant_url else "qdrant-embedded"
        self._client: QdrantClient | None = None
        self._db: sqlite3.Connection | None = None

    def initialize(self) -> None:
        if self.qdrant_url:
            self._client = QdrantClient(url=self.qdrant_url)
        elif self.qdrant_path == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            pathlib.Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=self.qdrant_path)

        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection_name not in existing:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
            )

        if self.ledger_db_path != ":memory:":
            pathlib.Path(self.ledger_db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.ledger_db_path, check_same_thread=False)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id         TEXT PRIMARY KEY,
                source_path    TEXT NOT NULL UNIQUE,
                content_sha256 TEXT NOT NULL,
                doc_type       TEXT NOT NULL,
                role_tags_json TEXT NOT NULL,
                is_active      INTEGER NOT NULL DEFAULT 1,
                updated_at     TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id        TEXT PRIMARY KEY,
                doc_id          TEXT NOT NULL,
                chunk_index     INTEGER NOT NULL,
                source_path     TEXT NOT NULL,
                section_heading TEXT NOT NULL,
                content         TEXT NOT NULL,
                token_count     INTEGER NOT NULL,
                doc_type        TEXT NOT NULL,
                role_tags_json  TEXT NOT NULL,
                metadata_json   TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS query_logs (
                request_id          TEXT PRIMARY KEY,
                endpoint            TEXT NOT NULL,
                query_text          TEXT NOT NULL,
                retriever_mode      TEXT NOT NULL,
                top_dense_score     REAL,
                top_rerank_score    REAL,
                verdict             TEXT NOT NULL,
                cited_chunk_ids     TEXT NOT NULL,
                latency_ms          REAL NOT NULL,
                input_tokens        INTEGER NOT NULL DEFAULT 0,
                output_tokens       INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd  REAL NOT NULL DEFAULT 0.0,
                created_at          TEXT NOT NULL
            );
            """
        )
        self._db.commit()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._db is not None:
            self._db.close()
            self._db = None

    def _require_ready(self) -> tuple[QdrantClient, sqlite3.Connection]:
        if self._client is None or self._db is None:
            self.initialize()
        assert self._client is not None and self._db is not None
        return self._client, self._db

    def get_document_hashes(self) -> dict[str, tuple[str, str, bool]]:
        _, db = self._require_ready()
        rows = db.execute(
            "SELECT source_path, doc_id, content_sha256, is_active FROM documents"
        ).fetchall()
        return {r[0]: (r[1], r[2], bool(r[3])) for r in rows}

    def upsert_document(
        self,
        doc_id: str,
        source_path: str,
        content_sha256: str,
        doc_type: str,
        role_tags: list[str],
        chunks: list[ChunkRecord],
    ) -> None:
        client, db = self._require_ready()
        now = datetime.now(UTC).isoformat()

        # Remove old Qdrant points for this doc_id before upserting updated chunks
        old_ids = [
            _chunk_uuid(r[0])
            for r in db.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ? OR source_path = ?",
                (doc_id, source_path),
            ).fetchall()
        ]
        if old_ids:
            client.delete(collection_name=self.collection_name, points_selector=old_ids)

        db.execute(
            """
            INSERT INTO documents
                (doc_id, source_path, content_sha256, doc_type, role_tags_json, is_active, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                doc_id = excluded.doc_id,
                content_sha256 = excluded.content_sha256,
                doc_type = excluded.doc_type,
                role_tags_json = excluded.role_tags_json,
                is_active = 1,
                updated_at = excluded.updated_at
            """,
            (doc_id, source_path, content_sha256, doc_type, json.dumps(role_tags), now),
        )
        db.execute("DELETE FROM chunks WHERE doc_id = ? OR source_path = ?", (doc_id, source_path))

        points: list[PointStruct] = []
        for ch in chunks:
            db.execute(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_index, source_path, section_heading,
                    content, token_count, doc_type, role_tags_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch.chunk_id,
                    ch.doc_id,
                    ch.chunk_index,
                    ch.source_path,
                    ch.section_heading,
                    ch.content,
                    ch.token_count,
                    ch.doc_type,
                    json.dumps(ch.role_tags),
                    json.dumps(ch.metadata),
                ),
            )
            points.append(
                PointStruct(
                    id=_chunk_uuid(ch.chunk_id),
                    vector=ch.embedding,
                    payload={
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "source_path": ch.source_path,
                        "section_heading": ch.section_heading,
                        "content": ch.content,
                        "doc_type": ch.doc_type,
                        "role_tags": ch.role_tags,
                        "metadata": ch.metadata,
                        "is_active": True,
                    },
                )
            )
        if points:
            client.upsert(collection_name=self.collection_name, points=points)
        db.commit()

    def deactivate_document(self, source_path: str) -> None:
        client, db = self._require_ready()
        now = datetime.now(UTC).isoformat()
        old_ids = [
            _chunk_uuid(r[0])
            for r in db.execute(
                "SELECT chunk_id FROM chunks WHERE source_path = ?", (source_path,)
            ).fetchall()
        ]
        if old_ids:
            client.delete(collection_name=self.collection_name, points_selector=old_ids)
        db.execute(
            "UPDATE documents SET is_active = 0, updated_at = ? WHERE source_path = ?",
            (now, source_path),
        )
        db.commit()

    @staticmethod
    def _qdrant_filter(doc_type: str | None, role_tags: list[str] | None) -> Filter:
        must: list[FieldCondition] = [FieldCondition(key="is_active", match=MatchValue(value=True))]
        if doc_type:
            must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        if role_tags:
            must.append(FieldCondition(key="role_tags", match=MatchAny(any=role_tags)))
        return Filter(must=must)

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        client, _ = self._require_ready()
        res = client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=self._qdrant_filter(doc_type, role_tags),
            limit=top_k,
            with_payload=True,
        )
        hits: list[RetrievedChunk] = []
        for pt in res.points:
            pl = pt.payload or {}
            hits.append(
                RetrievedChunk(
                    chunk_id=str(pl.get("chunk_id", "")),
                    doc_id=str(pl.get("doc_id", "")),
                    source_path=str(pl.get("source_path", "")),
                    section_heading=str(pl.get("section_heading", "")),
                    content=str(pl.get("content", "")),
                    doc_type=str(pl.get("doc_type", "")),
                    role_tags=list(pl.get("role_tags") or []),
                    metadata=dict(pl.get("metadata") or {}),
                    dense_score=round(float(pt.score), 6),
                )
            )
        return hits

    def search_lexical(
        self,
        query_text: str,
        top_k: int,
        doc_type: str | None = None,
        role_tags: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        _, db = self._require_ready()
        rows = db.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.source_path, c.section_heading, c.content,
                   c.doc_type, c.role_tags_json, c.metadata_json
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE d.is_active = 1
            """
        ).fetchall()

        filtered: list[tuple[str, str, str, str, str, str, list[str], dict[str, object]]] = []
        role_set = set(role_tags or [])
        for r in rows:
            r_tags = json.loads(r[6])
            if doc_type and r[5] != doc_type:
                continue
            if role_set and not (role_set & set(r_tags)):
                continue
            filtered.append((r[0], r[1], r[2], r[3], r[4], r[5], r_tags, json.loads(r[7])))

        if not filtered:
            return []

        q_tokens = _tokenize_bm25(query_text)
        if not q_tokens:
            return []

        corpus_tokens = [_tokenize_bm25(f"{row[3]} {row[3]} {row[4]}") for row in filtered]
        bm25 = BM25Okapi(corpus_tokens)
        raw_scores = bm25.get_scores(q_tokens)

        # BM25Okapi IDF becomes <= 0 when a term appears in >= 50% of a small filtered subset.
        # Add a tiny positive overlap tie-breaker only for docs sharing >= 1 query token so
        # small filtered corpora (N <= 3) never drop exact keyword matches.
        q_set = set(q_tokens)
        ranked_pairs: list[tuple[float, tuple]] = []
        for raw_s, doc_toks, row in zip(raw_scores, corpus_tokens, filtered, strict=True):
            overlap = len(q_set & set(doc_toks))
            if overlap == 0:
                continue
            score = float(raw_s) if float(raw_s) > 0.0 else round(overlap / len(q_set) * 0.1, 6)
            ranked_pairs.append((score, row))

        ranked = sorted(ranked_pairs, key=lambda pair: pair[0], reverse=True)[:top_k]

        return [
            RetrievedChunk(
                chunk_id=row[0],
                doc_id=row[1],
                source_path=row[2],
                section_heading=row[3],
                content=row[4],
                doc_type=row[5],
                role_tags=row[6],
                metadata=row[7],
                lexical_score=round(score, 6),
            )
            for score, row in ranked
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
        pool_k = max(top_k * 3, 20)
        dense_hits = self.search_dense(
            query_embedding, pool_k, doc_type=doc_type, role_tags=role_tags
        )
        lexical_hits = self.search_lexical(
            query_text, pool_k, doc_type=doc_type, role_tags=role_tags
        )
        return rrf_fuse(dense_hits, lexical_hits, top_k=top_k, rrf_k=rrf_k)

    def stats(self) -> StoreStats:
        _, db = self._require_ready()
        docs = int(db.execute("SELECT COUNT(*) FROM documents WHERE is_active = 1").fetchone()[0])
        chunks = int(
            db.execute(
                """
                SELECT COUNT(*) FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE d.is_active = 1
                """
            ).fetchone()[0]
        )
        return StoreStats(active_documents=docs, active_chunks=chunks)

    def log_query(self, entry: QueryLogEntry) -> None:
        _, db = self._require_ready()
        now = datetime.now(UTC).isoformat()
        db.execute(
            """
            INSERT INTO query_logs (
                request_id, endpoint, query_text, retriever_mode,
                top_dense_score, top_rerank_score, verdict, cited_chunk_ids,
                latency_ms, input_tokens, output_tokens, estimated_cost_usd, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.request_id,
                entry.endpoint,
                entry.query_text,
                entry.retriever_mode,
                entry.top_dense_score,
                entry.top_rerank_score,
                entry.verdict,
                json.dumps(entry.cited_chunk_ids),
                entry.latency_ms,
                entry.input_tokens,
                entry.output_tokens,
                entry.estimated_cost_usd,
                now,
            ),
        )
        db.commit()

    def get_metrics(self) -> MetricsSummary:
        _, db = self._require_ready()
        today_prefix = datetime.now(UTC).date().isoformat()
        rows = db.execute(
            "SELECT verdict, latency_ms, estimated_cost_usd, created_at FROM query_logs"
        ).fetchall()
        latencies = [float(r[1]) for r in rows]
        answered = sum(1 for r in rows if r[0] == "answered")
        abstained = sum(1 for r in rows if r[0] == "insufficient_evidence")
        today_spend = sum(float(r[2]) for r in rows if str(r[3]).startswith(today_prefix))
        return MetricsSummary(
            total_queries=len(rows),
            answered_queries=answered,
            abstained_queries=abstained,
            p50_latency_ms=percentile(latencies, 50),
            p95_latency_ms=percentile(latencies, 95),
            today_spend_usd=round(today_spend, 6),
        )
