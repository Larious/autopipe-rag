-- PostgreSQL 17 + pgvector hybrid RAG schema
-- Supports SHA-256 idempotent ingestion, HNSW cosine vector search,
-- native tsvector full-text search, Reciprocal Rank Fusion (RRF), and audit logging.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    source_path     TEXT NOT NULL UNIQUE,
    content_sha256  TEXT NOT NULL,
    doc_type        TEXT NOT NULL DEFAULT 'project_doc',
    role_tags       TEXT[] NOT NULL DEFAULT '{}',
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_active_type
    ON documents (is_active, doc_type);

CREATE INDEX IF NOT EXISTS idx_documents_role_tags
    ON documents USING GIN (role_tags);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    section_heading TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL DEFAULT 0,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector(384) NOT NULL,
    tsv             tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_heading, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B')
    ) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks (doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON chunks USING GIN (tsv);

CREATE TABLE IF NOT EXISTS query_logs (
    request_id          TEXT PRIMARY KEY,
    endpoint            TEXT NOT NULL,
    query_text          TEXT NOT NULL,
    retriever_mode      TEXT NOT NULL,
    top_dense_score     DOUBLE PRECISION,
    top_rerank_score    DOUBLE PRECISION,
    verdict             TEXT NOT NULL,
    cited_chunk_ids     TEXT[] NOT NULL DEFAULT '{}',
    latency_ms          DOUBLE PRECISION NOT NULL,
    input_tokens        INTEGER NOT NULL DEFAULT 0,
    output_tokens       INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd  DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at
    ON query_logs (created_at DESC);
