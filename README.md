# AutoPipe RAG

A FastAPI hybrid RAG microservice backed by **PostgreSQL 17 (`pgvector` HNSW + `tsvector` full-text search via Reciprocal Rank Fusion)** and a swappable **Qdrant** adapter, built with SHA-256 idempotent ingestion, a cross-encoder abstention gate, deterministic citation verification, and a 50-query evaluation harness.

Designed as the grounded retrieval and role-matching service for **Job Search AutoPipe**: instead of stuffing an entire project history into one prompt and risking invented claims, every answer and job-requirement match must pass an evidence gate and deterministic verbatim citation check.

## Architecture

```mermaid
flowchart LR
    Docs["Markdown Corpus + YAML Frontmatter"] --> Ingest["SHA-256 Idempotent Ingester"]
    Ingest --> Chunker["Heading-Aware Chunker"]
    Chunker --> Embed["ONNX Embeddings (BAAI/bge-small-en-v1.5)"]
    Embed --> Store["VectorStore Protocol (pgvector HNSW + tsvector | Qdrant + BM25)"]

    Client["Client / Airflow / Telegram"] --> API["FastAPI (Pydantic v2 + Spend Cap)"]
    API --> Ret["4-Mode Retriever (Dense / Lexical / Hybrid RRF / + Rerank)"]
    Store --> Ret
    Ret --> Gate["Evidence Threshold Gate (Cross-Encoder + Dense)"]
    Gate -->|"Below threshold"| Abstain["Abstain (insufficient_evidence)"]
    Gate -->|"Passes gate"| Gen["Claude API (Strict JSON) or Extractive Fallback"]
    Gen --> Ver["Deterministic Citation Verifier"]
    Ver --> API
```

## Key Engineering Choices

- **Unified PostgreSQL (`pgvector`) first, swappable `VectorStore` protocol:** `PgVectorStore` executes HNSW cosine similarity, native `tsvector` full-text search, SQL metadata filtering (`doc_type`, `role_tags`), and Reciprocal Rank Fusion in a single PostgreSQL 17 CTE (`sql/001_init.sql`). `QdrantStore` implements the exact same `VectorStore` protocol for both remote Qdrant servers and zero-Docker local embedded runs.
- **SHA-256 idempotent ingestion:** Re-ingesting unchanged files skips re-embedding (`chunks_written = 0`); modified files atomically replace stale chunks; deleted files are tombstoned (`is_active = false`) when `prune_missing = true`.
- **Two-layer hallucination control:**
  1. **Pre-generation evidence gate:** Low-evidence queries abstain *before* calling the LLM (saving API spend and blocking out-of-scope fabrication).
  2. **Post-generation deterministic citation verifier:** Rejects any answer whose `chunk_id` is absent from retrieved context or whose quoted snippet does not appear verbatim in the cited chunk.
- **Daily spend guard:** Tracks per-request token cost in `query_logs` and blocks requests with `status = "budget_exceeded"` once `DAILY_BUDGET_USD` is reached.

## Measured Evaluation Results (50-Query Golden Set)

Evaluated on `eval/golden_set.jsonl` (**38 answerable** factual/semantic/lexical queries + **12 out-of-scope** recruiter-style trick queries such as Kubernetes EKS, Rust, LoRA fine-tuning, SAP HANA, Databricks, and GCP BigQuery) over `data/sample_corpus/` (8 docs, 28 heading-aligned chunks) using `BAAI/bge-small-en-v1.5` (384-dim) and `Xenova/ms-marco-MiniLM-L-6-v2`.

### 1. Four-Way Retrieval Benchmark (`eval/run_retrieval_eval.py`, 38 answerable queries)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 94.7% | 100.0% | 100.0% | 0.974 | 0.982 | 10.2 | 11.4 |
| `lexical` | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 1.9 | 3.1 |
| `hybrid` | 97.4% | 100.0% | 100.0% | 0.987 | 0.990 | 12.7 | 14.5 |
| `hybrid_rerank` | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 265.9 | 323.4 |

### 2. Why Dense Cosine Thresholding Failed — and Cross-Encoder Gating Worked (`eval/run_e2e_eval.py`)

Testing the 12 out-of-scope technical queries exposed a critical failure mode in dense-only gating:

| Signal | Answerable Range (38 queries) | Unanswerable Range (12 queries) | Separation |
|---|---:|---:|---|
| Dense cosine (`bge-small-en-v1.5`) | `0.609` – `0.900` | `0.581` – `0.691` | Heavy overlap — leaks **12/12** at `0.58`, leaks **10/12** even at `0.61` |
| Cross-encoder (`ms-marco-MiniLM-L-6-v2`) | `0.866` – `1.000` | `0.00001` – `0.030` | Clean gap (`0.030` vs `0.866`) |

With the cross-encoder gate calibrated at `EVIDENCE_MIN_RERANK_SCORE=0.25`:
- **Answerable queries:** **38 / 38 answered** (`0` false refusals), **38 / 38** cited the expected ground-truth chunk, **100%** passed deterministic citation verification.
- **Unanswerable queries:** **12 / 12 abstained** (`0` false answers).

## Quickstart

### Option 1: Docker Compose (PostgreSQL 17 + `pgvector` + FastAPI)

```bash
cp .env.example .env
# Optional: set LLM_PROVIDER=claude and ANTHROPIC_API_KEY=... in .env
docker compose up --build
```

To also launch a standalone Qdrant server:

```bash
docker compose --profile qdrant up --build
```

### Option 2: Zero-Docker Local Run (Embedded Qdrant + Local ONNX Models)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -e ".[dev]"
uvicorn autopipe_rag.main:app --reload
```

### Example API Calls

```bash
# 1. Ingest the sample corpus (idempotent via SHA-256)
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/sample_corpus"}'

# 2. Grounded Q&A with inline citations and abstention gate
curl -X POST http://localhost:8000/v1/answer \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Oriel Credit rank delinquent loans for collections?", "mode": "hybrid_rerank"}'

# 3. Match a job description into verified strengths vs honest skill gaps
curl -X POST http://localhost:8000/v1/match-role \
  -H "Content-Type: application/json" \
  -d '{
    "job_title": "AI & Data Engineer",
    "requirements": [
      "Snowflake, dbt Core, and Airflow orchestration",
      "LLM evaluation on labelled test sets and guardrails",
      "Production Kubernetes EKS autoscaling"
    ]
  }'
```

## Tests, Linting & Benchmarks

```bash
ruff check src tests eval
pytest
python eval/run_retrieval_eval.py
python eval/run_e2e_eval.py
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff, the `pytest` suite, and a live `pgvector/pgvector:pg17` integration test on every push to `main`.
