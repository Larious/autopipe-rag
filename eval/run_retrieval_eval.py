"""4-way retrieval benchmark: Dense vs Lexical BM25 vs Hybrid RRF vs Hybrid RRF + Cross-Encoder."""

from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass

from autopipe_rag.config import Settings
from autopipe_rag.retrieval.base import percentile
from autopipe_rag.schemas import IngestRequest
from autopipe_rag.service import RAGService

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "sample_corpus"
GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
OUT_PATH = ROOT / "eval" / "results" / "retrieval_benchmark.json"


@dataclass
class ModeMetrics:
    mode: str
    queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    p50_latency_ms: float
    p95_latency_ms: float


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))


def ndcg_at_k(retrieved_ids: list[str], expected: set[str], k: int) -> float:
    rels = [1 if cid in expected else 0 for cid in retrieved_ids[:k]]
    ideal = sorted([1] * min(len(expected), k), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(rels, k) / idcg if idcg > 0 else 0.0


def load_golden(path: pathlib.Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def run_benchmark(settings: Settings | None = None) -> list[ModeMetrics]:
    cfg = settings or Settings(
        vector_backend="qdrant",
        qdrant_path=":memory:",
        ledger_db_path=":memory:",
        embedding_provider="fastembed",
        reranker_enabled=True,
        llm_provider="extractive",
    )
    svc = RAGService(cfg)
    svc.startup()
    try:
        ing = svc.ingest(IngestRequest(directory=str(CORPUS_DIR)))
        print(
            f"Ingested {ing.active_documents} docs / {ing.active_chunks} chunks "
            f"(backend={svc.store.backend_name}, embedder={svc.embedder.provider_name})"
        )

        golden = [q for q in load_golden(GOLDEN_PATH) if q["answerable"]]
        modes = ["dense", "lexical", "hybrid", "hybrid_rerank"]
        results: list[ModeMetrics] = []

        for mode in modes:
            r1 = r3 = r5 = 0
            mrr_sum = 0.0
            ndcg_sum = 0.0
            latencies: list[float] = []

            for item in golden:
                expected = set(item["expected_chunk_ids"])
                t0 = time.perf_counter()
                hits, _ = svc.retrieve_raw(item["query"], top_k=5, mode=mode)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                ids = [h.chunk_id for h in hits]

                if any(cid in expected for cid in ids[:1]):
                    r1 += 1
                if any(cid in expected for cid in ids[:3]):
                    r3 += 1
                if any(cid in expected for cid in ids[:5]):
                    r5 += 1

                rr = 0.0
                for rank, cid in enumerate(ids[:5], start=1):
                    if cid in expected:
                        rr = 1.0 / rank
                        break
                mrr_sum += rr
                ndcg_sum += ndcg_at_k(ids, expected, 5)

            n = len(golden)
            results.append(
                ModeMetrics(
                    mode=mode,
                    queries=n,
                    recall_at_1=round(r1 / n, 4),
                    recall_at_3=round(r3 / n, 4),
                    recall_at_5=round(r5 / n, 4),
                    mrr_at_5=round(mrr_sum / n, 4),
                    ndcg_at_5=round(ndcg_sum / n, 4),
                    p50_latency_ms=percentile(latencies, 50),
                    p95_latency_ms=percentile(latencies, 95),
                )
            )

        print("\n| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in results:
            print(
                f"| `{m.mode}` | {m.recall_at_1:.1%} | {m.recall_at_3:.1%} | {m.recall_at_5:.1%} | "
                f"{m.mrr_at_5:.3f} | {m.ndcg_at_5:.3f} | {m.p50_latency_ms:.1f} | {m.p95_latency_ms:.1f} |"
            )

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps([asdict(m) for m in results], indent=2), encoding="utf-8")
        return results
    finally:
        svc.shutdown()


if __name__ == "__main__":
    run_benchmark()
