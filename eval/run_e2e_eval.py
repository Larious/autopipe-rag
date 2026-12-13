"""End-to-end RAG evaluation: abstention accuracy, false refusals, citation validity, and gate calibration."""

from __future__ import annotations

import json
import pathlib

from autopipe_rag.config import Settings
from autopipe_rag.schemas import AnswerRequest, IngestRequest
from autopipe_rag.service import RAGService

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "sample_corpus"
GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
OUT_PATH = ROOT / "eval" / "results" / "e2e_eval.json"


def run_e2e_eval() -> dict:
    cfg = Settings(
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
        svc.ingest(IngestRequest(directory=str(CORPUS_DIR)))
        golden = [
            json.loads(line)
            for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        rows = []
        ans_total = ans_answered = ans_hit_expected = 0
        unans_total = unans_abstained = 0
        ver_passed = 0

        for item in golden:
            res = svc.answer(AnswerRequest(query=item["query"], top_k=5, mode="hybrid_rerank"))
            expected = set(item["expected_chunk_ids"])
            cited = {c.chunk_id for c in res.citations}
            rows.append(
                {
                    "id": item["id"],
                    "answerable": item["answerable"],
                    "status": res.status,
                    "top_dense": res.confidence_gate.top_dense_score,
                    "top_rerank": res.confidence_gate.top_rerank_score,
                    "verification_passed": res.verification_passed,
                    "cited": sorted(cited),
                    "expected": sorted(expected),
                    "latency_ms": res.usage.latency_ms,
                }
            )
            if item["answerable"]:
                ans_total += 1
                if res.status == "answered":
                    ans_answered += 1
                    if res.verification_passed:
                        ver_passed += 1
                    if cited & expected:
                        ans_hit_expected += 1
            else:
                unans_total += 1
                if res.status == "insufficient_evidence":
                    unans_abstained += 1

        # Print score distributions so thresholds can be audited transparently
        ans_dense = [r["top_dense"] for r in rows if r["answerable"] and r["top_dense"] is not None]
        ans_rerank = [
            r["top_rerank"] for r in rows if r["answerable"] and r["top_rerank"] is not None
        ]
        unans_dense = [
            r["top_dense"] for r in rows if not r["answerable"] and r["top_dense"] is not None
        ]
        unans_rerank = [
            r["top_rerank"] for r in rows if not r["answerable"] and r["top_rerank"] is not None
        ]

        # Compare dense-only gate (at best possible non-refusal cutoff) vs cross-encoder gate
        dense_gate_leaks_at_058 = sum(1 for s in unans_dense if s >= cfg.evidence_min_dense_score)
        dense_gate_leaks_at_061 = sum(1 for s in unans_dense if s >= 0.61)

        summary = {
            "thresholds": {
                "min_dense": cfg.evidence_min_dense_score,
                "min_rerank": cfg.evidence_min_rerank_score,
            },
            "answerable_total": ans_total,
            "answerable_answered": ans_answered,
            "answerable_false_refusals": ans_total - ans_answered,
            "answerable_cited_expected": ans_hit_expected,
            "citation_verification_rate": round(ver_passed / ans_answered, 4)
            if ans_answered
            else 0.0,
            "unanswerable_total": unans_total,
            "unanswerable_abstained": unans_abstained,
            "unanswerable_false_answers": unans_total - unans_abstained,
            "dense_only_gate_comparison": {
                "unanswerable_leaks_at_dense_058": dense_gate_leaks_at_058,
                "unanswerable_leaks_at_dense_061": dense_gate_leaks_at_061,
            },
            "score_ranges": {
                "answerable_dense": [min(ans_dense), max(ans_dense)],
                "unanswerable_dense": [min(unans_dense), max(unans_dense)],
                "answerable_rerank": [min(ans_rerank), max(ans_rerank)],
                "unanswerable_rerank": [min(unans_rerank), max(unans_rerank)],
            },
            "details": rows,
        }

        print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
        print("\nMissed / False-refusal / False-answer cases:")
        for r in rows:
            if r["answerable"] and (
                r["status"] != "answered" or not (set(r["cited"]) & set(r["expected"]))
            ):
                print("  ANSWERABLE MISS:", r)
            if not r["answerable"] and r["status"] != "insufficient_evidence":
                print("  UNANSWERABLE LEAK:", r)

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        svc.shutdown()


if __name__ == "__main__":
    run_e2e_eval()
