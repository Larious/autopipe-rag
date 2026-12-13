"""Evidence-threshold abstention gate and deterministic citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from autopipe_rag.retrieval.base import RetrievedChunk
from autopipe_rag.schemas import CitationOut, ConfidenceGateOut

INLINE_CITE_RE = re.compile(r"\[([a-z0-9_-]+::[a-z0-9_-]+)\]")
WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return WS_RE.sub(" ", text).strip().lower()


def check_evidence_gate(
    chunks: list[RetrievedChunk],
    *,
    min_dense_score: float,
    min_rerank_score: float,
    reranked: bool,
) -> ConfidenceGateOut:
    """Reject low-evidence queries before generation to prevent hallucination and save spend."""
    if not chunks:
        return ConfidenceGateOut(
            passed=False,
            reason="No matching chunks retrieved from corpus.",
            top_dense_score=None,
            top_rerank_score=None,
            min_dense_threshold=min_dense_score,
            min_rerank_threshold=min_rerank_score,
        )

    dense_scores = [c.dense_score for c in chunks if c.dense_score is not None]
    rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
    top_dense = max(dense_scores) if dense_scores else None
    top_rerank = max(rerank_scores) if rerank_scores else None

    if reranked and top_rerank is not None:
        if top_rerank < min_rerank_score:
            return ConfidenceGateOut(
                passed=False,
                reason=(
                    f"Top cross-encoder score ({top_rerank:.3f}) fell below "
                    f"threshold ({min_rerank_score:.3f})."
                ),
                top_dense_score=top_dense,
                top_rerank_score=top_rerank,
                min_dense_threshold=min_dense_score,
                min_rerank_threshold=min_rerank_score,
            )
        if top_dense is not None and top_dense < min_dense_score:
            return ConfidenceGateOut(
                passed=False,
                reason=(
                    f"Top dense cosine similarity ({top_dense:.3f}) fell below "
                    f"threshold ({min_dense_score:.3f})."
                ),
                top_dense_score=top_dense,
                top_rerank_score=top_rerank,
                min_dense_threshold=min_dense_score,
                min_rerank_threshold=min_rerank_score,
            )
        return ConfidenceGateOut(
            passed=True,
            reason="Passed both cross-encoder and dense similarity gates.",
            top_dense_score=top_dense,
            top_rerank_score=top_rerank,
            min_dense_threshold=min_dense_score,
            min_rerank_threshold=min_rerank_score,
        )

    if top_dense is not None and top_dense < min_dense_score:
        return ConfidenceGateOut(
            passed=False,
            reason=(
                f"Top dense cosine similarity ({top_dense:.3f}) fell below "
                f"threshold ({min_dense_score:.3f})."
            ),
            top_dense_score=top_dense,
            top_rerank_score=top_rerank,
            min_dense_threshold=min_dense_score,
            min_rerank_threshold=min_rerank_score,
        )

    return ConfidenceGateOut(
        passed=True,
        reason="Passed retrieval evidence gate.",
        top_dense_score=top_dense,
        top_rerank_score=top_rerank,
        min_dense_threshold=min_dense_score,
        min_rerank_threshold=min_rerank_score,
    )


@dataclass
class VerificationResult:
    passed: bool
    valid_citations: list[CitationOut]
    errors: list[str]


def verify_citations(
    answer_text: str,
    citations: list[CitationOut],
    retrieved_chunks: list[RetrievedChunk],
) -> VerificationResult:
    """Deterministically verify every citation ID and verbatim quote against retrieved context."""
    chunk_map = {c.chunk_id: c for c in retrieved_chunks}
    errors: list[str] = []
    valid: list[CitationOut] = []
    seen_ids: set[str] = set()

    if not citations:
        errors.append("Answer returned zero citations.")

    for cite in citations:
        chunk = chunk_map.get(cite.chunk_id)
        if chunk is None:
            errors.append(f"Hallucinated chunk_id not in retrieved context: {cite.chunk_id}")
            continue
        norm_quote = _norm(cite.quote)
        norm_chunk = _norm(f"{chunk.section_heading} {chunk.content}")
        if not norm_quote or norm_quote not in norm_chunk:
            errors.append(f"Quoted snippet not verified verbatim in {cite.chunk_id}")
            continue
        if cite.chunk_id not in seen_ids:
            valid.append(
                CitationOut(
                    chunk_id=chunk.chunk_id,
                    source_path=chunk.source_path,
                    section_heading=chunk.section_heading,
                    quote=cite.quote.strip(),
                )
            )
            seen_ids.add(cite.chunk_id)

    inline_ids = set(INLINE_CITE_RE.findall(answer_text))
    for cid in inline_ids:
        if cid not in chunk_map:
            errors.append(f"Inline citation [{cid}] not present in retrieved chunks.")

    return VerificationResult(
        passed=len(errors) == 0 and len(valid) > 0,
        valid_citations=valid,
        errors=errors,
    )
