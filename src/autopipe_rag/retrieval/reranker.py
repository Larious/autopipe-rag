"""Cross-encoder reranker via fastembed ONNX with clean NoOp fallback."""

from __future__ import annotations

import math
from typing import Protocol

from autopipe_rag.retrieval.base import RetrievedChunk


class Reranker(Protocol):
    enabled: bool
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class NoOpReranker:
    def __init__(self) -> None:
        self.enabled = False
        self.model_name = "none"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        return candidates[:top_k]


class FastEmbedCrossEncoder:
    """Local ONNX cross-encoder (Xenova/ms-marco-MiniLM-L-6-v2) normalised via sigmoid to [0, 1]."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.enabled = True
        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        passages = [
            f"{c.section_heading}\n{c.content}" if c.section_heading else c.content
            for c in candidates
        ]
        raw_scores = list(self._model.rerank(query, passages))
        scored: list[tuple[float, RetrievedChunk]] = []
        for raw, chunk in zip(raw_scores, candidates, strict=True):
            prob = round(_sigmoid(float(raw)), 6)
            chunk.rerank_score = prob
            scored.append((prob, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


def create_reranker(enabled: bool, model_name: str) -> Reranker:
    if not enabled:
        return NoOpReranker()
    return FastEmbedCrossEncoder(model_name=model_name)
