"""Embedding providers: local ONNX fastembed (default) and deterministic hash (offline CI)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    dim: int
    provider_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+")


class HashEmbedder:
    """Zero-download deterministic bag-of-tokens + character-trigram embedder for unit tests."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.provider_name = "hash"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * 2.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    tri = tok[i : i + 3]
                    th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
                    vec[th % self.dim] += (1.0 if ((th >> 8) & 1) == 0 else -1.0) * 0.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class FastEmbedder:
    """Local ONNX neural embedder via fastembed (default: BAAI/bge-small-en-v1.5, 384-dim)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.dim = dim
        self.provider_name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # BGE models benefit from query prefix for retrieval
        prefixed = (
            f"Represent this sentence for searching relevant passages: {text}"
            if "bge" in self.model_name.lower()
            else text
        )
        return next(iter(self._model.embed([prefixed]))).tolist()


def create_embedder(provider: str, model_name: str, dim: int = 384) -> Embedder:
    if provider == "hash":
        return HashEmbedder(dim=dim)
    if provider == "fastembed":
        return FastEmbedder(model_name=model_name, dim=dim)
    raise ValueError(f"Unsupported embedding_provider: {provider!r}")
