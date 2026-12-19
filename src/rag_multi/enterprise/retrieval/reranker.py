"""Second-stage reranking with a cross-encoder.

A bi-encoder scores query and passage independently; a cross-encoder reads them together,
which is more accurate but too slow to run over a whole corpus — hence it only reorders the
fused candidate pool.
"""
from __future__ import annotations

from typing import Protocol

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, loaded lazily on first use."""

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER) -> None:
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]
