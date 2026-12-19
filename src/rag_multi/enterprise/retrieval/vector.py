"""Dense retrieval: FAISS inner-product index over L2-normalised vectors (= cosine)."""
from __future__ import annotations

from typing import Any

import numpy as np


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (mat / norms).astype("float32")


class FaissIndex:
    """Exact (flat) cosine index. Flat is the right choice at this corpus scale: an ANN
    structure (HNSW/IVF) only pays off past ~10^5 vectors and would add recall loss."""

    def __init__(self, embeddings: Any, texts: list[str]) -> None:
        import faiss

        self._embeddings = embeddings
        self._n = len(texts)
        self._index = None
        if texts:
            mat = _normalise(np.asarray(embeddings.embed_documents(texts), dtype="float32"))
            self._index = faiss.IndexFlatIP(mat.shape[1])
            self._index.add(mat)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._index is None:
            return []
        q = _normalise(np.asarray([self._embeddings.embed_query(query)], dtype="float32"))
        scores, ids = self._index.search(q, min(k, self._n))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
