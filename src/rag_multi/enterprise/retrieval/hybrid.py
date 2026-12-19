"""Hybrid retrieval: BM25 + FAISS, fused with RRF, optionally reranked by a cross-encoder.

Each stage can be switched off so the evaluation harness can ablate it (see
scripts/eval_enterprise.py) instead of assuming every stage helps.
"""
from __future__ import annotations

from typing import Any

from rag_multi.enterprise.retrieval.bm25 import BM25Index
from rag_multi.enterprise.retrieval.fusion import rrf
from rag_multi.enterprise.retrieval.reranker import Reranker
from rag_multi.enterprise.retrieval.types import Passage, ScoredPassage
from rag_multi.enterprise.retrieval.vector import FaissIndex


class HybridRetriever:
    def __init__(self, passages: list[Passage], embeddings: Any | None,
                 reranker: Reranker | None = None) -> None:
        self.passages = passages
        texts = [p.text for p in passages]
        self._bm25 = BM25Index(texts)
        self._vector = FaissIndex(embeddings, texts) if embeddings is not None else None
        self._reranker = reranker

    def __len__(self) -> int:
        return len(self.passages)

    def retrieve(self, query: str, k: int = 4, *, fetch_k: int = 20,
                 use_bm25: bool = True, use_vector: bool = True,
                 use_rerank: bool = True) -> list[ScoredPassage]:
        """Top-`k` passages. `fetch_k` is the candidate depth each first-stage retriever
        contributes before fusion; the reranker only sees the fused pool."""
        if not self.passages:
            return []
        ranked: dict[str, list[int]] = {}
        if use_bm25:
            ranked["bm25"] = [i for i, _ in self._bm25.search(query, fetch_k)]
        if use_vector and self._vector is not None:
            ranked["vector"] = [i for i, _ in self._vector.search(query, fetch_k)]
        ranked = {name: ids for name, ids in ranked.items() if ids}
        if not ranked:
            return []

        fused = rrf(list(ranked.values()))
        rank_of = {name: {i: r for r, i in enumerate(ids, start=1)} for name, ids in ranked.items()}
        pool = [(i, s) for i, s in fused]
        out: list[ScoredPassage] = []
        for pos, (i, s) in enumerate(pool, start=1):
            ranks = {name: r[i] for name, r in rank_of.items() if i in r}
            ranks["fused"] = pos
            out.append(ScoredPassage(passage=self.passages[i], score=s, ranks=ranks))

        if use_rerank and self._reranker is not None:
            scores = self._reranker.score(query, [sp.passage.text for sp in out])
            order = sorted(range(len(out)), key=lambda j: (-scores[j], j))
            reordered: list[ScoredPassage] = []
            for pos, j in enumerate(order, start=1):
                sp = out[j].model_copy(update={"score": scores[j]})
                sp.ranks["rerank"] = pos
                reordered.append(sp)
            out = reordered
        return out[:k]
