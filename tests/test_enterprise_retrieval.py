"""Hybrid retrieval: BM25, FAISS, RRF, reranking, and stage ablation."""
from __future__ import annotations

import pytest

from rag_multi.enterprise.retrieval.bm25 import BM25Index, tokenize
from rag_multi.enterprise.retrieval.fusion import rrf
from rag_multi.enterprise.retrieval.hybrid import HybridRetriever
from rag_multi.enterprise.retrieval.types import Passage
from rag_multi.enterprise.retrieval.vector import FaissIndex


class KeywordEmbeddings:
    """Bag-of-keywords embedder so dense similarity is predictable in tests."""
    VOCAB = ["late", "fee", "refund", "foreign", "subscription", "grace", "chargeback"]

    def _v(self, text: str) -> list[float]:
        t = text.lower()
        return [float(t.count(w)) for w in self.VOCAB] + [0.01]

    def embed_documents(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, text): return self._v(text)


class ReverseReranker:
    """Deterministic stand-in: prefers passages containing the word 'refund'."""
    def score(self, query, texts): return [10.0 if "refund" in t.lower() else 0.0 for t in texts]


def _passages() -> list[Passage]:
    texts = {
        "late": "A late payment fee of $25 applies after the grace period ends.",
        "forex": "Foreign transaction fee is 3% on purchases made abroad.",
        "refund": "A refund is issued within 7 days after the merchant approves the chargeback.",
        "sub": "A subscription renewal is charged annually unless cancelled.",
    }
    return [Passage(passage_id=k, text=v, source=k) for k, v in texts.items()]


def test_tokenize_lowercases_and_keeps_numbers():
    assert tokenize("Late Fee: $25.50!") == ["late", "fee", "25.50"]


def test_bm25_ranks_term_match_first_and_excludes_non_matching():
    idx = BM25Index([p.text for p in _passages()])
    hits = idx.search("foreign transaction fee", 4)
    assert hits[0][0] == 1
    # only passages sharing a query term come back ('fee' appears in 2 of the 4 passages)
    assert {i for i, _ in hits} == {0, 1}
    assert idx.search("zzzz", 4) == []


def test_faiss_returns_nearest_by_cosine():
    ps = _passages()
    idx = FaissIndex(KeywordEmbeddings(), [p.text for p in ps])
    assert idx.search("refund chargeback", 2)[0][0] == 2


def test_rrf_rewards_agreement_and_is_deterministic():
    fused = rrf([[1, 2, 3], [3, 2, 1]], k=60)
    # 1/61+1/63 > 2/62 (convexity), so the two 'extreme' items beat the middle one; 1 and 3 tie -> lowest id first
    assert [i for i, _ in fused] == [1, 3, 2]
    assert rrf([[5], [5]])[0][1] == pytest.approx(2 / 61)


def test_rrf_includes_items_seen_by_only_one_ranker():
    assert {i for i, _ in rrf([[1], [2]])} == {1, 2}


def test_hybrid_fuses_both_retrievers():
    r = HybridRetriever(_passages(), KeywordEmbeddings())
    hits = r.retrieve("late fee grace", k=2, use_rerank=False)
    assert hits[0].passage.passage_id == "late"
    assert {"bm25", "vector", "fused"} <= set(hits[0].ranks)


def test_hybrid_reranker_reorders_pool():
    r = HybridRetriever(_passages(), KeywordEmbeddings(), reranker=ReverseReranker())
    assert r.retrieve("late fee grace", k=1, use_rerank=False)[0].passage.passage_id == "late"
    top = r.retrieve("late fee grace", k=1, use_rerank=True)[0]
    assert top.passage.passage_id == "refund" and top.ranks["rerank"] == 1


def test_ablation_flags_disable_stages():
    r = HybridRetriever(_passages(), KeywordEmbeddings(), reranker=ReverseReranker())
    only_bm25 = r.retrieve("refund", k=4, use_vector=False, use_rerank=False)
    assert all("vector" not in h.ranks for h in only_bm25)
    only_vec = r.retrieve("refund", k=4, use_bm25=False, use_rerank=False)
    assert all("bm25" not in h.ranks for h in only_vec)


def test_empty_corpus_and_no_match_are_safe():
    assert HybridRetriever([], KeywordEmbeddings()).retrieve("x") == []
    r = HybridRetriever(_passages(), None)               # lexical-only mode
    assert r.retrieve("qqqq") == []
