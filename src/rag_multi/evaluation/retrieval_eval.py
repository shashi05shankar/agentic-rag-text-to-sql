"""
Purpose:        Measure policy-retrieval quality against the golden set.
Responsibilities:
    - recall@k: fraction of golden questions whose expected policy source appears in
      the top-k retrieved chunks.
    - MRR: mean reciprocal rank of the expected policy source.
Dependencies:   pydantic; evaluation.golden; any retriever exposing
    `retrieve_policy(query, k) -> [RetrievedChunk(.source, ...)]`.
Future extensions: nDCG; per-policy breakdown; hard-negative queries.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from rag_multi.evaluation.golden import GoldenQA


class QueryResult(BaseModel):
    question: str
    expected_policy: str
    retrieved_sources: list[str]
    hit_rank: int | None      # 1-based rank of the expected source, or None if absent


class RetrievalReport(BaseModel):
    n: int
    k: int
    recall_at_k: float
    mrr: float
    results: list[QueryResult]


def evaluate_retrieval(retriever: Any, golden: list[GoldenQA], k: int = 4) -> RetrievalReport:
    """Run each golden question through `retriever` and score source recall + MRR."""
    results: list[QueryResult] = []
    for item in golden:
        hits = retriever.retrieve_policy(item.question, k=k)
        sources = [h.source for h in hits]
        rank = sources.index(item.expected_policy) + 1 if item.expected_policy in sources else None
        results.append(QueryResult(
            question=item.question, expected_policy=item.expected_policy,
            retrieved_sources=sources, hit_rank=rank,
        ))

    n = len(results)
    if n == 0:
        return RetrievalReport(n=0, k=k, recall_at_k=0.0, mrr=0.0, results=[])
    recall = sum(r.hit_rank is not None for r in results) / n
    mrr = sum((1.0 / r.hit_rank) if r.hit_rank else 0.0 for r in results) / n
    return RetrievalReport(n=n, k=k, recall_at_k=recall, mrr=mrr, results=results)
