"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over rankings r of 1 / (k + rank_r(d)). Rank-based, so it needs no score
calibration between BM25 (unbounded) and cosine ([-1, 1]).
"""
from __future__ import annotations

RRF_K = 60  # the constant from the original paper


def rrf(rankings: list[list[int]], *, k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists of item ids (best first). Returns (id, score), best first.
    Ties break on the lowest id so output is deterministic."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
