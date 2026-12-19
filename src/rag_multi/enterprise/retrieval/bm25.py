"""Lexical retrieval: Okapi BM25 over a regex word tokenizer."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, texts: list[str]) -> None:
        self._n = len(texts)
        tokens = [tokenize(t) or ["<empty>"] for t in texts]
        self._vocab = [set(t) for t in tokens]
        self._bm25 = BM25Okapi(tokens) if texts else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return up to `k` (corpus_index, score) pairs, best first. Only passages sharing at
        least one query term are returned. (Filtering on `score > 0` would be wrong: Okapi IDF
        goes <= 0 for terms present in half the corpus or more, which on a small corpus would
        discard genuine matches.)"""
        if self._bm25 is None:
            return []
        q = tokenize(query)
        scores = self._bm25.get_scores(q)
        qset = set(q)
        order = sorted((i for i in range(self._n) if self._vocab[i] & qset),
                       key=lambda i: (-scores[i], i))[:k]
        return [(i, float(scores[i])) for i in order]
