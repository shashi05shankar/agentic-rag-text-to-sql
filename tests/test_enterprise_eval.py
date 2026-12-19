"""Metric functions used by the enterprise evaluation (offline, deterministic)."""
from __future__ import annotations

import datetime as dt
import decimal

import pytest
from langchain_core.messages import AIMessage

from rag_multi.evaluation.enterprise_eval import (
    judge_faithfulness, parse_judge, proportion, results_match, retrieval_metrics,
    summarize_faithfulness, wilson,
)


def test_wilson_interval_brackets_the_rate_and_handles_edges():
    lo, hi = wilson(9, 10)
    assert lo < 0.9 < hi and 0 <= lo and hi <= 1
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(10, 10)[1] == 1.0 and wilson(10, 10)[0] < 1.0     # n=10 is never "certain"


def test_retrieval_metrics():
    m = retrieval_metrics([["a", "x"], ["x", "y", "b"], ["z"]], [["a"], ["b"], ["q"]], k=2)
    assert m["hit@1"]["k"] == 1 and m["hit@3"]["k"] == 2
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3, abs=1e-4)
    assert m["recall@2"] == pytest.approx(1 / 3, abs=1e-4)       # only 'a' within top-2 across queries


def test_results_match_ignores_row_order_and_numeric_type():
    gold = [(decimal.Decimal("10.00"), "a"), (3, "b")]
    assert results_match([(3.0, "B"), (10, "a")], gold)
    assert not results_match([(10, "a")], gold)
    assert not results_match([(10, "a"), (3, "b"), (3, "b")], gold)    # multiset, not set


def test_dates_compare_as_dates():
    assert results_match([("2025-01-05",)], [(dt.date(2025, 1, 5),)])


def test_lenient_allows_extra_and_reordered_columns_but_strict_does_not():
    gold = [("inv-1",), ("inv-2",)]
    pred = [(150.0, "inv-1"), (20.0, "inv-2")]
    assert results_match(pred, gold, mode="lenient")
    assert not results_match(pred, gold, mode="strict")
    assert not results_match([(150.0, "inv-9")], gold, mode="lenient")


def test_lenient_requires_same_rows_even_with_extra_columns():
    assert not results_match([("inv-1", 1)], [("inv-1",), ("inv-2",)], mode="lenient")


def test_parse_judge_extracts_json_from_prose():
    out = parse_judge('Sure!\n```json\n{"claims": [{"claim": "x", "supported": true}]}\n```')
    assert out == [{"claim": "x", "supported": True}]
    with pytest.raises(ValueError):
        parse_judge("no json here")


class _Judge:
    def __init__(self, payload): self.payload = payload
    def invoke(self, msgs): return AIMessage(content=self.payload)


def test_faithfulness_scoring_and_summary():
    j = _Judge('{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}')
    r = judge_faithfulness(j, "ans", ["ctx"])
    assert r["score"] == 0.5 and not r["all_supported"]
    empty = judge_faithfulness(_Judge('{"claims": []}'), "hi", [])
    assert empty["score"] is None
    s = summarize_faithfulness([r, {**r, "score": 1.0, "n_supported": 2, "all_supported": True}, empty])
    assert s["answers_scored"] == 2 and s["answers_unscorable"] == 1
    assert s["claims"] == 4 and s["claims_supported"] == 3


def test_proportion_reports_counts():
    p = proportion(3, 4)
    assert p["rate"] == 0.75 and p["n"] == 4 and len(p["ci95"]) == 2
