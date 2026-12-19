"""Metrics for the enterprise agent: retrieval ablation, SQL execution accuracy, faithfulness.

Definitions (stated precisely because "accuracy" is ambiguous):
  * execution_success  - the final SQL ran without error (says nothing about correctness).
  * execution_accuracy - the final SQL's RESULT matches the reference SQL's result on the same
    database. `strict`: same rows, same column order. `lenient`: every reference column is
    present in the prediction (any order, extra columns allowed) with the same rows.
    Row order is ignored. Numbers are compared at 2 decimal places.
  * faithfulness       - an LLM judge splits the answer into atomic claims and marks each as
    supported / unsupported by the context the answer was produced from. Score = supported /
    total claims. The judge is a model; its verdicts are not ground truth.
"""
from __future__ import annotations

import datetime as dt
import decimal
import itertools
import json
import math
import re
from collections import Counter
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well-behaved for small n and p near 0/1)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def proportion(successes: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(successes, n)
    return {"k": successes, "n": n, "rate": round(successes / n, 4) if n else None, "ci95": [lo, hi]}


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
RETRIEVAL_CONFIGS: dict[str, dict[str, bool]] = {
    "bm25":             {"use_bm25": True,  "use_vector": False, "use_rerank": False},
    "vector":           {"use_bm25": False, "use_vector": True,  "use_rerank": False},
    "hybrid_rrf":       {"use_bm25": True,  "use_vector": True,  "use_rerank": False},
    "hybrid_rrf+rerank": {"use_bm25": True, "use_vector": True,  "use_rerank": True},
    "vector+rerank":    {"use_bm25": False, "use_vector": True,  "use_rerank": True},
}


def retrieval_metrics(ranked_ids: list[list[str]], relevant: list[list[str]], *, k: int = 4) -> dict[str, Any]:
    """Hit@1, Hit@3, Recall@k, MRR over a set of queries. `ranked_ids[i]` is best-first."""
    n = len(ranked_ids)
    h1 = h3 = 0
    rr = rec = 0.0
    for got, rel in zip(ranked_ids, relevant):
        rel_set = set(rel)
        h1 += bool(rel_set & set(got[:1]))
        h3 += bool(rel_set & set(got[:3]))
        rec += len(rel_set & set(got[:k])) / len(rel_set)
        first = next((r for r, pid in enumerate(got, start=1) if pid in rel_set), None)
        rr += 1.0 / first if first else 0.0
    return {"n": n, "hit@1": proportion(h1, n), "hit@3": proportion(h3, n),
            f"recall@{k}": round(rec / n, 4) if n else None, "mrr": round(rr / n, 4) if n else None}


def evaluate_retrieval(retriever: Any, golden: list[dict], *, configs: dict[str, dict[str, bool]] | None = None,
                       k: int = 4, fetch_k: int = 20) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, flags in (configs or RETRIEVAL_CONFIGS).items():
        per_kind: dict[str, tuple[list, list]] = {"all": ([], [])}
        for g in golden:
            hits = retriever.retrieve(g["q"], k=max(k, 10), fetch_k=fetch_k, **flags)
            ids = [h.passage.passage_id for h in hits]
            for key in ("all", g.get("kind", "all")):
                per_kind.setdefault(key, ([], []))
                per_kind[key][0].append(ids)
                per_kind[key][1].append(g["rel"])
        out[name] = {key: retrieval_metrics(r, rel, k=k) for key, (r, rel) in per_kind.items()}
    return out


# --------------------------------------------------------------------------- #
# SQL execution accuracy
# --------------------------------------------------------------------------- #
def _norm(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (int, float, decimal.Decimal)) and not isinstance(v, bool):
        return round(float(v), 2)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    if isinstance(v, str):
        s = v.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", s):
            return s[:10]
        return s.lower()
    return v


def _rows(rows: list[Any]) -> list[tuple]:
    return [tuple(_norm(v) for v in r) for r in rows]


def _multiset(rows: list[tuple]) -> Counter:
    return Counter(rows)


def results_match(pred_rows: list[Any], gold_rows: list[Any], *, mode: str = "strict") -> bool:
    pred, gold = _rows(pred_rows), _rows(gold_rows)
    if mode == "strict":
        return _multiset(pred) == _multiset(gold)
    if not gold:
        return not pred
    if not pred:
        return False
    ng, npred = len(gold[0]), len(pred[0])
    if npred < ng or npred > 8:
        return False
    target = _multiset(gold)
    for cols in itertools.permutations(range(npred), ng):
        if _multiset([tuple(r[c] for c in cols) for r in pred]) == target:
            return True
    return False


# --------------------------------------------------------------------------- #
# Faithfulness (LLM judge)
# --------------------------------------------------------------------------- #
_JUDGE_SYSTEM = """You are a strict fact-checker. Break the ANSWER into atomic factual claims \
(ignore greetings, hedges, and citation markers like [1]). For each claim decide whether the \
CONTEXT alone supports it. A claim is supported only if the context states it or it follows by \
direct arithmetic/logic from the context. Reply with JSON only:
{"claims": [{"claim": "<text>", "supported": true|false}]}
If the answer makes no factual claims, reply {"claims": []}."""

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content if isinstance(content, str) else str(content)


def parse_judge(reply: str) -> list[dict[str, Any]]:
    m = _JSON_BLOCK.search(reply)
    if not m:
        raise ValueError("judge returned no JSON")
    claims = json.loads(m.group(0)).get("claims", [])
    return [{"claim": str(c.get("claim", "")), "supported": bool(c.get("supported"))} for c in claims]


def judge_faithfulness(judge: Any, answer: str, context: list[str],
                       call: Callable[[Callable[[], Any]], Any] = lambda f: f()) -> dict[str, Any]:
    ctx = "\n\n---\n\n".join(context) if context else "(empty)"
    reply = call(lambda: judge.invoke([
        SystemMessage(content=_JUDGE_SYSTEM),
        HumanMessage(content=f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}")]))
    claims = parse_judge(_text(reply.content))
    supported = sum(c["supported"] for c in claims)
    return {"claims": claims, "n_claims": len(claims), "n_supported": supported,
            "score": round(supported / len(claims), 4) if claims else None,
            "all_supported": bool(claims) and supported == len(claims)}


def summarize_faithfulness(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if r.get("score") is not None]
    claims = sum(r["n_claims"] for r in scored)
    supported = sum(r["n_supported"] for r in scored)
    return {
        "answers_scored": len(scored), "answers_unscorable": len(records) - len(scored),
        "claims": claims, "claims_supported": supported,
        "claim_level": proportion(supported, claims),
        "answer_level_all_supported": proportion(sum(r["all_supported"] for r in scored), len(scored)),
        "mean_answer_score": round(sum(r["score"] for r in scored) / len(scored), 4) if scored else None,
    }
