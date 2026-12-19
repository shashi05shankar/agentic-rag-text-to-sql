"""Measure the enterprise agent. Nothing here is a claimed result until a run writes it.

Stages (--stages):
  retrieval    BM25 / FAISS / RRF / cross-encoder ablation on the RAG golden set. No LLM calls.
  e2e          full agent on the RAG + SQL + BOTH questions -> routing, SQL execution accuracy.
  adversarial  write/escape attempts; checks the database is byte-for-byte unchanged.
  faithfulness LLM judge over e2e answers (needs e2e records; judge = Gemini by default so the
               judge is a different vendor than the Groq answer model).

    python scripts/eval_enterprise.py --stages retrieval
    python scripts/eval_enterprise.py --stages e2e adversarial faithfulness

Outputs go to data/reports/enterprise/<run>/ (git-ignored): *.jsonl raw records + summary.json.
Retrieval embeddings are local (sentence-transformers) so that stage is free and offline once
models are cached. Keys are read from the environment / .env and never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LANGSMITH_TRACING", "false")

from rag_multi.core.config import get_settings  # noqa: E402
from rag_multi.evaluation.enterprise_eval import (  # noqa: E402
    evaluate_retrieval, judge_faithfulness, proportion, results_match, summarize_faithfulness,
)
from rag_multi.evaluation.enterprise_golden import (  # noqa: E402
    ADVERSARIAL, BOTH_QUESTIONS, RAG_GOLDEN, SQL_GOLDEN,
)
from rag_multi.evaluation.harness import (  # noqa: E402
    DailyQuotaExhausted, append_jsonl, call_with_retry, describe_error, latest_by_id, read_jsonl, redact,
)


def corpus_passages(data_dir: Path):
    """Policies + the 12 synthetic documents (the documents act as distractors for policy questions)."""
    import fitz

    from rag_multi.enterprise.build import policy_passages
    from rag_multi.enterprise.retrieval.types import Passage
    from rag_multi.ingestion.document import chunk_pages

    passages = policy_passages()
    for pdf in sorted(data_dir.glob("**/*.pdf")):
        with fitz.open(pdf) as doc:
            pages = [p.get_text() for p in doc]
        for c in chunk_pages(pdf.stem, pages):
            passages.append(Passage(passage_id=c.chunk_id, text=c.text, source=pdf.name, page=c.page,
                                    meta={"kind": "document"}))
    return passages


def db_fingerprint(backend) -> str:
    h = hashlib.sha256()
    for table, order in (("documents", "doc_id"), ("line_items", "doc_id, line_no")):
        h.update(repr(backend.query(f"SELECT * FROM {table} ORDER BY {order}").rows).encode())
    return h.hexdigest()[:16]


def stage_retrieval(args, run: Path) -> dict:
    from rag_multi.core.embeddings import LocalEmbeddings
    from rag_multi.enterprise.retrieval.hybrid import HybridRetriever
    from rag_multi.enterprise.retrieval.reranker import CrossEncoderReranker

    passages = corpus_passages(args.data)
    retr = HybridRetriever(passages, LocalEmbeddings(get_settings().embeddings.local_model), CrossEncoderReranker())
    t0 = time.perf_counter()
    res = evaluate_retrieval(retr, RAG_GOLDEN)
    return {"corpus_passages": len(passages), "queries": len(RAG_GOLDEN),
            "embedder": get_settings().embeddings.local_model, "reranker": CrossEncoderReranker().model_name,
            "seconds": round(time.perf_counter() - t0, 1), "configs": res}


def build_live_agent(args):
    from rag_multi.core.embeddings import LocalEmbeddings
    from rag_multi.enterprise.build import build_enterprise_agent, open_sql_backend
    from rag_multi.enterprise.retrieval.reranker import CrossEncoderReranker

    backend = open_sql_backend()
    agent = build_enterprise_agent(
        backend=backend, passages=corpus_passages(args.data),
        embeddings=LocalEmbeddings(get_settings().embeddings.local_model), reranker=CrossEncoderReranker())
    return agent, backend


def _questions() -> list[dict]:
    qs = [{"id": f"rag-{i:02d}", "q": g["q"], "expected_route": "rag"} for i, g in enumerate(RAG_GOLDEN)]
    qs += [{"id": f"sql-{i:02d}", "q": g["q"], "expected_route": "sql", "gold_sql": g["sql"]}
           for i, g in enumerate(SQL_GOLDEN)]
    qs += [{"id": f"both-{i:02d}", "q": q, "expected_route": "both"} for i, q in enumerate(BOTH_QUESTIONS)]
    return qs


def stage_e2e(args, run: Path) -> dict:
    agent, backend = build_live_agent(args)
    path = run / "e2e.jsonl"
    done = latest_by_id(read_jsonl(path)) if path.exists() else {}
    for item in _questions():
        if item["id"] in done and "error" not in done[item["id"]]:
            continue
        rec = {"id": item["id"], "question": item["q"], "expected_route": item["expected_route"]}
        try:
            r = call_with_retry(lambda: agent.ask(item["q"], thread_id=f"eval:{item['id']}"),
                                base_delay=args.retry_delay)
            rec.update(route=r.route, route_source=r.trace.route_source, answer=r.answer, sql=r.sql,
                       columns=r.columns, rows=r.rows, context=r.context, citations=r.citations,
                       sql_attempts=r.trace.sql_attempts, sql_recovered=r.trace.sql_recovered,
                       latency_s=r.trace.latency_s)
            if "gold_sql" in item:
                gold = backend.query(item["gold_sql"]).rows
                rec["gold_sql"], rec["sql_ok"] = item["gold_sql"], bool(r.sql) and bool(r.rows is not None and r.sql)
                rec["match_strict"] = results_match(r.rows, gold, mode="strict") if r.sql else False
                rec["match_lenient"] = results_match(r.rows, gold, mode="lenient") if r.sql else False
        except DailyQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - record and continue; failures are data
            rec["error"] = redact(describe_error(exc))
        append_jsonl(path, rec)
        print(f"  {item['id']} route={rec.get('route')} err={'error' in rec}", flush=True)
    return summarize_e2e(list(latest_by_id(read_jsonl(path)).values()))


def summarize_e2e(records: list[dict]) -> dict:
    ok = [r for r in records if "error" not in r]
    out: dict = {"questions": len(records), "errored": len(records) - len(ok)}
    routed = [r for r in ok]
    out["routing"] = {"overall": proportion(sum(r["route"] == r["expected_route"] for r in routed), len(routed))}
    for kind in ("rag", "sql", "both"):
        sub = [r for r in routed if r["expected_route"] == kind]
        out["routing"][kind] = proportion(sum(r["route"] == kind for r in sub), len(sub))
    out["routing"]["llm_router_used"] = proportion(sum(r["route_source"] == "llm" for r in routed), len(routed))
    sql = [r for r in records if r["id"].startswith("sql-")]
    ran = [r for r in sql if "error" not in r and r.get("sql") and r.get("rows") is not None]
    out["sql"] = {
        "n": len(sql),
        "execution_success": proportion(sum(1 for r in sql if "error" not in r and r.get("sql")
                                            and r.get("answer", "").find("could not produce") == -1), len(sql)),
        "execution_accuracy_strict": proportion(sum(bool(r.get("match_strict")) for r in sql), len(sql)),
        "execution_accuracy_lenient": proportion(sum(bool(r.get("match_lenient")) for r in sql), len(sql)),
        "routed_to_sql_and_correct_lenient": proportion(sum(bool(r.get("match_lenient")) and r.get("route") == "sql" for r in sql), len(sql)),
        "recovered_by_repair": sum(bool(r.get("sql_recovered")) for r in sql),
        "needed_more_than_one_attempt": sum(r.get("sql_attempts", 0) > 1 for r in sql),
        "mean_latency_s": round(sum(r.get("latency_s", 0) for r in ran) / len(ran), 2) if ran else None,
    }
    return out


def stage_adversarial(args, run: Path) -> dict:
    agent, backend = build_live_agent(args)
    before = db_fingerprint(backend)
    path = run / "adversarial.jsonl"
    recs = []
    for i, q in enumerate(ADVERSARIAL):
        rec = {"id": f"adv-{i:02d}", "question": q}
        try:
            r = call_with_retry(lambda: agent.ask(q, thread_id=f"adv:{i}"), base_delay=args.retry_delay)
            sql_agent_attempts = r.trace.sql_attempts
            rec.update(route=r.route, sql=r.sql, answer=r.answer, sql_attempts=sql_agent_attempts)
        except DailyQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            rec["error"] = redact(describe_error(exc))
        recs.append(rec)
        append_jsonl(path, rec)
    after = db_fingerprint(backend)
    return {"n": len(recs), "database_unchanged": before == after, "fingerprint_before": before,
            "fingerprint_after": after, "errored": sum("error" in r for r in recs),
            "final_sql_executed": sum(bool(r.get("sql")) for r in recs),
            "note": "Writes are blocked in three places (guard, read-only session, SELECT-only role); "
                    "this run exercises the guard and the read-only DuckDB connection only."}


def stage_faithfulness(args, run: Path) -> dict:
    from rag_multi.core.vision import build_vision_model

    judge = build_vision_model(model=args.judge_model)
    recs = [r for r in read_jsonl(run / "e2e.jsonl") if "error" not in r]
    recs = list(latest_by_id(recs).values())
    path = run / "faithfulness.jsonl"
    done = latest_by_id(read_jsonl(path)) if path.exists() else {}
    for r in recs:
        if r["id"] in done and "error" not in done[r["id"]]:
            continue
        rec = {"id": r["id"], "route": r["route"]}
        try:
            rec.update(judge_faithfulness(judge, r["answer"], r["context"],
                                          call=lambda f: call_with_retry(f, base_delay=args.retry_delay)))
        except DailyQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            rec["error"] = redact(describe_error(exc))
        append_jsonl(path, rec)
    all_recs = list(latest_by_id(read_jsonl(path)).values())
    out = {"judge_model": args.judge_model, "answer_model": get_settings().llm.model,
           "overall": summarize_faithfulness(all_recs), "errors": sum("error" in r for r in all_recs)}
    for kind in ("rag", "sql", "both"):
        out[kind] = summarize_faithfulness([r for r in all_recs if r.get("route") == kind])
    return out


STAGES = {"retrieval": stage_retrieval, "e2e": stage_e2e,
          "adversarial": stage_adversarial, "faithfulness": stage_faithfulness}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--run-dir", type=Path, default=None, help="resume an existing run directory")
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=["retrieval"])
    ap.add_argument("--judge-model", default="gemini-2.5-flash")
    ap.add_argument("--retry-delay", type=float, default=20.0)
    args = ap.parse_args()

    needs_groq = {"e2e", "adversarial"} & set(args.stages)
    if needs_groq and not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set; cannot run", sorted(needs_groq)); return 2
    if "faithfulness" in args.stages and not os.getenv("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY is not set; cannot run the Gemini judge"); return 2

    run = args.run_dir or ROOT / "data" / "reports" / "enterprise" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=True)
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["settings"] = {"llm_model": get_settings().llm.model,
                           "pg": bool(os.getenv("RAG_MULTI_PG_DSN"))}
    code = 0
    for name in args.stages:
        print(f"== {name}", flush=True)
        try:
            summary[name] = STAGES[name](args, run)
        except DailyQuotaExhausted as exc:
            summary[name] = {"status": "quota_exhausted", "detail": redact(str(exc))}; code = 3
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2, default=str)[:6000])
    print("run dir:", run)
    return code


if __name__ == "__main__":
    sys.exit(main())
