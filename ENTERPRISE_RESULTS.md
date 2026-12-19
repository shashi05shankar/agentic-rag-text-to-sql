# Enterprise Agentic RAG — measured results

Everything here comes from `scripts/eval_enterprise.py`; raw records live in `data/reports/enterprise/`
(git-ignored) and the run is reproducible. **Read the limits before quoting any number.**

## What was built

| Layer | Implementation | Code |
|---|---|---|
| Router agent | LangGraph `route → {rag, sql} → compose`; LLM classifier with keyword fallback; checkpointer memory | `enterprise/agent.py` |
| Hybrid retrieval | BM25 (`rank-bm25`) + FAISS flat cosine → Reciprocal Rank Fusion → cross-encoder rerank; each stage switchable | `enterprise/retrieval/` |
| Text-to-SQL | Schema-aware prompt (typed columns, descriptions, enumerated values) → guard → execute → bounded repair loop → grounded summary | `enterprise/sql/agent.py`, `schema.py` |
| SQL guardrails | sqlglot AST validation: single `SELECT`, table allow-list, no schema-qualified names, forbidden functions, enforced `LIMIT` | `enterprise/sql/guard.py` |
| Read-only database | PostgreSQL: `SELECT`-only role, `default_transaction_read_only=on`, `statement_timeout` | `docker/postgres/init.sql`, `sql/backend.py` |
| API | `POST /api/v1/enterprise/ask` | `api/enterprise.py` |

## Measured (live, 2026-12-19)

Setup: answer model `openai/gpt-oss-120b` (Groq); local embedder `all-MiniLM-L6-v2`; cross-encoder
`ms-marco-MiniLM-L-6-v2`; judge `gemini-2.5-flash` (different vendor from the answer model).
SQL ran on the **DuckDB** warehouse, not PostgreSQL (see "Not verified").

### Retrieval ablation — complete (24 questions, 35-passage corpus)

| Config | Hit@1 | Hit@3 | Recall@4 | MRR |
|---|---|---|---|---|
| BM25 | 0.58 | 0.75 | 0.81 | 0.69 |
| Vector (FAISS) | **0.83** | 0.88 | 0.90 | **0.86** |
| BM25 + vector, RRF | 0.67 | 0.88 | 0.83 | 0.78 |
| BM25 + vector, RRF + cross-encoder | 0.79 | **0.96** | **0.96** | **0.86** |
| Vector + cross-encoder | 0.79 | 0.96 | 0.96 | 0.86 |

Findings, stated as measured:
- **Fusing BM25 with vectors did not beat vector alone** on this set (MRR 0.78 vs 0.86): BM25 pulls paraphrased
  questions toward lexical near-misses. It only matched or helped on questions that reuse the document's words.
- **The cross-encoder is what helped**: Recall@4 0.83 → 0.96 for the hybrid. But vector+rerank scored the same as
  hybrid+rerank, so this data does **not** show that BM25 adds value once a reranker is present.
- 95% Wilson intervals on Hit@1 are roughly ±0.15–0.18, so differences under ~0.15 between rows are not significant.

### End-to-end — **partial: 38 of 75 questions** (Groq daily request cap reached)

| Metric | Result | n | 95% CI |
|---|---|---|---|
| Routing correct, RAG questions | 21 / 24 (3 sent to "both") | 24 | 0.69–0.96 |
| Routing correct, SQL questions | 14 / 14 | 14 | 0.78–1.00 |
| SQL execution success | 14 / 14 | 14 | 0.78–1.00 |
| SQL execution accuracy, strict | 12 / 14 | 14 | 0.60–0.96 |
| SQL execution accuracy, lenient | 14 / 14 | 14 | 0.78–1.00 |
| Faithfulness, claim-level (judge) | 74 / 77 claims = 96.1% | 37 answers | 0.89–0.99 |
| Faithfulness, all claims supported | 34 / 37 answers = 91.9% | 37 | 0.79–0.97 |

Definitions: *strict* = identical rows and columns; *lenient* = reference columns present, extra columns allowed
(both strict misses were an extra column such as `total` next to `doc_id`). Faithfulness is judged by an LLM and
is not ground truth.

## Not measured / not verified — do not claim

- **95% SQL execution accuracy: NOT supported.** Only the first 14 of 45 SQL questions ran (the easy
  counts/sums/top-1 ones, since questions are ordered by position). 14/14 on those says nothing about joins,
  HAVING or date logic in the other 31. The lower CI bound is 78%.
- **93% faithfulness: NOT reproduced as stated.** Measured 96.1% claim-level / 91.9% answer-level on 37 answers
  with an LLM judge — a different definition and sample from any earlier figure.
- **Repair loop never fired live** (0 of 14 needed a second attempt). It is covered by offline tests only.
- **Adversarial/guardrail run live: not run** (quota). The guard is covered by 34 offline unit tests.
- **PostgreSQL: never run.** No Docker or Postgres on the development machine and no embedded-Postgres wheel for
  Python 3.14. `PostgresBackend`, `docker/postgres/init.sql` and `scripts/seed_postgres.py` are unit-tested with a
  mocked driver only. The "read-only PostgreSQL access" is therefore *implemented, unverified*.
- "Both" route (6 questions) and 31 SQL questions: not run.
- Golden sets were written by the AI assistant, not independent annotators; corpus is synthetic and tiny.

## Reproduce / finish the run

```powershell
python scripts/eval_enterprise.py --stages retrieval
python scripts/eval_enterprise.py --stages e2e adversarial faithfulness --run-dir data/reports/enterprise/live_run1
```
The second command resumes: finished questions are skipped. Groq's `gpt-oss-120b` allowance on this key is
100 requests/day (a full pass needs ~250), so it must be spread over days or run on a higher tier.
