# RAG_MULTI — Multimodal Financial-Charge Explainer

> **Status:** Roadmap / pre-build. Awaiting approval before Phase 1.
> **Package name:** `rag_multi` (matches the directory; rename here if you prefer `chargelens`).

A multimodal AI assistant that **explains an individual financial charge** — "why was I billed
$42.00 by NimbusCloud on 12 May?" — by (1) *seeing* the source document (credit-card statement,
invoice, or receipt) with a vision LLM, (2) *retrieving* the relevant prior charges and billing
policies, and (3) *reasoning* over both to produce a grounded, **citation-backed** answer instead
of a guess.

This is a standalone sibling to ASCIP. It reuses ASCIP's engineering conventions but shares **no
code or data**.

---

## Stack decisions (vs. the pasted framework)

This project **intentionally departs from ASCIP's Gemini-only brief** — per your choice, the LLM is
**Groq**. Groq is inference-only (no embeddings API), so the RAG vector layer stays on Gemini: a
deliberate **hybrid** needing both `GROQ_API_KEY` and `GOOGLE_API_KEY`.

| Framework said | This project does | Why |
|---|---|---|
| Groq + Llama-3.2-Vision / GPT-OSS | **Groq Llama 4 Scout** (`meta-llama/llama-4-scout-17b-16e-instruct`) for chat **and** vision | Groq's Llama-3.2 vision *previews are deprecated*; Scout is Groq's current natively-multimodal model (5 images, JSON mode, tool use). One model covers extraction **and** agent reasoning. `llama-3.1-8b-instant` is text-only — can't see documents. |
| (embeddings unspecified) | **Gemini `gemini-embedding-001`** (hybrid) | Groq has **no embeddings API**, so the RAG vector layer runs on Gemini. Adds `GOOGLE_API_KEY` + free-tier daily-cap handling for the embedding path only. |
| ChromaDB *or* Qdrant | **Chroma (dev) → Qdrant (prod)** seam | Standard dev/prod vector split. |
| Label ~30–50 **real** documents | Generate **synthetic** docs *with ground-truth JSON* | Ground truth is free, so extraction accuracy is measured automatically — no manual labeling. |
| Deploy on AWS/GCP/Azure | Docker Compose (init/api/ui) + Postgres/Qdrant seam | Cloud target left as a documented seam. |

**Docling, LangChain/LangGraph, Streamlit, FastAPI, LangSmith, Ragas/DeepEval all stay unchanged.**
The genuinely *new* muscle this project shows off vs. your existing text-RAG work is **vision-based
document understanding (Llama 4 Scout) + layout-aware parsing (Docling)**.

---

## Architecture (target end-state)

```
                    ┌──────────────┐     ┌───────────────────────────┐
  synthetic docs →  │  GENERATION  │ →   │ ground-truth JSON + PDF/PNG│
  (Phase 1)         └──────────────┘     └───────────────────────────┘
                                                     │
                            ┌────────────────────────┴───────────┐
                            ▼                                     ▼
                    ┌───────────────┐                    ┌──────────────┐
   Docling parse →  │   INGESTION   │  ← Scout vision    │  WAREHOUSE   │  DuckDB (dev)
   layout chunks    │  (extraction) │  structured fields │ docs/line_   │  Postgres (prod)
                    └───────┬───────┘                    │  items       │
                            │  extracted records          └──────┬───────┘
                            ▼                                     │
                    ┌───────────────┐                            │  lookup_prior_charges
   policy + prior → │      RAG      │  Chroma (dev)              │
   invoices corpus  │  (retrieval)  │  Qdrant (prod)             │
                    └───────┬───────┘  Gemini embeddings          │
                            │  cited chunks                       │
                            ▼                                     ▼
                    ┌────────────────────────────────────────────────┐
                    │            AGENT  (LangGraph loop)              │
                    │  tools: extract_charge · retrieve_policy ·      │
                    │  lookup_prior_charges · compare_charges         │
                    │  → grounded, cited natural-language explanation │
                    └───────────────────────┬────────────────────────┘
                                            │
                        ┌───────────────────┴──────────────────┐
                        ▼                                       ▼
                 ┌─────────────┐                        ┌──────────────┐
                 │  FastAPI    │  ← httpx (thin) ←       │  Streamlit   │  upload · fields · chat
                 │  /api/v1    │                        │  UI          │
                 └─────────────┘                        └──────────────┘

  Cross-cutting: EVALUATION (extraction acc · Ragas · retrieval recall · LangSmith traces)
```

---

## Folder structure

```
RAG_MULTI/
├─ src/rag_multi/
│  ├─ core/          # config, logging, Gemini LLM seam, embedding seam, resilience (rate/quota)
│  ├─ generation/    # synthetic persona + doc models, renderers (PDF/PNG), ground-truth writer
│  ├─ ingestion/     # Docling parsing, Gemini-vision extractor, Pydantic field schemas
│  ├─ warehouse/     # DuckDB(dev)/Postgres(prod) seam, schema, loaders, query helpers
│  ├─ rag/           # corpus build, heading-aware chunking, Chroma(dev)/Qdrant(prod) index seam
│  ├─ agents/        # typed tools, hand-assembled LangGraph loop (model injectable for tests)
│  ├─ api/           # FastAPI app, routers, dependencies
│  ├─ ui/            # Streamlit pages (thin client, httpx only)
│  └─ evaluation/    # extraction accuracy, Ragas, retrieval recall@k, golden-question harness
├─ scripts/          # generate_data · extract · build_index · chat · run_eval  (all --dry-run capable)
├─ tests/            # pytest; hermetic (fake embeddings + ScriptedModel, no network)
├─ configs/          # persona.yaml, doc-mix.yaml, model/rag settings
├─ data/             # generated docs, ground truth, warehouse, vector index (gitignored)
├─ README.md · ROADMAP.md · pyproject.toml · Dockerfile · docker-compose.yml · .env.example
```

Every module carries the ASCIP-style docstring header: **Purpose / Responsibilities / Dependencies
/ Future extensions**. Type hints throughout. No tutorial code, no giant `main.py`.

---

## Phase plan

Each phase lands with passing tests before the next begins. `▶` marks the first build target.

### Phase 0 — Scaffold & core seams  ▶
- `pyproject.toml`, venv (Python 3.14), `.env.example`, configs, `.gitignore`, README skeleton.
- `core/`: config loader, structured logging, **Groq LLM seam** (`ChatGroq`, `langchain-groq`,
  default `meta-llama/llama-4-scout-17b-16e-instruct`, model injectable for tests),
  **embedding seam** (`google`=`gemini-embedding-001` / `fake`=deterministic for tests — embeddings
  stay on Gemini since Groq has none), **resilience** (Groq rate limits + carry over ASCIP's Gemini
  free-tier facts for the embedding path: **20/day** cap, `InMemoryRateLimiter`, fail-fast on daily quota).
- Smoke tests + a `--dry-run` path that runs with **neither** `GROQ_API_KEY` nor `GOOGLE_API_KEY`.

### Phase 1 — Synthetic document generation
- A fictional cardholder persona + vendor set (recurring subscriptions, one-off buys, an FX charge,
  a refund, a late fee) defined in `configs/persona.yaml`.
- Generate three doc types: **credit-card statements, invoices, receipts** as **structured records
  → rendered to PDF/PNG** (ReportLab/HTML render). Each doc emits paired **ground-truth JSON**
  (vendor, line items, subtotal, tax, total, billing date, charge ids).
- This ground truth is the eval oracle for Phase 2 (no manual labeling — satisfies synthetic-only).
- Tests: schema validity, totals reconcile (Σ line items + tax = total), files render.

### Phase 2 — Ingestion & vision extraction *(the differentiator)*
- **Docling** parses PDF/image → layout-aware text chunks.
- **Scout-vision extractor** (Groq Llama 4 Scout, JSON mode): document image → strict Pydantic
  schema (fields + line items), with a Docling-text fallback and cross-check.
- Load extracted records into the **warehouse** (`documents`, `line_items` tables in DuckDB).
- Extraction validated against Phase 1 ground truth → **field-extraction accuracy** metric.
- Tests: extractor runs offline via a stubbed vision model; loader + schema round-trip.

### Phase 3 — Retrieval layer (RAG)
- Synthetic **policy corpus**: foreign-transaction fee, late-fee, refund/chargeback, subscription
  renewal, proration terms — the documents an explanation actually needs to cite.
- Heading-aware chunking; **Chroma** index with the Gemini embedding seam (fake embeddings in tests).
- `retrieve_policy` returns cited chunks; graceful no-index behavior.
- Tests: chunking boundaries, retrieval hits expected clause with fake embeddings.

### Phase 4 — Agent / orchestration
- Hand-assembled **LangGraph** loop (model injectable → offline `ScriptedModel` tests, mirrors ASCIP).
- Typed tools: `extract_charge_context`, `lookup_prior_charges` (DuckDB), `retrieve_policy` (RAG),
  `compare_charges`. Standalone-question rewriting + conversational memory.
- Flow: NL query → locate/verify the charge in the doc (Scout vision) → pull prior charges + policy →
  **grounded, cited explanation**. Scout handles both the vision and the reasoning turns.
- Tests: scripted multi-tool trajectory end-to-end, no network.

### Phase 5 — API + UI
- **FastAPI** `/api/v1`: upload doc, extract, explain/chat. Per-request read-only warehouse conns;
  agent built lazily behind a lock; `503` without key (ASCIP pattern).
- **Streamlit**: upload image/PDF → show extracted fields → conversational Q&A with inline citations.
  Thin client (httpx only, no business logic).
- Manual live check in-browser (uvicorn + streamlit).

### Phase 6 — Evaluation
- **Field-extraction accuracy** vs synthetic ground truth (deterministic).
- **Ragas** `faithfulness` + `context_precision` on a golden Q&A set generated from the warehouse.
- **Retrieval recall@k** on a labeled query set.
- **LangSmith** tracing for latency/cost; token-cost logging.
- Harness runs partial + resumable under free-tier daily caps (ASCIP lesson).

### Phase 7 — Deploy & packaging
- `Dockerfile` + `docker-compose.yml` (init/api/ui, Postgres for prod warehouse, Qdrant for prod
  vectors). Chroma→Qdrant and DuckDB→Postgres documented as swap-in seams.
- README with run instructions + the resume-metrics population guide below.

---

## Resume-metric mapping (populate after Phase 6)

| Metric | Source in this build |
|---|---|
| Field-extraction accuracy (vendor/amount/date) | Phase 2 vs Phase 1 ground truth — automatic, no labeling |
| Answer faithfulness / groundedness | Phase 6 Ragas `faithfulness` + `context_precision` |
| Retrieval accuracy | Phase 6 recall@k on labeled queries |
| Latency / cost per query | Phase 6 LangSmith traces |
| Manual-lookup time reduction | Estimated against a scripted manual baseline (synthetic, no real users needed) |

---

## Open choices (safe to defer — sensible defaults chosen)
- **Doc renderer:** ReportLab (pure-Python, no headless-browser dep). Swap to HTML→PDF later if you
  want richer layouts.
- **Package name:** `rag_multi`. Say the word to make it `chargelens`.
- **Keys:** hybrid stack needs `GROQ_API_KEY` (chat + vision) **and** `GOOGLE_API_KEY` (embeddings only).
- **LangSmith/Ragas:** wired as Phase 6 seams; the Gemini embedding path is the only free-tier-capped
  piece, so build the index on a fresh Gemini quota day.
