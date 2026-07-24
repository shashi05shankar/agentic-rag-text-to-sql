# Multimodal Document Intelligence

> A multimodal AI assistant that **explains individual financial charges** — *"why was I billed
> $5.49 by SkyMiles Air on 26 Jan?"* — by combining **vision-based document understanding** with
> **retrieval-augmented reasoning** over billing history and policy, returning grounded,
> **citation-backed** answers instead of guesses.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <img alt="Tests" src="https://img.shields.io/badge/tests-54%20passing-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## Overview

Finance and operations teams manually cross-reference statements, invoices, and receipts to explain
a single line-item charge — slow and error-prone when the answer depends on a *prior* invoice or a
billing policy living in a separate document.

This project automates that. It **sees** the source document with a vision LLM (Gemini), **retrieves**
the relevant prior charges (a DuckDB warehouse) and billing policies (a Chroma vector index), and
**reasons** over both with a tool-calling agent (LangGraph + Groq) to produce a grounded explanation
with citations.

All data is **100% synthetic** and generated with paired ground-truth JSON, so field-extraction
accuracy is graded **automatically — no manual labeling.**

### Example

> **Q:** Why was I charged a $5.49 foreign transaction fee from SkyMiles Air?
>
> **A:** The $5.49 fee was charged because the purchase was processed outside the United States.
> It is **3% of the U.S.-dollar amount** of the qualifying purchase ($182.99), posted as a separate
> line item immediately after the related charge.
> *Sources: `foreign_transaction_fee › How the fee is calculated`, `… › Example`.*

---

## Features

- 🧾 **Multimodal extraction** — reads statements, invoices, and receipts (PDF/image) into a strict
  typed schema with a vision LLM.
- 🔎 **Grounded, cited answers** — every explanation is backed by retrieved policy passages and
  warehouse lookups; no ungrounded claims.
- 🧠 **Tool-calling agent** — a hand-assembled LangGraph loop selects among four tools
  (`find_charge`, `lookup_prior_charges`, `compare_charges`, `retrieve_policy`).
- 🗂️ **Structured warehouse** — DuckDB tables of documents + line items power historical lookups.
- 📚 **RAG over billing policy** — heading-aware chunking + Chroma vector search over a synthetic
  policy corpus.
- 🧪 **Automatic evaluation** — field-extraction accuracy, retrieval recall@k / MRR, plus Ragas
  faithfulness and LangSmith tracing seams.
- 🔌 **Pluggable seams** — swap PyMuPDF↔Docling, Chroma↔Qdrant, DuckDB↔Postgres via config.
- ✅ **Hermetic tests** — 54 tests run with no keys and no network (models injected, embeddings faked).
- 🐳 **Containerized** — one image serves the API and UI; Docker Compose orchestrates init/api/ui.

---

## Architecture

```mermaid
flowchart TD
    subgraph Generation["1 · Synthetic generation"]
        G[Persona + vendor catalog] --> D[Statements / invoices / receipts<br/>PDF + PNG + ground-truth JSON]
    end

    subgraph Ingestion["2 · Ingestion"]
        D -->|PNG| V[Gemini 2.5 Flash<br/>vision extraction]
        D -->|PDF text| P[PyMuPDF / Docling parser]
        V --> W[(DuckDB warehouse<br/>documents · line_items)]
    end

    subgraph Retrieval["3 · RAG"]
        POL[Policy corpus] --> C[Heading-aware chunking]
        C --> E[Gemini embeddings]
        E --> CH[(Chroma vector index)]
    end

    subgraph Agent["4 · LangGraph agent — Groq llama-3.3-70b"]
        Q[User question] --> A{{Agent loop}}
        A -->|find_charge| DOC[Current document]
        A -->|lookup_prior_charges / compare_charges| W
        A -->|retrieve_policy| CH
        A --> ANS[Grounded, cited answer]
    end

    subgraph Serving["5 · Serving"]
        API[FastAPI /api/v1] --- UI[Streamlit UI]
    end

    subgraph Eval["6 · Evaluation"]
        EX[Extraction accuracy] & RC[Retrieval recall@k] & RG[Ragas faithfulness]
    end

    Ingestion --> Agent
    Retrieval --> Agent
    Agent --> Serving
```

Vision runs on **Gemini** (Groq exposes no vision model); the agent's reasoning/tool-calling runs on
**Groq**; embeddings run on **Gemini**. See [ROADMAP.md](ROADMAP.md) for the full per-phase design.

---

## Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Vision (extraction) | **Gemini 2.5 Flash** | Natively multimodal; reads document images. `GOOGLE_API_KEY` |
| Agent reasoning | **Groq `llama-3.3-70b-versatile`** | Fast tool-calling for the LangGraph loop. `GROQ_API_KEY` |
| Embeddings | **Gemini `gemini-embedding-001`** | Groq has no embeddings API. `GOOGLE_API_KEY` |
| Orchestration | **LangGraph** · LangChain-core | Hand-assembled `StateGraph` agent |
| Parsing | **PyMuPDF** (default) · Docling (optional) | Layout-aware seam for scanned docs |
| Vector store | **Chroma** (dev) → Qdrant (prod) | |
| Warehouse | **DuckDB** (dev) → Postgres (prod) | |
| Document render | **ReportLab** + PyMuPDF | Structured record → PDF → PNG |
| API / UI | **FastAPI + Uvicorn** · **Streamlit** | UI is a thin httpx client |
| Evaluation | **Ragas** · **LangSmith** | Optional `[eval]` extra |
| Validation | **Pydantic v2** · pydantic-settings | Typed everything |
| Packaging | **Docker + Compose** | init / api / ui + prod seams |

---

## Installation

```bash
# 1. Clone
git clone <your-repo-url> multimodal-document-intelligence
cd multimodal-document-intelligence

# 2. Virtual environment (Python 3.12+)
python -m venv .venv
.venv\Scripts\activate                 # Windows
# source .venv/bin/activate            # Linux / macOS

# 3. Install
pip install -e ".[dev]"

# 4. Configure keys (optional — the pipeline scaffolds & tests without them)
cp .env.example .env                   # add GOOGLE_API_KEY and GROQ_API_KEY
```

### Run the pipeline

```bash
python scripts/generate_data.py          # synthetic docs → PDF/PNG + ground truth
python scripts/extract.py                # build warehouse; grade vision extraction (needs GOOGLE key)
python scripts/build_index.py            # build Chroma policy index (needs GOOGLE key)
python scripts/chat.py --doc-id stmt-0014 \
    --question "Why was I charged a foreign transaction fee?"   # needs both keys
python scripts/run_eval.py               # evaluation report → data/reports/eval.json
```

### Serve the app

```bash
uvicorn rag_multi.api.app:app --reload   # API  → http://localhost:8000  (/docs for OpenAPI)
streamlit run src/rag_multi/ui/app.py    # UI   → http://localhost:8501
```

### Docker

```bash
docker compose run --rm init             # generate data + warehouse + index
docker compose up api ui                 # API :8000 · UI :8501
docker compose --profile prod up         # + Postgres & Qdrant (prod backend seams)
```

### Test

```bash
pytest                                   # 54 tests, hermetic (no keys, no network)
```

**Keys:** Gemini (`GOOGLE_API_KEY`) powers vision extraction + embeddings; Groq (`GROQ_API_KEY`)
powers agent reasoning. Everything else runs offline.

---

## Project structure

```
multimodal-document-intelligence/
├── src/rag_multi/
│   ├── core/            # config, logging, LLM/vision/embedding seams, resilience
│   ├── generation/      # synthetic persona, doc models, generator, PDF/PNG render
│   ├── ingestion/       # parser, Gemini-vision extractor, grading, canonical schema
│   ├── warehouse/       # DuckDB store (documents + line_items) and queries
│   ├── rag/             # chunking, Chroma vector index, policy retriever
│   ├── agents/          # LangGraph agent, tools, prompts, state
│   ├── api/             # FastAPI app, routes, dependencies, catalog
│   └── ui/              # Streamlit thin client + httpx API client
├── scripts/             # generate_data · extract · build_index · chat · run_eval
├── knowledge/policies/  # authored synthetic billing-policy corpus (markdown)
├── configs/             # default.yaml · persona.yaml
├── tests/               # 54 hermetic pytest tests
├── Dockerfile · docker-compose.yml · pyproject.toml · ROADMAP.md
```

---

## Results (live run · 12 synthetic documents)

| Metric | Value | Source |
|---|---|---|
| **Field-extraction accuracy** | **81.2%** — vendor / date / total each **100%**, line-amount recall **100%** | `scripts/extract.py` |
| **Retrieval recall@4 / MRR** | **1.00 / 1.00** (n = 10 golden Q&A) | `scripts/run_eval.py` |
| Answer faithfulness / context precision | *Ragas (`[eval]` extra)* | `scripts/run_eval.py` |
| Latency / cost per query | *LangSmith traces* | `LANGSMITH_TRACING=true` |

Extraction is graded automatically against synthetic ground truth. The lower exact line-count
component reflects the vision model surfacing summary rows (subtotal/tax, statement balances) as line
items — prompt-tunable, not a field error.

---

## Roadmap

- [ ] **Prompt tuning** — instruct the extractor to exclude summary rows (lifts exact line-count).
- [ ] **Ragas faithfulness** — wire the live faithfulness / context-precision pass into CI reports.
- [ ] **Upload → explain session** — link an uploaded document to the explanation flow end to end.
- [ ] **Qdrant + Postgres** — promote the prod backend seams from Compose profiles to first-class.
- [ ] **Docling backend** — enable layout-aware parsing for scanned / photographed documents.
- [ ] **Multi-page statements** — multi-image vision extraction for long documents.
- [ ] **Streaming answers** — token streaming through the API to the UI.
- [ ] **Dispute workflow** — a `file_dispute` tool and chargeback guidance path.

---

## License

MIT — see [LICENSE](LICENSE). All data, personas, vendors, and policies are fictional.
