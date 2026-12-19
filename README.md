<div align="center">

# 📄 Multimodal Document Intelligence Platform

### Upload anything. Ask anything. Get grounded, cited answers you can trust.

An enterprise-grade AI platform that ingests **PDFs, images, spreadsheets, and Office documents**,
preserves them in full, and answers natural-language questions over **one document or many at once** —
with **conversational memory**, **source citations**, and **confidence scoring**.

<p>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white"></a>
  <a href="https://streamlit.io/"><img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a>
  <a href="https://www.langchain.com/langgraph"><img alt="LangGraph" src="https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C"></a>
  <a href="https://www.trychroma.com/"><img alt="ChromaDB" src="https://img.shields.io/badge/Vectors-ChromaDB-FCB000"></a>
  <a href="https://groq.com/"><img alt="Groq" src="https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-F55036"></a>
  <a href="https://ai.google.dev/"><img alt="Gemini" src="https://img.shields.io/badge/Vision%20%26%20Embeddings-Gemini-4285F4?logo=google&logoColor=white"></a>
</p>
<p>
  <a href="#16-testing"><img alt="Tests" src="https://img.shields.io/badge/tests-87%20passing-brightgreen"></a>
  <a href="#16-testing"><img alt="Coverage" src="https://img.shields.io/badge/test%20mode-hermetic%20(no%20keys%2Fnetwork)-brightgreen"></a>
  <a href="#9-parser-architecture"><img alt="Architecture" src="https://img.shields.io/badge/design-Open%2FClosed%20%C2%B7%20SOLID-blueviolet"></a>
  <a href="https://opensource.org/licenses/MIT"><img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
</p>

</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Screenshots](#3-screenshots)
4. [Architecture Diagram](#4-architecture-diagram)
5. [System Workflow](#5-system-workflow)
6. [Supported Document Types](#6-supported-document-types)
7. [Project Structure](#7-project-structure)
8. [Technology Stack](#8-technology-stack)
9. [Parser Architecture](#9-parser-architecture)
10. [RAG Pipeline](#10-rag-pipeline)
11. [Conversation Memory](#11-conversation-memory)
12. [Multi-Document Reasoning](#12-multi-document-reasoning)
13. [Confidence Scoring](#13-confidence-scoring)
14. [Source Citations](#14-source-citations)
15. [Performance Optimizations](#15-performance-optimizations)
16. [Testing](#16-testing)
17. [Installation](#17-installation)
18. [Usage](#18-usage)
19. [Example Questions](#19-example-questions)
20. [Design Decisions](#20-design-decisions)
21. [Implementation Phases](#21-implementation-phases)
22. [Future Improvements](#22-future-improvements)
23. [Contributing](#23-contributing)
24. [License](#24-license)
25. [Acknowledgements](#25-acknowledgements)

---

## Enterprise agentic mode

A LangGraph router sends each question to **document RAG**, a **guarded Text-to-SQL agent**, or both.

```mermaid
flowchart LR
    Q[Question] --> R{Router<br/>LLM + keyword fallback}
    R -->|policy / document| H[Hybrid retrieval<br/>BM25 + FAISS → RRF → cross-encoder]
    R -->|numbers / lists| S[Text-to-SQL<br/>schema-aware prompt]
    S --> G{SQL guard<br/>sqlglot AST}
    G -->|blocked / DB error| S
    G -->|SELECT only| D[(PostgreSQL<br/>read-only role)]
    R -->|both| H
    H --> C[Compose grounded answer<br/>+ citations]
    D --> C
```

| Piece | Where |
|---|---|
| Router agent with conversation memory | `src/rag_multi/enterprise/agent.py` |
| Hybrid retrieval (BM25, FAISS, RRF, reranker) | `src/rag_multi/enterprise/retrieval/` |
| Text-to-SQL, schema catalog, guardrails, backends | `src/rag_multi/enterprise/sql/` |
| Read-only Postgres role + seed | `docker/postgres/init.sql`, `scripts/seed_postgres.py` |
| Evaluation (retrieval ablation, SQL accuracy, faithfulness) | `scripts/eval_enterprise.py` |

API: `POST /api/v1/enterprise/ask`. **Measured results, and what is not yet verified, are in
[ENTERPRISE_RESULTS.md](ENTERPRISE_RESULTS.md)** — including that BM25 fusion did not beat
vector-only retrieval on the small test set, while the cross-encoder raised Recall@4 from 0.83 to 0.96.

## 1. Project Overview

### The problem

Modern organizations run on documents — invoices, contracts, financial statements, spreadsheets,
research reports, board decks. The information people actually need is **spread across formats and
across files**: an invoice number lives in a PDF, a customer's spend lives in an Excel sheet, a risk
disclosure lives in a Word document, and a launch date lives in a PowerPoint speaker note. Answering
even a simple business question often means opening five files and cross-referencing them by hand.

Teams have tried to solve this with "chat with your PDF" tools. In practice, those tools fall short
in ways that matter for real work:

| Limitation of typical tools | Consequence |
|---|---|
| **Single format** (PDF-only) | Excel, Word, and PowerPoint are unsupported or silently mangled |
| **Single document** | No way to *compare* two documents or *summarize a whole folder* |
| **Schema-only extraction** | The model answers from a tiny extracted JSON and says "not available" for fields that are plainly on the page |
| **No memory** | Every question starts from scratch; follow-ups like *"and their GST number?"* break |
| **No citations** | You cannot verify where an answer came from |
| **Ungrounded generation** | The model confidently hallucinates |
| **Monolithic code** | Adding a new file type means rewriting the ingestion path |

### How this platform is different

The **Multimodal Document Intelligence Platform** was engineered to remove every one of those
limitations, as a series of deliberate architectural decisions rather than a single prompt:

- **Multimodal ingestion.** A pluggable parser layer turns *any* supported file type — PDF, image,
  CSV, Excel, Word, PowerPoint — into one **`UnifiedDocument`** representation. Vision models read
  scanned pages and photos; digital documents keep their exact text layer; spreadsheets keep both a
  human-readable table *and* a reconstructable DataFrame.
- **Nothing is discarded.** The complete document is preserved (every page, sheet, slide, table,
  and speaker note), chunked, and embedded — so *any* value that appears in the document is
  retrievable, not just the handful of fields a fixed schema anticipated.
- **Cross-document reasoning.** All documents live in a **single, metadata-filtered vector
  collection**, so the assistant can answer over one document, a selected subset, or everything at
  once — enabling *compare*, *find inconsistencies*, and *summarize all*.
- **Conversational memory.** A **LangGraph checkpointer** with per-session `thread_id`s gives the
  assistant true multi-turn memory, so follow-up questions resolve against earlier turns.
- **Grounded and cited.** Every answer is produced with a deterministic **retrieve-then-read**
  pipeline and returns **source citations** (document, page, snippet) and a **retrieval-confidence
  score**.
- **Open for extension, closed for modification.** New document types (and, later, audio/video)
  register into the parser registry without touching the pipeline or existing parsers.

The result is not a demo notebook. It is a service-oriented system — **FastAPI backend, Streamlit
frontend, 87 hermetic tests, a clean modular architecture** — that behaves like a product.

> **A note on honesty.** This project runs on free-tier API keys and uses a session-scoped in-memory
> document store. It is engineered *like* production software (typed, tested, layered, seam-based) and
> the roadmap to full production hardening — persistence, auth, deployment — is documented in
> [§22](#22-future-improvements). Nothing in this README is aspirational: every feature described is
> implemented and covered by tests.

---

## 2. Key Features

Each feature below is a working capability, not a bullet on a slide.

### 🔍 Vision-based document understanding
Images and scanned PDFs are transcribed to structured Markdown by a **vision LLM (Gemini 2.5 Flash)**.
The model preserves field labels and values (invoice number, GST/PAN, billing address, totals),
tables, and layout — capturing information an OCR-free text extractor would miss entirely.

### 🗂️ Full document preservation
Unlike schema-only extractors, the platform keeps the **entire document**: per-page text for PDFs,
per-sheet tables for spreadsheets, per-slide content and speaker notes for decks, headings and tables
for Word. This is *the* reason the assistant can answer a question about any field that appears in the
source — the field was never thrown away.

### 📚 Retrieval-Augmented Generation over your documents
Preserved text is chunked, embedded with **Gemini embeddings**, and indexed in **ChromaDB**. At query
time the most relevant passages are retrieved and handed to the LLM, which answers **only from those
passages** — grounding every response in the actual document.

### 🧠 ChatGPT-style conversation memory
A **LangGraph `MemorySaver` checkpointer** keyed by a per-session `thread_id` remembers the whole
conversation. Follow-ups such as *"Who is the vendor?"* → *"What is their GST number?"* → *"Where are
they located?"* resolve correctly against prior turns. The Streamlit UI mirrors this with a persistent
`st.chat_message` transcript — answers never disappear.

### 🔗 Cross-document reasoning & comparison
Because all documents share one metadata-filtered collection, a single query can span **all documents
or a selected subset**. The assistant can *compare an invoice with a receipt*, *find inconsistencies
across contracts*, or *summarize every uploaded document* — each fact attributed to its source file.

### 🧾 Document library
A server-side library keeps every ingested document available for the whole session (file name, type,
segment/page count, chunk count, structured-data flag, upload time), with **view, delete, and
re-index** actions.

### 🧩 Enterprise parser architecture (Open/Closed)
A `DocumentParser` protocol plus a `ParserRegistry` means adding a new file type is a matter of writing
one class and registering one line — **no changes to the pipeline or existing parsers**.

### 🧱 Unified document representation
Every parser emits the same **`UnifiedDocument`** (segments + tables + metadata + optional structured
fields). The entire downstream stack — chunking, embeddings, retrieval, memory, generation — is
**format-agnostic** because it only ever sees `UnifiedDocument`.

### 📊 Structured tables + DataFrame reconstruction
Spreadsheet and Office tables are preserved in **two representations at once**: a Markdown form (for
RAG) *and* a structured `records` + `columns` form with **`to_dataframe()`**. This is the hook that
lets a future analytical engine (DuckDB / pandas / SQL) compute over tables **without redesigning the
parser layer**.

### 📎 Source citations
Every answer returns citations — **source document, page/segment number, retrieved snippet, and
similarity score** — so a human (or an auditor) can verify the answer against the original.

### 🎯 Confidence scoring
Each answer carries a **retrieval-confidence score** (0–1) and a high / medium / low label, surfaced
with a traffic-light in the UI. It is an honest signal of *how well the retrieved context matched the
question* (see [§13](#13-confidence-scoring) for exactly what it does and does not mean).

### ⚙️ Modular, testable architecture
Clean separation of concerns (`core`, `ingestion`, `rag`, `agents`, `api`, `ui`), dependency-injected
seams, and **87 hermetic tests** that run with **no API keys and no network**.

---

## 3. Screenshots

> _Placeholders — replace with real screenshots/GIFs before publishing._

| View | Screenshot |
|---|---|
| **Document Q&A — single document** | `docs/screenshots/single-doc-chat.png` |
| **Cross-document comparison** | `docs/screenshots/multi-doc-compare.png` |
| **Document library** | `docs/screenshots/document-library.png` |
| **Answer with citations & confidence** | `docs/screenshots/citations-confidence.png` |
| **FastAPI OpenAPI docs (`/docs`)** | `docs/screenshots/openapi.png` |

<div align="center">
  <em>📸 Insert a 20–30s demo GIF here: upload → ask → follow-up → compare across documents.</em>
</div>

---

## 4. Architecture Diagram

```
                          ┌──────────────────────────────────────────────┐
                          │            STREAMLIT UI (thin client)          │
                          │   Upload · Document Library · Chat (memory)    │
                          │   Single-document  ·  Across-documents mode    │
                          └───────────────────────┬──────────────────────┘
                                                  │  httpx (REST)
                                                  ▼
                          ┌──────────────────────────────────────────────┐
                          │                  FastAPI  /api/v1              │
                          │  /uploads  /uploads/{id}/ask  /ask-multi       │
                          │  /uploads/{id}/reindex   /uploads (library)    │
                          └───────────────────────┬──────────────────────┘
                                                  ▼
   ╔══════════════════════════════ INGESTION PIPELINE ═══════════════════════════════╗
   ║                                                                                  ║
   ║   Uploaded File                                                                   ║
   ║        │                                                                          ║
   ║        ▼                                                                          ║
   ║   ParserRegistry.get(ext)  ──►  DocumentParser  (open/closed, one per type)       ║
   ║        │            ┌───────────┬───────────┬───────────┬───────────┐             ║
   ║        │          PDF        Image      Excel/CSV     Word        PowerPoint       ║
   ║        │        PyMuPDF   Gemini Vision   pandas   python-docx   python-pptx       ║
   ║        │            └───────────┴─────┬─────┴───────────┴───────────┘             ║
   ║        ▼                              ▼                                            ║
   ║   ┌──────────────────────  UnifiedDocument  ──────────────────────┐               ║
   ║   │  segments (page/sheet/slide) · tables (markdown + DataFrame)   │               ║
   ║   │  metadata · optional structured fields                        │               ║
   ║   └───────────────────────────┬───────────────────────────────────┘               ║
   ║                               ▼                                                    ║
   ║          Chunking (page-aware) ──► Gemini Embeddings ──► ChromaDB                  ║
   ║                                              (ONE shared, doc_id-tagged collection)║
   ╚══════════════════════════════════════════════════════════════════════════════════╝
                                                  │
                                                  ▼
   ╔═══════════════════════════════ QUERY / REASONING ══════════════════════════════════╗
   ║   Question                                                                          ║
   ║      │                                                                              ║
   ║      ▼                                                                              ║
   ║   Retriever  ──►  ChromaDB.query(where={"doc_id": … })   (one · subset · all docs)  ║
   ║      │                                                                              ║
   ║      ▼                                                                              ║
   ║   LangGraph  ┌── retrieve ──► generate ──┐    Conversation Memory                   ║
   ║   pipeline   └──────────────────────────┘    (MemorySaver + thread_id)              ║
   ║      │                                                                              ║
   ║      ▼                                                                              ║
   ║   Groq  gpt-oss-120b  ──►  Grounded Answer  +  Citations  +  Confidence            ║
   ╚════════════════════════════════════════════════════════════════════════════════════╝
```

**Canonical data flow:**

```
Parser → UnifiedDocument → Chunking → Embeddings → ChromaDB → Retriever
       → Conversation Memory → Groq → Grounded Answer → Citations + Confidence
```

---

## 5. System Workflow

A step-by-step trace, from a file landing on the server to an answer returning to the user.

**Ingestion (once per uploaded file)**

1. **Upload.** The UI sends the file to `POST /api/v1/uploads`. The API writes it to a temporary
   location.
2. **Parser selection.** `ParserRegistry.get(filename)` picks the parser for the file's extension.
   Unknown types return **HTTP 415** with a clear message.
3. **Parsing → `UnifiedDocument`.** The parser produces segments (pages / sheets / slides), tables
   (dual representation), and metadata. Digital PDFs use their embedded text layer; images and scanned
   PDFs are transcribed by the vision model; spreadsheets and Office files are parsed structurally.
4. **Chunking.** Each segment's text is split into overlapping, locator-tagged windows.
5. **Embedding + indexing.** Chunks are embedded with Gemini embeddings and **upserted into the shared
   ChromaDB collection**, each tagged with `doc_id` and page metadata.
6. **Registration.** The document is added to the session **document store**, immediately available in
   the library.

**Query (per question)**

7. **Request.** The UI calls `POST /uploads/{id}/ask` (single document) or `POST /uploads/ask-multi`
   (across all or selected documents), with a stable `session_id`.
8. **Retrieval.** The retriever queries ChromaDB with a `doc_id` metadata filter, returning the top-k
   most similar chunks (with page + similarity score).
9. **Grounding.** A LangGraph `retrieve → generate` pipeline injects the retrieved passages (plus a
   structured summary if present) into the prompt.
10. **Memory.** If a `thread_id` is present, the checkpointer restores the prior conversation so the
    LLM sees earlier turns; the new turn is persisted.
11. **Generation.** **Groq gpt-oss-120b** answers *only* from the provided passages.
12. **Post-processing.** The system computes **confidence** (top passage similarity), assembles
    **citations** (document · page · snippet · score), and returns a typed response with **processing
    time**.

---

## 6. Supported Document Types

Every type is parsed into the same `UnifiedDocument`, so the rest of the system treats them uniformly.

| Type | Extensions | Parser | Engine | What is extracted |
|---|---|---|---|---|
| **PDF** | `.pdf` | `PdfParser` | **PyMuPDF** (+ vision fallback) | Per-page text from the embedded text layer; **scanned PDFs** are auto-detected and transcribed by the vision model |
| **Images** | `.png .jpg .jpeg .webp .bmp` | `ImageParser` | **Gemini Vision** | Full Markdown transcription — labels, values, tables, layout (OCR-grade understanding) |
| **CSV** | `.csv` | `CsvParser` | **pandas** | Column schema, summary statistics, the table as Markdown **and** as structured records |
| **Excel** | `.xlsx` | `ExcelParser` | **pandas + openpyxl** | One segment per sheet; schema + stats + table (dual representation) |
| **Word** | `.docx` | `WordParser` | **python-docx** | Headings → sections, paragraphs, and tables (in reading order) |
| **PowerPoint** | `.pptx` | `PptxParser` | **python-pptx** | One segment per slide: title, body, tables, and **speaker notes** |

**Vision vs. text extraction.** Digital PDFs and Office files have a real text layer, so they are
parsed *without* an LLM — fast, deterministic, and free. Images and scanned PDFs have no text layer, so
they are transcribed by the vision model. Choosing the right tool per format keeps the common case fast
and the hard case accurate.

---

## 7. Project Structure

The codebase is layered so that each concern is isolated and independently testable.

```
multimodal-document-intelligence/
├── src/rag_multi/
│   ├── core/            # Cross-cutting seams: config, logging, resilience,
│   │                    #   LLM (Groq), vision (Gemini), embeddings (Gemini/fake)
│   ├── ingestion/       # Document representation + extraction
│   │   ├── document.py  #   IngestedDocument, DocumentChunk, DocumentTable, chunking
│   │   ├── schema.py    #   Structured extraction schema (vision → fields)
│   │   ├── extractor.py #   Gemini structured-output vision extractor
│   │   └── parsers/     #   THE OPEN/CLOSED PARSER LAYER
│   │       ├── base.py  #     UnifiedDocument, DocumentParser, ParserRegistry
│   │       ├── pdf.py   #     PdfParser        (PyMuPDF + vision fallback)
│   │       ├── image.py #     ImageParser      (Gemini transcription)
│   │       ├── tabular.py #   CsvParser / ExcelParser (pandas)
│   │       ├── word.py  #     WordParser       (python-docx)
│   │       └── pptx.py  #     PptxParser       (python-pptx)
│   ├── rag/             # Retrieval
│   │   └── corpus_index.py #  CorpusIndex (shared, metadata-filtered) + DocumentView
│   ├── documents/       # Session store + ingestion orchestration
│   │   ├── ingest.py    #   parse → chunk → (returns document + chunks)
│   │   └── store.py     #   DocumentStore: library + shared corpus + reindex/delete
│   ├── agents/          # Reasoning
│   │   └── document_qa.py # DocumentQAAgent + MultiDocumentQAAgent (LangGraph)
│   ├── api/             # FastAPI: app, uploads router, dependencies, schemas
│   └── ui/              # Streamlit thin client + httpx API client
├── scripts/             # Operational scripts (data gen, indexing, eval)
├── tests/               # 87 hermetic tests
├── configs/             # YAML configuration
├── Dockerfile · docker-compose.yml · pyproject.toml
```

<details>
<summary><strong>Also included: an end-to-end "Financial Charge Explainer" demo</strong> (click to expand)</summary>

<br>

The repository also ships a self-contained showcase that predates and complements the platform: a
**Financial Charge Explainer** that generates **synthetic** statements/invoices/receipts, extracts
structured fields with vision, stores them in a **DuckDB** warehouse, retrieves billing policy from a
Chroma index, and uses a **LangGraph agent** to explain a charge with citations. It lives in
`generation/`, `warehouse/`, `rag/vectorstore.py`, `agents/agent.py`, `evaluation/`, and the
`💳 Financial Charge Demo` tab. It demonstrates synthetic-data generation, automated evaluation
(field-extraction accuracy, retrieval recall, Ragas hooks), and an agentic tool-calling loop — and is
kept fully working alongside the document platform.

</details>

---

## 8. Technology Stack

Each choice is a deliberate engineering decision, not a default.

| Layer | Technology | Why it was chosen |
|---|---|---|
| **Reasoning LLM** | **Groq — gpt-oss-120b** | Extremely low-latency inference; a strong open-weight model for grounded reasoning over retrieved context. Groq's speed makes multi-turn chat feel instant. |
| **Vision model** | **Google Gemini 2.5 Flash** | Natively multimodal; reads images and scanned pages and returns structured Markdown. Used precisely where a text layer is absent. |
| **Embeddings** | **Gemini `gemini-embedding-001`** | High-quality semantic embeddings that make retrieval accurate. (The stack is a deliberate hybrid: Groq for reasoning, Gemini for vision + embeddings.) |
| **Vector DB** | **ChromaDB** | Simple to run locally, first-class **metadata filtering** (the key to single-collection multi-document retrieval), and a clean path to Qdrant in production. |
| **Orchestration** | **LangGraph** | A typed state graph with a **checkpointer** gives first-class conversation memory and a composable `retrieve → generate` pipeline. |
| **API** | **FastAPI + Uvicorn** | Async, type-checked request/response models, automatic OpenAPI docs, dependency injection (which powers testable, key-gated seams). |
| **Frontend** | **Streamlit** | Rapid, stateful data-app UI with native chat components (`st.chat_message`, `st.chat_input`) — a thin client with zero business logic. |
| **PDF parsing** | **PyMuPDF** | Fast, dependency-light extraction of the embedded text layer and page rasterization — no system binaries. |
| **Office parsing** | **python-docx / python-pptx** | The standard, well-maintained readers for `.docx` / `.pptx` structure (headings, tables, slides, notes). |
| **Tabular parsing** | **pandas + openpyxl** | Robust CSV/Excel reading, schema inference, summary statistics, and DataFrame reconstruction. |
| **Validation** | **Pydantic v2 + pydantic-settings** | End-to-end typed models and layered configuration (YAML + environment overrides). |
| **Packaging** | **Docker + Docker Compose** | Reproducible builds; a compose profile provisions Postgres + Qdrant as production backend seams. |

---

## 9. Parser Architecture

The parser layer is the clearest expression of the project's engineering philosophy.

### The Open/Closed Principle in practice

> *Software entities should be **open for extension, but closed for modification**.*

Adding a new document type must **never** require editing the ingestion pipeline, the retriever, the
agents, or any existing parser. In this codebase, adding a format is exactly two steps:

1. Write a class that satisfies the `DocumentParser` protocol.
2. Register it in `default_registry()`.

That's it. The pipeline downstream (`UnifiedDocument → chunk → embed → retrieve → generate`) does not
change, because it never depended on the file type in the first place.

### The `DocumentParser` protocol & registry

```python
@runtime_checkable
class DocumentParser(Protocol):
    name: str
    file_type: str
    extensions: tuple[str, ...]
    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument: ...

class ParserRegistry:
    def register(self, parser: DocumentParser) -> "ParserRegistry": ...
    def get(self, filename: str) -> DocumentParser: ...   # raises UnsupportedFileTypeError
```

`ParseContext` carries optional dependencies (e.g. the vision model for images/scanned PDFs) so parser
instances stay stateless and reusable.

### `UnifiedDocument` — one representation to rule them all

Every parser returns the same object:

```python
class UnifiedDocument(BaseModel):
    file_type: str
    segments: list[DocumentSegment]      # a page, sheet, slide, or section
    tables:   list[DocumentTable]        # dual representation (see §20)
    metadata: dict[str, Any]
    structured: ExtractedDocument | None # optional vision-extracted fields
```

A **`DocumentSegment`** generalizes the concept of a "page" so that a PDF page, an Excel sheet, and a
PowerPoint slide are all handled identically by chunking and citation. This single abstraction is why
the platform can add audio/video transcripts later with *zero* downstream changes — a transcript is
just more segments.

---

## 10. RAG Pipeline

The platform uses a **deterministic retrieve-then-read** pipeline (see [§20](#20-design-decisions) for
why this beats agentic tool-calling for document QA).

### Chunking
Each segment's preserved text is split into **overlapping, page-aware windows** (~900 characters with
~150 characters of overlap, breaking on whitespace). Overlap prevents facts from being severed at chunk
boundaries; page metadata is carried through so citations can point to the exact page/segment.

### Embedding
Chunks are embedded with **Gemini `gemini-embedding-001`**. The embedding provider is a **seam**: a
deterministic, numpy-free fake embedder is injected in tests so the entire retrieval stack runs offline.

### Vector search & indexing
All chunks land in **one shared ChromaDB collection** (`documents`), each carrying `doc_id`, `page`,
and `index` metadata. Cosine similarity is the distance metric.

### Retrieval
Retrieval is a single metadata-filtered query:

```python
corpus.retrieve(question, k=6, doc_ids=["doc-abc"])          # one document
corpus.retrieve(question, k=6, doc_ids=["doc-abc","doc-def"]) # a subset
corpus.retrieve(question, k=6)                                 # everything
```

A **`DocumentView`** (`corpus.view(doc_id)`) adapts the shared index to a single-document `.retrieve()`
interface, so the single-document agent is oblivious to the fact that the store is shared.

### Grounding
The retrieved passages (each tagged with its page, and — in multi-document mode — its source filename)
are injected into the system prompt. The LLM is instructed to answer **only** from that context and to
say so plainly when the answer is not present. This is what makes the assistant trustworthy: it cannot
answer from parametric memory alone.

---

## 11. Conversation Memory

The platform implements **true multi-turn memory**, on both ends of the wire.

### LangGraph `retrieve → generate` pipeline
Document QA is a compiled **LangGraph** `StateGraph` with two nodes:

```
START → retrieve → generate → END
```

The graph state separates two concerns deliberately:

```python
class QAState(TypedDict):
    messages: Annotated[list, add_messages]   # PERSISTED conversation (human/AI turns)
    context: str                              # TRANSIENT per-turn retrieved passages
```

- **`messages`** is checkpointed — it *is* the conversation.
- **`context`** is recomputed every turn and **never persisted**, so a long conversation does not
  accumulate stale retrieval blocks (which would bloat tokens and cost). The system prompt + fresh
  context are injected at generation time only.

### `thread_id` and the checkpointer
A process-wide **`MemorySaver` checkpointer** stores conversation state keyed by `thread_id`. The API
composes the thread id from the client's `session_id` and the document (`{session_id}:{doc_id}` for
single-document chat, `{session_id}:multi` for cross-document chat). On each turn, the graph is invoked
with only the *new* human message; the checkpointer restores the rest.

This yields the follow-up behavior users expect:

```
"Who is the seller?"            → NimbusCloud
"What is their GST number?"     → (resolves "their" from memory)
"Where are they located?"       → (resolves "they" from memory)
```

### Frontend memory
The Streamlit UI keeps a per-document transcript in `session_state` and renders it with
`st.chat_message`, so **previous messages never disappear** across reruns — the classic Streamlit
pitfall, solved.

---

## 12. Multi-Document Reasoning

Cross-document questions are first-class, powered by the shared collection.

### How multiple documents are searched
The `MultiDocumentQAAgent` retrieves a **balanced** set of passages — `per_doc_k` chunks from *each*
selected document — rather than a single global top-k. This guarantees that a comparison actually sees
*both* sides, instead of returning ten chunks that all happen to come from one document.

```
for each selected document:
    hits += corpus.retrieve(question, k=per_doc_k, doc_ids=[document.doc_id],
                            query_embedding=shared_vector)   # embedded ONCE (see §15)
```

Each retrieved passage is tagged with its **source filename and page** before being handed to the LLM.

### Comparison
*"Compare the two documents: what is the vendor on each, and which has the higher total?"* The model
receives passages from both files, each labeled by source, and produces an attributed answer:

> *"inv-0041.pdf → NimbusCloud, $41.40; rcpt-0047.pdf → Tavola Trattoria, $58.79. rcpt-0047.pdf has the
> higher total."*

### Summarization & inconsistency detection
Because retrieval can span **all** documents (`doc_ids=None`), the same mechanism powers *"summarize
every uploaded document"* and *"find inconsistencies between these contracts"* — with per-document
citations and conversation memory across the whole set.

---

## 13. Confidence Scoring

Every answer returns a **retrieval-confidence score** and a label.

```python
confidence = max(similarity_of_each_retrieved_passage)   # best passage-to-query cosine, clamped 0–1
label      = "high" if confidence >= 0.7 else "medium" if confidence >= 0.5 else "low"
```

### What it **does** mean
It quantifies **how well the retrieved context matched the question**. A high score means the vector
search found passages that are strongly semantically related to the query — the model had good material
to work with.

**Observed live:** a strongly-supported question scored **0.758 (high)**; an off-topic question
(*"the airspeed velocity of an unladen swallow?"*) scored **0.547** and the model correctly answered
*"not mentioned in the document."*

### What it **does NOT** mean
It is **not** a calibrated probability that the answer is correct, and it is **not** a hallucination
detector. A confident retrieval can still be misread by the LLM. It is an *honest, cheap, useful*
signal — a retrieval-quality gauge — and it is deliberately labeled as such in the UI, not dressed up
as certainty.

---

## 14. Source Citations

Grounding is only trustworthy if it is **verifiable**. Every answer returns structured citations:

```jsonc
{
  "answer": "The invoice number is INV-0042 and the total is $41.40.",
  "sources": [
    { "document": "inv-0041.pdf", "page": 1, "score": 0.758,
      "snippet": "Invoice number  INV-0042 …  Total  $41.40 …" }
  ],
  "retrieved": 1,
  "confidence": 0.758,
  "confidence_label": "high",
  "processing_time_s": 3.43
}
```

**How citations are generated.** During retrieval, each returned chunk carries its `doc_id`, page, and
similarity score. The agent collects the chunks it actually used, de-duplicates them by chunk id, sorts
by score, truncates each to a readable snippet, and (in multi-document mode) resolves each `doc_id` to
its **filename**. The result is a compact, auditable provenance trail: *which document, which page, what
text, how similar* — plus end-to-end **processing time**.

---

## 15. Performance Optimizations

Performance was treated as a design concern, not an afterthought.

### Single query embedding for multi-document retrieval
Naively, answering across *N* documents embeds the query *N* times (once per per-document query). The
`MultiDocumentQAAgent` embeds the query **once** and passes the precomputed vector into every filtered
retrieval:

```python
query_vec = corpus.embed_query(question)              # 1 embedding call
for doc in documents:
    corpus.retrieve(question, doc_ids=[doc.doc_id], query_embedding=query_vec)
```

This turns **N embedding calls into 1** — a real latency and API-quota win, and it is verified by a
test that asserts exactly one `embed_query` call for a three-document query.

### Shared retrieval (single collection)
Migrating from per-document collections to **one metadata-filtered collection** means a cross-document
query is a **single vector search**, not an N-way fan-out across many collections that must be merged
and re-ranked. It also scales the number of documents cleanly and matches the production Qdrant pattern.

### Metadata filtering
`doc_id` metadata makes scoping free: single-document, subset, and all-document retrieval are the same
query with a different `where` clause. No duplicate indexes, no per-document bookkeeping.

### Transient retrieval context
Retrieved passages are held in a **non-persisted** graph channel, so multi-turn conversations do not
accumulate stale context — keeping token usage (and cost) flat as a chat grows.

### Fast-path parsing
Digital documents skip the LLM entirely (PyMuPDF / pandas / python-docx), reserving vision calls for
the genuinely hard case (images and scanned PDFs).

---

## 16. Testing

The suite is **hermetic** — it runs with **no API keys and no network** — by injecting a scripted chat
model and a deterministic fake embedder at every seam. This is what makes the tests fast, free, and
reliable in CI.

> **87 tests, all passing.**

| Category | What it verifies | Examples |
|---|---|---|
| **Unit tests** | Pure logic in isolation | money/table models, chunking windows, confidence labels, resilience classifiers |
| **Parser tests** | Each parser → `UnifiedDocument` | CSV/Excel schema + records, Word sections + tables, PPTX slides + speaker notes, registry open/closed |
| **Retrieval tests** | Corpus index behavior | metadata-filtered retrieval, cross-document retrieval, per-document views, delete-by-metadata |
| **Memory tests** | Conversation continuity | prior turns threaded into context via checkpointer + `thread_id`; single-turn when no thread |
| **Multi-document tests** | Cross-doc reasoning | balanced retrieval, per-document citations, source attribution |
| **Integration (API) tests** | End-to-end over the HTTP surface | upload → library → ask → delete; multi-doc ask; re-index; 503/404/415 paths |
| **Performance tests** | Optimization correctness | multi-doc query embeds exactly once |
| **Coverage sweep** | Every offline type ingests | CSV, XLSX, DOCX, PPTX all produce chunks + a stored document |

Run them:

```bash
pytest            # 87 tests, hermetic
```

---

## 17. Installation

**Prerequisites:** Python 3.12+, and (for live answers) a **Groq API key** and a **Google Gemini API
key**. The pipeline scaffolds, parses, chunks, and tests **without** keys; keys are needed only for the
live embedding / vision / LLM calls.

```bash
# 1. Clone
git clone <your-repo-url> multimodal-document-intelligence
cd multimodal-document-intelligence

# 2. Create a virtual environment (Python 3.12+)
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 3. Install (editable, with dev extras)
pip install -e ".[dev]"

# 4. Configure keys
cp .env.example .env
#   GOOGLE_API_KEY=...   (vision extraction + embeddings)
#   GROQ_API_KEY=...     (reasoning LLM)
```

### Docker

```bash
docker compose up api ui                 # API :8000 · UI :8501
docker compose --profile prod up         # + Postgres & Qdrant (production backend seams)
```

---

## 18. Usage

### Run the services

```bash
# Backend (FastAPI) — interactive OpenAPI docs at http://localhost:8000/docs
uvicorn rag_multi.api.app:app --reload

# Frontend (Streamlit) — http://localhost:8501
streamlit run src/rag_multi/ui/app.py
```

### Talk to the API directly

```bash
# Upload & ingest a document
curl -F "file=@report.pdf;type=application/pdf" http://localhost:8000/api/v1/uploads

# Ask about one document (with conversation memory via session_id)
curl -X POST http://localhost:8000/api/v1/uploads/<doc_id>/ask \
     -H "Content-Type: application/json" \
     -d '{"question":"What is the invoice number?","session_id":"sess-1"}'

# Ask ACROSS all (or selected) documents
curl -X POST http://localhost:8000/api/v1/uploads/ask-multi \
     -H "Content-Type: application/json" \
     -d '{"question":"Compare the vendors on these documents","session_id":"sess-1"}'
```

### Run the tests

```bash
pytest
```

---

## 19. Example Questions

The assistant answers **any information present in the document**, not a fixed field list.

<details>
<summary><strong>📄 PDF / Image (invoices, statements, receipts, reports)</strong></summary>

- "What is the invoice number and the total?"
- "What is the GST / PAN / tax ID on this invoice?"
- "What is the billing address and the due date?"
- "Summarize the risks section of this report."
- "Why is there a foreign transaction fee, and how much is it?"

</details>

<details>
<summary><strong>📊 Excel / CSV</strong></summary>

- "Which customer spent the most in total?"
- "Find all sales above 50,000."
- "What is the average order value by region?"
- "Compare Sheet1 and Sheet2 — what changed?"
- "How many rows are in this dataset, and what are the columns?"

</details>

<details>
<summary><strong>📝 Word</strong></summary>

- "What is the primary risk mentioned in the report?"
- "Summarize the executive summary."
- "List every heading in this document."
- "What does the contract say about termination?"

</details>

<details>
<summary><strong>📽️ PowerPoint</strong></summary>

- "What does the roadmap slide say, and what do the speaker notes add?"
- "Summarize slide 5."
- "What are the Q4 priorities across the deck?"

</details>

<details>
<summary><strong>🔗 Cross-document</strong></summary>

- "Compare the invoice with the receipt — which has the higher total?"
- "Summarize every uploaded document."
- "Find inconsistencies between the contract and the invoice."
- "Which of these documents is a receipt?"
- "Do any two documents reference the same vendor?"

</details>

---

## 20. Design Decisions

The interesting part of any system is *why* it is built the way it is.

<details open>
<summary><strong>Why deterministic retrieve-then-read instead of an agentic tool-calling loop?</strong></summary>

<br>

Document QA was first built as a LangGraph **tool-calling agent** (the model decides when to call a
`search_document` tool). In live testing, the reasoning model on the current provider **deterministically
emitted a non-JSON tool-call format** that the provider rejected (`tool_use_failed`) — even with retries
and temperature changes. Rather than fight a fragile dependency, the design switched to the canonical
**retrieve-then-read** pattern: retrieve first (deterministically), then let the model read and answer.
It is more robust, faster (one LLM call), fully testable offline, and standard for single-document QA.
Agentic multi-tool reasoning is reserved for cross-document work, where it genuinely adds value.

</details>

<details>
<summary><strong>Why a parser registry (Open/Closed)?</strong></summary>

<br>

The set of document formats will only grow (audio and video are on the roadmap). Encoding format
handling as `if/elif` branches would mean every new type edits — and risks breaking — the ingestion
path. A registry makes each parser a self-contained, independently-tested unit and makes "add a format"
an additive, low-risk change. This is the difference between a codebase that ages well and one that
rots.

</details>

<details>
<summary><strong>Why a single <code>UnifiedDocument</code> representation?</strong></summary>

<br>

If chunking, embedding, retrieval, memory, and generation each knew about file types, adding a format
would ripple through all of them. By funneling *every* parser into one representation, the entire
downstream stack is written **once** and is format-agnostic forever. A `DocumentSegment` generalizes
"page" so pages, sheets, slides — and future transcripts — are all handled by the same code.

</details>

<details>
<summary><strong>Why one metadata-filtered collection instead of per-document collections?</strong></summary>

<br>

Per-document collections make single-document delete trivial, but they turn every cross-document query
into an **N-way fan-out** that must be merged and re-ranked — which does not scale and complicates
comparison. A single collection with `doc_id` metadata makes single-doc, subset, and all-doc retrieval
the *same query with a different filter*, scales cleanly, and matches the production Qdrant pattern. The
migration was executed as an isolated, backward-compatible step and verified to change no observable
behavior.

</details>

<details>
<summary><strong>Why preserve structured tables (DataFrame) alongside Markdown?</strong></summary>

<br>

RAG-over-text answers small and medium tabular questions well (the model reads the table and computes).
But precise analytics over *large* tables needs real computation, not retrieval. By preserving each
table as **both** Markdown (for RAG) **and** structured `records` + `to_dataframe()` (for computation),
the architecture is ready to bolt on a DuckDB/pandas/SQL analytical engine **without redesigning the
parser layer** — the structured interface is the stable hook.

</details>

<details>
<summary><strong>Why a hybrid LLM stack (Groq + Gemini)?</strong></summary>

<br>

No single provider was best at everything on the target setup: the reasoning model (Groq gpt-oss-120b)
is fast and strong at grounded text reasoning but has no vision or embeddings on this account; Gemini is
natively multimodal and provides high-quality embeddings. Rather than compromise, the LLM/vision/embedding
providers are **independent, injectable seams** — so the stack uses the best tool for each job and can
be swapped per component without touching the pipeline.

</details>

---

## 21. Implementation Phases

The platform was built as a disciplined, reviewable sequence — each phase independently tested and
verified live before the next began.

| Phase | Theme | What shipped |
|---|---|---|
| **1** | Full-document RAG | Preserve PDFs/images in full; chunk + embed; answer from retrieved chunks (fixes the "schema-only" gap) |
| **2** | Conversation memory | LangGraph checkpointer + `thread_id`; persistent `st.chat` transcript |
| **3** | Parser abstraction | `UnifiedDocument`, `ParserRegistry` (Open/Closed); **Excel + CSV**; structured tables + `to_dataframe()` |
| **4** | Office formats | **Word** (headings/paragraphs/tables) and **PowerPoint** (slides/tables/speaker notes) parsers |
| **5** | Multi-document reasoning | Single **metadata-filtered** corpus (migration); cross-document Q&A; document library; per-document citations |
| **6** | Hardening | **Confidence scores**, single-embedding **performance** optimization, and a **comprehensive test** sweep |

---

## 22. Future Improvements

The architecture was designed so that each of these is an **extension**, not a rewrite.

- **🎙️ Audio & 🎬 Video ingestion.** A transcript is "just more segments" — new parsers register into
  the same registry and flow through the unchanged pipeline.
- **🧮 Analytical query engine (DuckDB / pandas / SQL).** Use the already-preserved structured tables to
  answer *precise* aggregations over large datasets, chosen automatically vs. retrieval per query.
- **🕸️ Knowledge graph.** Extract entities/relationships across documents for graph-based reasoning and
  entity resolution.
- **🔎 OCR improvements.** Layout-aware parsing (e.g. Docling) and table-structure recognition for
  complex scanned documents; the parser seam already anticipates this.
- **💾 Persistence & scale.** Move the session store to a database and the vectors to **Qdrant** (already
  a compose profile) so documents and conversations survive restarts and scale horizontally.
- **🔐 Authentication & multi-tenancy.** Per-user document isolation and access control.
- **☁️ Cloud deployment.** CI/CD, containerized deploy, autoscaling, and observability (LangSmith hooks
  already exist in the evaluation layer).
- **📈 Evaluation dashboard.** Surface the existing Ragas / retrieval-recall / extraction-accuracy
  harness as a live quality dashboard.

---

## 23. Contributing

Contributions are welcome — especially new parsers.

1. **Fork & branch:** `git checkout -b feat/<parser-name>`
2. **Add a parser:** implement the `DocumentParser` protocol in `src/rag_multi/ingestion/parsers/`,
   returning a `UnifiedDocument`.
3. **Register it:** add one line to `default_registry()`.
4. **Test it:** add a parser test (offline) and, ideally, an end-to-end ingest test. Keep the suite
   hermetic — inject fakes, never call live APIs in tests.
5. **Verify:** `pytest` (all 87+ must stay green), then open a PR describing the change.

Please keep the architectural contract intact: parsers produce `UnifiedDocument`, and the downstream
pipeline stays untouched.

---

## 24. License

Released under the **MIT License** — see [LICENSE](LICENSE). All bundled demo data, personas, vendors,
and policies are entirely fictional and synthetic.

---

## 25. Acknowledgements

Built with these excellent open-source and platform projects:

- [**LangGraph** / LangChain](https://github.com/langchain-ai/langgraph) — stateful agent orchestration
- [**ChromaDB**](https://github.com/chroma-core/chroma) — the developer-friendly vector database
- [**FastAPI**](https://github.com/tiangolo/fastapi) & [**Streamlit**](https://github.com/streamlit/streamlit) — backend and UI
- [**PyMuPDF**](https://github.com/pymupdf/PyMuPDF), [**python-docx**](https://github.com/python-openxml/python-docx), [**python-pptx**](https://github.com/scanny/python-pptx), [**pandas**](https://github.com/pandas-dev/pandas) — the parsing toolchain
- [**Groq**](https://groq.com/) & [**Google Gemini**](https://ai.google.dev/) — low-latency reasoning and multimodal understanding

<div align="center">
<br>
<strong>Multimodal Document Intelligence Platform</strong><br>
<em>Upload anything. Ask anything. Get grounded, cited answers you can trust.</em>
<br><br>
⭐ If this project is useful or interesting, consider starring the repository.
</div>
