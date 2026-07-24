"""
Purpose:        Conversational document Q&A over one ingested document (retrieve-then-read).
Responsibilities:
    - Deterministically retrieve the most relevant full-text chunks for the question.
    - Answer grounded in BOTH the structured summary AND those chunks — never JSON-only.
    - Support multi-turn CONVERSATION memory via a LangGraph checkpointer + thread_id, so
      follow-ups ("...and their GST number?") resolve against prior turns.
    - Return the answer with source citations (page, snippet, score) + processing time.
Dependencies:   langgraph (+ checkpoint), langchain-core; rag.document_index; ingestion.document.
    The chat model is INJECTABLE, so the pipeline runs offline against a scripted model.

Graph: START -> retrieve -> generate -> END.
    * `messages` (add_messages, checkpointed): the persisted conversation (human/AI turns).
    * `context` (transient, overwritten each turn): freshly retrieved passages — NOT
      accumulated, so long conversations don't bloat with stale retrievals.
    The system prompt + fresh context are injected at generate time (never persisted).
"""
from __future__ import annotations

import time
from typing import Annotated, Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from rag_multi.ingestion.document import IngestedDocument
from rag_multi.rag.corpus_index import RetrievedDocumentChunk

_SYSTEM_TEMPLATE = """You are a document intelligence assistant answering questions about \
an uploaded {file_type} document named "{filename}" ({page_count} page(s)).

Answer ONLY from the information provided (the structured summary plus the retrieved
passages). Quote exact values when asked for a specific field — invoice number, order id,
GST/PAN, billing/shipping address, dates, totals, names, line items, etc. Cite page numbers
in parentheses when available. Use the earlier conversation to resolve references like
"it"/"they"/"that one". If the answer is genuinely not present, say so plainly.

Structured summary: {summary}"""

_MAX_SOURCES = 6


class QAState(TypedDict):
    messages: Annotated[list, add_messages]   # persisted conversation
    context: str                              # transient, per-turn retrieved passages


class SourceCitation(BaseModel):
    page: int | None
    snippet: str
    score: float
    document: str | None = None   # source filename (set for multi-document answers)


class DocumentAnswer(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieved: int = 0
    processing_time_s: float = 0.0
    # Retrieval confidence: the best passage-to-query cosine similarity (0-1). It reflects
    # how well the retrieved context matches the question, not a guarantee of correctness.
    confidence: float = 0.0
    confidence_label: str = "none"


def _confidence(scores: list[float]) -> tuple[float, str]:
    if not scores:
        return 0.0, "none"
    top = round(max(0.0, min(1.0, max(scores))), 3)
    label = "high" if top >= 0.7 else "medium" if top >= 0.5 else "low"
    return top, label


class DocumentQAAgent:
    """Conversational retrieve-then-read Q&A for a single ingested document."""

    def __init__(self, model: Any, index: Any, document: IngestedDocument,
                 *, k: int = 6, checkpointer: Any | None = None) -> None:
        self.model = model
        self.index = index
        self.document = document
        self.k = k
        self.checkpointer = checkpointer

    def _system_prompt(self) -> str:
        d = self.document
        return _SYSTEM_TEMPLATE.format(
            file_type=d.file_type, filename=d.filename, page_count=d.page_count,
            summary=d.summary_text(),
        )

    def _build_graph(self, sink: list[RetrievedDocumentChunk], *, checkpointer: Any | None) -> Any:
        def retrieve(state: QAState) -> dict[str, str]:
            question = _last_question(state["messages"])
            hits = self.index.retrieve(question, k=self.k)
            sink.extend(hits)
            passages = "\n\n".join(
                f"[page {h.page if h.page is not None else '?'}] {h.text}" for h in hits
            ) or "(no passages retrieved from the document)"
            return {"context": passages}

        def generate(state: QAState) -> dict[str, list]:
            system = SystemMessage(
                content=self._system_prompt()
                + "\n\nRetrieved passages:\n" + state.get("context", ""))
            response = self.model.invoke([system, *state["messages"]])
            return {"messages": [response]}

        graph = StateGraph(QAState)
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile(checkpointer=checkpointer)

    def answer(self, question: str, *, thread_id: str | None = None) -> DocumentAnswer:
        """Answer a question. Pass a stable `thread_id` (with a checkpointer) for a
        continuing conversation; omit it for a one-shot answer."""
        started = time.perf_counter()
        sink: list[RetrievedDocumentChunk] = []
        use_memory = self.checkpointer is not None and thread_id is not None
        graph = self._build_graph(sink, checkpointer=self.checkpointer if use_memory else None)
        config = {"configurable": {"thread_id": thread_id}} if use_memory else None

        final = graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        answer_text = next(
            (m.content for m in reversed(final["messages"]) if isinstance(m, AIMessage)), "")
        confidence, label = _confidence([h.score for h in sink])
        return DocumentAnswer(
            answer=answer_text if isinstance(answer_text, str) else str(answer_text),
            sources=_dedupe_sources(sink),
            retrieved=len(sink),
            processing_time_s=round(time.perf_counter() - started, 3),
            confidence=confidence, confidence_label=label,
        )


_MULTI_SYSTEM_TEMPLATE = """You are a multi-document intelligence assistant. The user has \
{n} uploaded document(s):
{listing}

Answer ONLY from the retrieved passages below — each is tagged with its SOURCE document and
page. When comparing documents, finding inconsistencies, or spotting duplicates, attribute
every fact to its source document by name. Cite document name + page. If the answer is not
present in the passages, say so plainly."""


class MultiDocumentQAAgent:
    """Conversational retrieve-then-read Q&A ACROSS several ingested documents.

    Retrieves a balanced set of passages from each selected document (so comparisons see
    both sides), then answers with per-document citations. Shares the QAState/memory shape
    with the single-document agent; only retrieval + citation attribution differ.
    """

    def __init__(self, model: Any, corpus: Any, documents: list[IngestedDocument],
                 *, per_doc_k: int = 4, checkpointer: Any | None = None) -> None:
        self.model = model
        self.corpus = corpus
        self.documents = documents
        self.per_doc_k = per_doc_k
        self.checkpointer = checkpointer

    def _system_prompt(self) -> str:
        listing = "\n".join(f"{i}. {d.filename} ({d.file_type})"
                            for i, d in enumerate(self.documents, start=1))
        return _MULTI_SYSTEM_TEMPLATE.format(n=len(self.documents), listing=listing)

    def _build_graph(self, sink: list, *, checkpointer: Any | None) -> Any:
        def retrieve(state: QAState) -> dict[str, str]:
            question = _last_question(state["messages"])
            # Embed the query ONCE and reuse it across every per-document retrieval.
            query_vec = self.corpus.embed_query(question)
            blocks: list[str] = []
            for doc in self.documents:
                for hit in self.corpus.retrieve(question, k=self.per_doc_k,
                                                doc_ids=[doc.doc_id], query_embedding=query_vec):
                    sink.append((doc, hit))
                    page = hit.page if hit.page is not None else "?"
                    blocks.append(f"[{doc.filename} · page {page}] {hit.text}")
            return {"context": "\n\n".join(blocks) or "(no passages retrieved)"}

        def generate(state: QAState) -> dict[str, list]:
            system = SystemMessage(
                content=self._system_prompt()
                + "\n\nRetrieved passages:\n" + state.get("context", ""))
            return {"messages": [self.model.invoke([system, *state["messages"]])]}

        graph = StateGraph(QAState)
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile(checkpointer=checkpointer)

    def answer(self, question: str, *, thread_id: str | None = None) -> DocumentAnswer:
        started = time.perf_counter()
        sink: list = []
        use_memory = self.checkpointer is not None and thread_id is not None
        graph = self._build_graph(sink, checkpointer=self.checkpointer if use_memory else None)
        config = {"configurable": {"thread_id": thread_id}} if use_memory else None

        final = graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        answer_text = next(
            (m.content for m in reversed(final["messages"]) if isinstance(m, AIMessage)), "")
        confidence, label = _confidence([hit.score for _, hit in sink])
        return DocumentAnswer(
            answer=answer_text if isinstance(answer_text, str) else str(answer_text),
            sources=_dedupe_multi_sources(sink),
            retrieved=len(sink),
            processing_time_s=round(time.perf_counter() - started, 3),
            confidence=confidence, confidence_label=label,
        )


def _last_question(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _dedupe_multi_sources(pairs: list) -> list[SourceCitation]:
    """`pairs` is a list of (IngestedDocument, RetrievedDocumentChunk)."""
    seen: set[str] = set()
    sources: list[SourceCitation] = []
    for doc, hit in sorted(pairs, key=lambda p: p[1].score, reverse=True):
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        snippet = hit.text[:200] + ("…" if len(hit.text) > 200 else "")
        sources.append(SourceCitation(
            page=hit.page, snippet=snippet, score=round(hit.score, 3), document=doc.filename))
    return sources[:_MAX_SOURCES]


def _dedupe_sources(hits: list[RetrievedDocumentChunk]) -> list[SourceCitation]:
    seen: set[str] = set()
    sources: list[SourceCitation] = []
    for h in sorted(hits, key=lambda x: x.score, reverse=True):
        if h.chunk_id in seen:
            continue
        seen.add(h.chunk_id)
        snippet = h.text[:200] + ("…" if len(h.text) > 200 else "")
        sources.append(SourceCitation(page=h.page, snippet=snippet, score=round(h.score, 3)))
    return sources[:_MAX_SOURCES]
