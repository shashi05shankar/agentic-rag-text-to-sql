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
from rag_multi.rag.document_index import DocumentIndex, RetrievedDocumentChunk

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


class DocumentAnswer(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieved: int = 0
    processing_time_s: float = 0.0


class DocumentQAAgent:
    """Conversational retrieve-then-read Q&A for a single ingested document."""

    def __init__(self, model: Any, index: DocumentIndex, document: IngestedDocument,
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
        return DocumentAnswer(
            answer=answer_text if isinstance(answer_text, str) else str(answer_text),
            sources=_dedupe_sources(sink),
            retrieved=len(sink),
            processing_time_s=round(time.perf_counter() - started, 3),
        )


def _last_question(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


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
