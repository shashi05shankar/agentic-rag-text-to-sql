"""
Purpose:        Document question-answering over one ingested document (retrieve-then-read).
Responsibilities:
    - Deterministically retrieve the most relevant full-text chunks for the question.
    - Answer grounded in BOTH the structured summary (system prompt) AND those chunks —
      never JSON-only.
    - Return the answer with source citations (page, snippet, score) + processing time.
Dependencies:   langgraph, langchain-core; rag.document_index; ingestion.document.
    The chat model is INJECTABLE, so the pipeline runs offline against a scripted model.

Design note: this uses a LangGraph `retrieve -> generate` PIPELINE, not agentic
tool-calling. Groq's Llama tool-calling is unreliable (it intermittently emits a non-JSON
tool-call format that Groq rejects with `tool_use_failed`), and for single-document field
QA the retrieve-then-read pattern is both more robust and standard. The graph shape also
lets Phase 2 attach a checkpointer + thread_id for conversation memory with no rework.
Agentic multi-tool reasoning is reserved for cross-document work (Phase 5).
"""
from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from rag_multi.agents.state import AgentState
from rag_multi.ingestion.document import IngestedDocument
from rag_multi.rag.document_index import DocumentIndex, RetrievedDocumentChunk

_SYSTEM_TEMPLATE = """You are a document intelligence assistant answering questions about \
an uploaded {file_type} document named "{filename}" ({page_count} page(s)).

Answer ONLY from the information provided below (a structured summary plus retrieved
passages from the document's full text). Quote exact values when the user asks for a
specific field — invoice number, order id, GST/PAN, billing/shipping address, dates,
totals, names, line items, etc. Cite page numbers in parentheses when available. If the
answer is genuinely not present in the provided material, say so plainly.

Structured summary: {summary}"""

_MAX_SOURCES = 6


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
    """Answers questions about a single ingested document via retrieve-then-read."""

    def __init__(self, model: Any, index: DocumentIndex, document: IngestedDocument,
                 *, k: int = 6) -> None:
        self.model = model
        self.index = index
        self.document = document
        self.k = k

    def _system_prompt(self) -> str:
        d = self.document
        return _SYSTEM_TEMPLATE.format(
            file_type=d.file_type, filename=d.filename, page_count=d.page_count,
            summary=d.summary_text(),
        )

    def _build_graph(self, sink: list[RetrievedDocumentChunk]) -> Any:
        def retrieve(state: AgentState) -> dict[str, list]:
            question = _last_question(state["messages"])
            hits = self.index.retrieve(question, k=self.k)
            sink.extend(hits)
            passages = "\n\n".join(
                f"[page {h.page if h.page is not None else '?'}] {h.text}" for h in hits
            ) or "(no passages retrieved from the document)"
            return {"messages": [SystemMessage(content=f"Retrieved passages:\n{passages}")]}

        def generate(state: AgentState) -> dict[str, list]:
            return {"messages": [self.model.invoke(state["messages"])]}

        graph = StateGraph(AgentState)
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def answer(self, question: str, *, history: list | None = None) -> DocumentAnswer:
        started = time.perf_counter()
        sink: list[RetrievedDocumentChunk] = []
        graph = self._build_graph(sink)

        messages = [SystemMessage(content=self._system_prompt())]
        messages.extend(history or [])
        messages.append(HumanMessage(content=question))
        final = graph.invoke({"messages": messages})

        answer_text = next(
            (m.content for m in reversed(final["messages"])
             if isinstance(m, AIMessage)),
            "",
        )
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
