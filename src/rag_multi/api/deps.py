"""
Purpose:        FastAPI dependencies: catalog access, lazy retriever, key-gated providers.
Responsibilities:
    - Provide the catalog and a per-request warehouse-backed explainer.
    - Return HTTP 503 when required keys (GROQ / GOOGLE) are not configured, so the
      service degrades cleanly instead of 500-ing.
    - Build the policy retriever once, lazily, behind a lock.
Dependencies:   fastapi; core.llm, core.embeddings; agents, ingestion, rag.
    All providers are overridable in tests via `app.dependency_overrides`.
"""
from __future__ import annotations

from typing import Any, Iterator

from fastapi import HTTPException, Request

from rag_multi.agents.agent import ChargeExplainer
from rag_multi.core.embeddings import EmbeddingsUnavailableError, build_embeddings, embeddings_available
from rag_multi.core.llm import build_chat_model, chat_model_available
from rag_multi.core.vision import build_vision_model, vision_available
from rag_multi.ingestion.extractor import build_extractor
from rag_multi.rag.retriever import PolicyRetriever


def get_catalog(request: Request) -> Any:
    return request.app.state.catalog


def get_document_store(request: Request) -> Any:
    """The process-lifetime store of ingested uploaded documents."""
    return request.app.state.document_store


def get_checkpointer(request: Request) -> Any:
    """The shared LangGraph checkpointer holding conversation memory (per thread_id)."""
    return request.app.state.checkpointer


def require_ingest_deps(request: Request) -> tuple[Any, Any, Any]:
    """Return (embeddings, vision_model, extractor) for ingestion, or 503.

    Ingestion needs Gemini embeddings (chunk vectors). The vision model + structured
    extractor (also Gemini) are needed for images / scanned PDFs and are built eagerly
    when available. Overridable in tests to inject fakes.
    """
    if not embeddings_available():
        raise HTTPException(status_code=503, detail="GOOGLE_API_KEY is not configured.")
    embeddings = build_embeddings()
    vision_model = build_vision_model() if vision_available() else None
    extractor = build_extractor() if vision_available() else None
    return embeddings, vision_model, extractor


def require_qa_model(request: Request) -> Any:
    """The chat model for document Q&A (Groq), or 503 if not configured."""
    if not chat_model_available():
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")
    return build_chat_model()


def _get_retriever(request: Request) -> PolicyRetriever:
    """Build the policy retriever once (lazy, locked). Raises if embeddings unavailable."""
    state = request.app.state
    if state.retriever is None:
        with state.retriever_lock:
            if state.retriever is None:
                state.retriever = PolicyRetriever.open(persist_dir=state.index_dir)
    return state.retriever


def require_extractor(request: Request) -> Any:
    """Vision extractor (Gemini), or 503 if GOOGLE is not configured."""
    if not vision_available():
        raise HTTPException(status_code=503, detail="GOOGLE_API_KEY is not configured.")
    return build_extractor()


def require_explainer(request: Request) -> Iterator[ChargeExplainer]:
    """Charge-explanation agent, or 503 if a required key is missing.

    Opens a fresh per-request in-memory warehouse and closes it on completion.
    """
    if not chat_model_available():
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")
    try:
        retriever = _get_retriever(request)
    except EmbeddingsUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    warehouse = request.app.state.catalog.warehouse()
    try:
        yield ChargeExplainer(build_chat_model(), warehouse, retriever)
    finally:
        warehouse.close()
