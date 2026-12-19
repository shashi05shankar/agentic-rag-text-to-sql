"""
Purpose:        FastAPI application factory.
Responsibilities:
    - Load the document catalog and wire per-app state (retriever built lazily).
    - Mount /api/v1 routes and a /health endpoint.
Dependencies:   fastapi; api.catalog, api.routes, api.schemas; core seams.
Run:            uvicorn rag_multi.api.app:app --reload
"""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.memory import MemorySaver

from rag_multi import __version__
from rag_multi.api.catalog import Catalog
from rag_multi.api.enterprise import router as enterprise_router
from rag_multi.api.routes import router
from rag_multi.api.schemas import HealthResponse
from rag_multi.api.uploads import router as uploads_router
from rag_multi.core.embeddings import embeddings_available
from rag_multi.core.llm import chat_model_available
from rag_multi.documents.store import DocumentStore
from rag_multi.rag.retriever import DEFAULT_INDEX_DIR


def create_app(data_dir: Path | None = None, index_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Multimodal Document Intelligence", version=__version__)
    app.state.catalog = Catalog.load(data_dir)
    app.state.index_dir = index_dir or DEFAULT_INDEX_DIR
    app.state.retriever = None
    app.state.enterprise_agent = None
    app.state.retriever_lock = threading.Lock()
    app.state.document_store = DocumentStore()
    app.state.checkpointer = MemorySaver()   # conversation memory (per thread_id)

    app.include_router(router, prefix="/api/v1")
    app.include_router(uploads_router, prefix="/api/v1")
    app.include_router(enterprise_router, prefix="/api/v1")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            documents=len(app.state.catalog.ids()),
            chat_model_available=chat_model_available(),
            embeddings_available=embeddings_available(),
        )

    return app


app = create_app()
