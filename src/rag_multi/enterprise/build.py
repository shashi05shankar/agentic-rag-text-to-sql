"""Assembly: wire passages, retriever, SQL backend and agents from settings/environment.

Environment (no secrets in code):
  RAG_MULTI_PG_DSN         read-only PostgreSQL DSN for the agent (preferred when set)
  RAG_MULTI_WAREHOUSE      DuckDB path fallback (default data/warehouse/rag_multi.duckdb)
  RAG_MULTI_RERANKER       "cross-encoder" (default) | "none"
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rag_multi.core.config import Settings, get_settings
from rag_multi.core.embeddings import build_embeddings
from rag_multi.core.llm import build_chat_model
from rag_multi.enterprise.agent import EnterpriseAgent
from rag_multi.enterprise.retrieval.hybrid import HybridRetriever
from rag_multi.enterprise.retrieval.reranker import CrossEncoderReranker
from rag_multi.enterprise.retrieval.types import Passage
from rag_multi.enterprise.sql.agent import TextToSQLAgent
from rag_multi.enterprise.sql.backend import DuckDBBackend, PostgresBackend, SqlBackend
from rag_multi.enterprise.sql.guard import SqlGuard
from rag_multi.enterprise.sql.schema import introspect
from rag_multi.rag.chunking import load_policy_chunks
from rag_multi.warehouse.store import default_warehouse_path

BUSINESS_TABLES = ["documents", "line_items"]


def policy_passages(policy_dir: Path | None = None) -> list[Passage]:
    return [Passage(passage_id=c.chunk_id, text=c.text, source=c.title, heading=c.heading,
                    meta={"kind": "policy", "file": c.source})
            for c in load_policy_chunks(policy_dir)]


def document_passages(documents: list[Any]) -> list[Passage]:
    """Chunks of ingested uploads (IngestedDocument objects from rag_multi.documents)."""
    from rag_multi.ingestion.document import chunk_pages

    out: list[Passage] = []
    for doc in documents:
        for c in chunk_pages(doc.doc_id, doc.pages):
            out.append(Passage(passage_id=c.chunk_id, text=c.text, source=doc.filename,
                               page=c.page, meta={"kind": "document", "doc_id": doc.doc_id}))
    return out


def open_sql_backend() -> SqlBackend:
    dsn = os.getenv("RAG_MULTI_PG_DSN")
    if dsn:
        return PostgresBackend(dsn)
    return DuckDBBackend(os.getenv("RAG_MULTI_WAREHOUSE") or default_warehouse_path())


def build_reranker() -> CrossEncoderReranker | None:
    return None if os.getenv("RAG_MULTI_RERANKER", "cross-encoder").lower() == "none" \
        else CrossEncoderReranker()


def build_sql_agent(model: Any, backend: SqlBackend) -> TextToSQLAgent:
    schema = introspect(backend, BUSINESS_TABLES)
    return TextToSQLAgent(model, backend, schema, SqlGuard(schema.table_names, dialect=backend.dialect))


def build_enterprise_agent(*, settings: Settings | None = None, model: Any | None = None,
                           passages: list[Passage] | None = None, backend: SqlBackend | None = None,
                           embeddings: Any | None = None, reranker: Any | None = None,
                           checkpointer: Any | None = None) -> EnterpriseAgent:
    settings = settings or get_settings()
    model = model or build_chat_model(settings=settings)
    backend = backend or open_sql_backend()
    retriever = HybridRetriever(
        passages if passages is not None else policy_passages(),
        embeddings or build_embeddings(settings=settings),
        reranker if reranker is not None else build_reranker())
    return EnterpriseAgent(model, retriever, build_sql_agent(model, backend), checkpointer=checkpointer)
