"""
Purpose:        Single shared vector collection over ALL uploaded documents.
Responsibilities:
    - Store every document's chunks in one Chroma collection tagged with `doc_id`
      (+ page) metadata.
    - Retrieve with an optional `doc_ids` filter: one document (single-doc QA), a subset
      (cross-document comparison), or all (search everything).
    - Delete a document's vectors by metadata.
Dependencies:   chromadb; core.embeddings; ingestion.document (DocumentChunk).
Future extensions: Qdrant backend (same interface); MMR; per-doc-type filters.

Replaces the earlier per-document collections: cross-document queries are a single
metadata-filtered query instead of an N-way fan-out (see the deferred Phase-5 decision).
A `DocumentView` adapts the shared index to the single-document `.retrieve()` interface
the QA agent already expects, so downstream code is unchanged.
"""
from __future__ import annotations

from typing import Any, Iterable

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel

from rag_multi.core.embeddings import build_embeddings
from rag_multi.ingestion.document import DocumentChunk

_COLLECTION = "documents"
_CHROMA_SETTINGS = ChromaSettings(anonymized_telemetry=False, allow_reset=True)


class RetrievedDocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    page: int | None
    score: float     # cosine similarity in [-1, 1]; higher is closer


class DocumentView:
    """A single-document facade over the shared corpus (matches the QA agent's interface)."""

    def __init__(self, corpus: "CorpusIndex", doc_id: str) -> None:
        self._corpus = corpus
        self._doc_id = doc_id

    def retrieve(self, query: str, k: int = 6) -> list[RetrievedDocumentChunk]:
        return self._corpus.retrieve(query, k=k, doc_ids=[self._doc_id])

    def count(self) -> int:
        return self._corpus.count(self._doc_id)


class CorpusIndex:
    """One Chroma collection holding every document's chunks, keyed by doc_id metadata."""

    def __init__(self, client: Any, collection: Any, embeddings: Any) -> None:
        self._client = client
        self._collection = collection
        self._embeddings = embeddings

    @classmethod
    def open(cls, *, embeddings: Any | None = None, settings: Any | None = None,
             collection_name: str = _COLLECTION) -> "CorpusIndex":
        client = chromadb.EphemeralClient(settings=_CHROMA_SETTINGS)
        embeddings = embeddings or build_embeddings(settings=settings)
        collection = client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"})
        return cls(client, collection, embeddings)

    def add(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=self._embeddings.embed_documents([c.text for c in chunks]),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "page": c.page if c.page is not None else -1,
                        "index": c.index} for c in chunks],
        )
        return len(chunks)

    def embed_query(self, query: str) -> list[float]:
        """Embed a query once so callers can reuse it across multiple filtered retrievals."""
        return self._embeddings.embed_query(query)

    def retrieve(self, query: str, k: int = 6, *,
                 doc_ids: Iterable[str] | None = None,
                 query_embedding: list[float] | None = None) -> list[RetrievedDocumentChunk]:
        """Retrieve top-k chunks, optionally restricted to `doc_ids` (one, some, or all).

        Pass a precomputed `query_embedding` (from `embed_query`) to avoid re-embedding the
        same query across per-document retrievals (the multi-document path does this).
        """
        total = self.count()
        if total == 0:
            return []
        where = None
        if doc_ids is not None:
            ids = list(doc_ids)
            where = {"doc_id": ids[0]} if len(ids) == 1 else {"doc_id": {"$in": ids}}
        vector = query_embedding if query_embedding is not None else self._embeddings.embed_query(query)
        result = self._collection.query(
            query_embeddings=[vector], n_results=min(k, total), where=where,
        )
        out: list[RetrievedDocumentChunk] = []
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            page = meta.get("page")
            out.append(RetrievedDocumentChunk(
                chunk_id=cid, doc_id=str(meta.get("doc_id", "")), text=doc,
                page=None if page in (None, -1) else int(page),
                score=1.0 - float(dist),
            ))
        return out

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self, doc_id: str | None = None) -> int:
        if doc_id is None:
            return self._collection.count()
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    def view(self, doc_id: str) -> DocumentView:
        return DocumentView(self, doc_id)
