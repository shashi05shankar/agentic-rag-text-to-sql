"""
Purpose:        Per-document Chroma vector index over uploaded-document chunks.
Responsibilities:
    - Embed a document's chunks (via the shared embedding seam) and add them to an
      isolated Chroma collection (one per document, named by doc_id).
    - Retrieve the top-k chunks for a query with page + score metadata.
Dependencies:   chromadb; core.embeddings; ingestion.document (DocumentChunk).
Future extensions: Qdrant backend for prod (same interface); persistent collections;
    metadata filters (page range, section).

Mirrors rag.vectorstore.PolicyIndex (policy corpus) but is document-scoped, so uploaded
documents never mix with the billing-policy corpus. Both share the embedding seam.
"""
from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel

from rag_multi.core.embeddings import build_embeddings
from rag_multi.ingestion.document import DocumentChunk

_CHROMA_SETTINGS = ChromaSettings(anonymized_telemetry=False, allow_reset=True)


class RetrievedDocumentChunk(BaseModel):
    chunk_id: str
    text: str
    page: int | None
    score: float     # cosine similarity in [-1, 1]; higher is closer


class DocumentIndex:
    """A Chroma-backed index of a single document's chunks."""

    def __init__(self, client: Any, collection: Any, embeddings: Any, name: str) -> None:
        self._client = client
        self._collection = collection
        self._embeddings = embeddings
        self._name = name

    @classmethod
    def open(cls, *, collection_name: str, embeddings: Any | None = None,
             settings: Any | None = None) -> "DocumentIndex":
        client = chromadb.EphemeralClient(settings=_CHROMA_SETTINGS)
        embeddings = embeddings or build_embeddings(settings=settings)
        collection = client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )
        return cls(client, collection, embeddings, collection_name)

    def add(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        vectors = self._embeddings.embed_documents([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"page": c.page if c.page is not None else -1, "index": c.index}
                       for c in chunks],
        )
        return len(chunks)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedDocumentChunk]:
        n = self.count()
        if n == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embeddings.embed_query(query)],
            n_results=min(k, n),
        )
        out: list[RetrievedDocumentChunk] = []
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        ):
            page = meta.get("page")
            out.append(RetrievedDocumentChunk(
                chunk_id=cid, text=doc,
                page=None if page in (None, -1) else int(page),
                score=1.0 - float(dist),
            ))
        return out

    def count(self) -> int:
        try:
            return self._collection.count()
        except chromadb.errors.NotFoundError:
            # The collection was dropped; a dead index reports empty rather than raising.
            return 0

    def drop(self) -> None:
        """Delete the underlying collection (used on document delete / re-index)."""
        try:
            self._client.delete_collection(self._name)
        except chromadb.errors.NotFoundError:  # already gone is fine
            pass
