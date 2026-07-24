"""
Purpose:        In-memory session store of ingested documents + the shared corpus index.
Responsibilities:
    - Keep uploaded documents available across requests for the server session.
    - Own the single shared CorpusIndex (built lazily on first ingest with the embedder),
      add each document's chunks to it, and expose per-document retrieval views.
    - Provide list / get / delete over stored documents (backs the document library).
Dependencies:   ingestion.document (IngestedDocument, DocumentChunk), rag.corpus_index.
Future extensions: TTL/LRU eviction; persistent corpus surviving restarts; per-user scope.

Thread-safe: FastAPI runs sync endpoints in a threadpool, so state is guarded by a lock.
"""
from __future__ import annotations

import threading
from typing import Any

from rag_multi.ingestion.document import DocumentChunk, IngestedDocument, chunk_pages
from rag_multi.rag.corpus_index import CorpusIndex, DocumentView


class DocumentStore:
    """A process-lifetime registry of documents backed by one shared corpus index."""

    def __init__(self) -> None:
        self._docs: dict[str, IngestedDocument] = {}
        self._corpus: CorpusIndex | None = None
        self._lock = threading.Lock()

    def _ensure_corpus(self, embeddings: Any) -> CorpusIndex:
        if self._corpus is None:
            self._corpus = CorpusIndex.open(embeddings=embeddings)
        return self._corpus

    @property
    def corpus(self) -> CorpusIndex | None:
        return self._corpus

    def add(self, document: IngestedDocument, chunks: list[DocumentChunk],
            *, embeddings: Any) -> None:
        """Register a document and add its chunks to the shared corpus."""
        with self._lock:
            corpus = self._ensure_corpus(embeddings)
            corpus.add(chunks)
            self._docs[document.doc_id] = document

    def get(self, doc_id: str) -> IngestedDocument | None:
        with self._lock:
            return self._docs.get(doc_id)

    def view(self, doc_id: str) -> DocumentView | None:
        """A single-document retrieval view over the corpus, or None if unknown."""
        with self._lock:
            if doc_id not in self._docs or self._corpus is None:
                return None
            return self._corpus.view(doc_id)

    def list(self) -> list[IngestedDocument]:
        with self._lock:
            return list(self._docs.values())

    def reindex(self, doc_id: str, *, embeddings: Any) -> bool:
        """Rebuild a document's vectors from its preserved text (delete + re-add)."""
        with self._lock:
            document = self._docs.get(doc_id)
            if document is None:
                return False
            corpus = self._ensure_corpus(embeddings)
            corpus.delete_document(doc_id)
            chunks = chunk_pages(doc_id, document.pages)
            corpus.add(chunks)
            document.chunk_count = len(chunks)
            return True

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            document = self._docs.pop(doc_id, None)
            if document is None:
                return False
            if self._corpus is not None:
                self._corpus.delete_document(doc_id)
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)
