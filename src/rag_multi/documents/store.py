"""
Purpose:        In-memory session store of ingested documents + their vector indexes.
Responsibilities:
    - Keep uploaded documents available across requests for the server session, so the
      user never re-uploads to ask another question.
    - Provide list / get / delete over stored documents (backs the document library).
Dependencies:   ingestion.document (IngestedDocument), rag.document_index (DocumentIndex).
Future extensions: TTL / LRU eviction; persistent store (disk/DB) surviving restarts;
    per-user namespacing.

Thread-safe: FastAPI runs sync endpoints in a threadpool, so the map is guarded by a lock.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from rag_multi.ingestion.document import IngestedDocument
from rag_multi.rag.document_index import DocumentIndex


@dataclass
class StoredDocument:
    document: IngestedDocument
    index: DocumentIndex


class DocumentStore:
    """A process-lifetime registry of ingested documents keyed by doc_id."""

    def __init__(self) -> None:
        self._docs: dict[str, StoredDocument] = {}
        self._lock = threading.Lock()

    def add(self, document: IngestedDocument, index: DocumentIndex) -> None:
        with self._lock:
            self._docs[document.doc_id] = StoredDocument(document=document, index=index)

    def get(self, doc_id: str) -> StoredDocument | None:
        with self._lock:
            return self._docs.get(doc_id)

    def list(self) -> list[IngestedDocument]:
        with self._lock:
            return [s.document for s in self._docs.values()]

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            stored = self._docs.pop(doc_id, None)
        if stored is None:
            return False
        stored.index.drop()
        return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)
