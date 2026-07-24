"""Per-document vector index: add / retrieve / drop (offline fake embeddings)."""
from __future__ import annotations

from uuid import uuid4

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.ingestion.document import DocumentChunk
from rag_multi.rag.document_index import DocumentIndex


def _index() -> DocumentIndex:
    return DocumentIndex.open(
        collection_name=f"doc_{uuid4().hex}", embeddings=DeterministicFakeEmbeddings())


def _chunks() -> list[DocumentChunk]:
    texts = ["Invoice Number: INV-1", "GST Number: 22AAAAA0000A1Z5", "Billing Address: Mumbai"]
    return [DocumentChunk(chunk_id=f"c{i}", doc_id="d", text=t, page=1, index=i)
            for i, t in enumerate(texts)]


def test_empty_index_returns_nothing() -> None:
    assert _index().retrieve("anything") == []


def test_add_and_retrieve_carries_page_and_score() -> None:
    index = _index()
    assert index.add(_chunks()) == 3
    # Deterministic embeddings: exact-text query reproduces the stored vector -> top hit.
    hits = index.retrieve("GST Number: 22AAAAA0000A1Z5", k=1)
    assert hits and "GST" in hits[0].text
    assert hits[0].page == 1
    assert hits[0].score > 0.99


def test_drop_clears_collection() -> None:
    index = _index()
    index.add(_chunks())
    index.drop()
    assert index.count() == 0
