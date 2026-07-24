"""Shared corpus index: add/retrieve with doc_id filtering, cross-doc, views, delete."""
from __future__ import annotations

from uuid import uuid4

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.ingestion.document import DocumentChunk
from rag_multi.rag.corpus_index import CorpusIndex


def _corpus() -> CorpusIndex:
    return CorpusIndex.open(
        embeddings=DeterministicFakeEmbeddings(), collection_name=f"c_{uuid4().hex}")


def _chunks(doc_id: str, texts: list[str]) -> list[DocumentChunk]:
    return [DocumentChunk(chunk_id=f"{doc_id}::{i}", doc_id=doc_id, text=t, page=1, index=i)
            for i, t in enumerate(texts)]


def test_empty_returns_nothing() -> None:
    assert _corpus().retrieve("anything") == []


def test_filtered_and_cross_document_retrieval() -> None:
    corpus = _corpus()
    corpus.add(_chunks("docA", ["Invoice Number: INV-1", "GST: 22AAAAA0000A1Z5"]))
    corpus.add(_chunks("docB", ["Receipt total 99.00", "Store: FreshCart Market"]))
    assert corpus.count() == 4
    assert corpus.count("docA") == 2

    # Restricted to one document.
    hits = corpus.retrieve("Invoice Number: INV-1", k=5, doc_ids=["docA"])
    assert hits and all(h.doc_id == "docA" for h in hits)
    assert "INV-1" in hits[0].text

    # Cross-document (no filter) can surface either document.
    cross = corpus.retrieve("Store: FreshCart Market", k=5)
    assert any(h.doc_id == "docB" for h in cross)


def test_view_scopes_to_one_document() -> None:
    corpus = _corpus()
    corpus.add(_chunks("docA", ["alpha content"]))
    corpus.add(_chunks("docB", ["beta content"]))
    view = corpus.view("docA")
    assert view.count() == 1
    assert all(h.doc_id == "docA" for h in view.retrieve("alpha content", k=5))


def test_delete_document_removes_only_its_vectors() -> None:
    corpus = _corpus()
    corpus.add(_chunks("docA", ["alpha"]))
    corpus.add(_chunks("docB", ["beta"]))
    corpus.delete_document("docA")
    assert corpus.count("docA") == 0
    assert corpus.count() == 1
