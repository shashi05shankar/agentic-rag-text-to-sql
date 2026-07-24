"""RAG index/retriever plumbing with offline fake embeddings (ephemeral Chroma)."""
from __future__ import annotations

from uuid import uuid4

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.rag.chunking import load_policy_chunks
from rag_multi.rag.retriever import PolicyRetriever, format_context
from rag_multi.rag.vectorstore import PolicyIndex


def _fake_index() -> PolicyIndex:
    # Ephemeral (in-memory) Chroma + deterministic fake embeddings => hermetic.
    # A unique collection name isolates each index from chromadb's shared client cache.
    return PolicyIndex.open(
        persist_dir=None,
        embeddings=DeterministicFakeEmbeddings(),
        collection_name=f"test_{uuid4().hex}",
    )


def test_empty_index_returns_no_hits() -> None:
    index = _fake_index()
    assert index.count() == 0
    assert index.retrieve("anything", k=3) == []


def test_add_and_retrieve_exact_chunk_ranks_first() -> None:
    index = _fake_index()
    chunks = load_policy_chunks()
    assert index.add(chunks) == len(chunks)
    assert index.count() == len(chunks)

    target = chunks[5]
    # Deterministic embeddings: querying a chunk's exact text reproduces its vector,
    # so that chunk must be the top hit (validates the add/query plumbing offline).
    hits = index.retrieve(target.text, k=3)
    assert hits and hits[0].chunk_id == target.chunk_id
    assert hits[0].score > 0.99


def test_format_context_is_citation_tagged() -> None:
    index = _fake_index()
    chunks = load_policy_chunks()
    index.add(chunks)
    hits = index.retrieve(chunks[0].text, k=2)
    context = format_context(hits)
    assert "›" in context and "[1]" in context
    assert format_context([]) == "(no policy context found)"


def test_retriever_wrapper_size() -> None:
    retriever = PolicyRetriever(_fake_index())
    assert retriever.size == 0
    assert retriever.retrieve_policy("late fee", k=2) == []
