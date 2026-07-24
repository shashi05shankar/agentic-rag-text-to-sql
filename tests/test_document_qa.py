"""Document QA agent: retrieve-then-read grounds answers on retrieved chunks (offline)."""
from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_multi.agents.document_qa import DocumentQAAgent
from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.ingestion.document import DocumentChunk, IngestedDocument
from rag_multi.rag.corpus_index import CorpusIndex
from tests.support import ScriptedModel


def _document_and_index():
    corpus = CorpusIndex.open(
        embeddings=DeterministicFakeEmbeddings(), collection_name=f"qa_{uuid4().hex}")
    corpus.add([
        DocumentChunk(chunk_id="d::0", doc_id="d", text="Invoice Number: INV-42", page=1, index=0),
        DocumentChunk(chunk_id="d::1", doc_id="d", text="GST Number: 22AAAAA0000A1Z5", page=2, index=1),
    ])
    doc = IngestedDocument(
        doc_id="d", filename="invoice.pdf", file_type="pdf", page_count=2,
        full_text="Invoice Number: INV-42\nGST Number: 22AAAAA0000A1Z5", pages=["...", "..."],
        structured=None, chunk_count=2,
    )
    return doc, corpus.view("d")


def test_retrieves_and_feeds_context_to_model() -> None:
    doc, index = _document_and_index()
    # The model is fed the retrieved passages; assert the pipeline injected them.
    model = ScriptedModel([AIMessage(content="The invoice number is INV-42 (page 1).")])
    agent = DocumentQAAgent(model, index, doc)

    result = agent.answer("What is the invoice number?")

    assert "INV-42" in result.answer
    assert result.retrieved > 0
    assert result.sources, "expected source citations from the retrieved chunks"
    assert result.processing_time_s >= 0.0

    # The generate step received a system message containing the retrieved passages.
    seen = model.calls[0]
    assert any(isinstance(m, SystemMessage) and "Retrieved passages" in m.content for m in seen)
    assert any(isinstance(m, HumanMessage) for m in seen)


def test_reports_empty_sources_when_index_empty() -> None:
    empty_view = CorpusIndex.open(
        embeddings=DeterministicFakeEmbeddings(),
        collection_name=f"empty_{uuid4().hex}").view("d")
    doc = IngestedDocument(doc_id="d", filename="x.pdf", file_type="pdf", page_count=1,
                           full_text="", pages=[""], structured=None, chunk_count=0)
    model = ScriptedModel([AIMessage(content="I could not find that in the document.")])
    result = DocumentQAAgent(model, empty_view, doc).answer("anything?")
    assert result.retrieved == 0
    assert result.sources == []


def test_conversation_memory_threads_prior_turns() -> None:
    from langgraph.checkpoint.memory import MemorySaver

    doc, index = _document_and_index()
    model = ScriptedModel([
        AIMessage(content="The seller is FreshCart Market."),
        AIMessage(content="Their GST number is 22AAAAA0000A1Z5."),
    ])
    agent = DocumentQAAgent(model, index, doc, checkpointer=MemorySaver())

    r1 = agent.answer("Who is the seller?", thread_id="t1")
    r2 = agent.answer("What is their GST number?", thread_id="t1")

    assert "FreshCart" in r1.answer
    assert "22AAAAA" in r2.answer
    # The 2nd generation saw the 1st turn (human + AI) — proof of memory.
    joined = " ".join(str(getattr(m, "content", "")) for m in model.calls[1])
    assert "Who is the seller?" in joined
    assert "FreshCart Market" in joined


def test_multi_document_agent_cites_each_document() -> None:
    from rag_multi.agents.document_qa import MultiDocumentQAAgent

    corpus = CorpusIndex.open(
        embeddings=DeterministicFakeEmbeddings(), collection_name=f"multi_{uuid4().hex}")
    corpus.add([DocumentChunk(chunk_id="a::0", doc_id="a", text="Vendor: NimbusCloud", page=1, index=0)])
    corpus.add([DocumentChunk(chunk_id="b::0", doc_id="b", text="Vendor: FreshCart", page=1, index=0)])
    docs = [
        IngestedDocument(doc_id="a", filename="invoice.pdf", file_type="pdf", page_count=1,
                         full_text="Vendor: NimbusCloud", pages=["Vendor: NimbusCloud"],
                         structured=None, chunk_count=1),
        IngestedDocument(doc_id="b", filename="receipt.pdf", file_type="pdf", page_count=1,
                         full_text="Vendor: FreshCart", pages=["Vendor: FreshCart"],
                         structured=None, chunk_count=1),
    ]
    model = ScriptedModel([
        AIMessage(content="invoice.pdf is NimbusCloud; receipt.pdf is FreshCart.")])
    result = MultiDocumentQAAgent(model, corpus, docs).answer("Compare the vendors.")

    # Sources attribute each fact to its source document by filename.
    assert {s.document for s in result.sources} == {"invoice.pdf", "receipt.pdf"}
    # The prompt listed both documents and both docs' passages were retrieved.
    system = next(m for m in model.calls[0] if isinstance(m, SystemMessage))
    assert "invoice.pdf" in system.content and "receipt.pdf" in system.content


def test_confidence_labels() -> None:
    from rag_multi.agents.document_qa import _confidence

    assert _confidence([]) == (0.0, "none")
    assert _confidence([0.82, 0.3])[1] == "high"
    assert _confidence([0.61])[1] == "medium"
    assert _confidence([0.2])[1] == "low"


def test_answer_reports_retrieval_confidence() -> None:
    doc, view = _document_and_index()
    model = ScriptedModel([AIMessage(content="INV-42.")])
    # Querying a chunk's exact text reproduces its vector -> top similarity ~1.0 -> high.
    result = DocumentQAAgent(model, view, doc).answer("Invoice Number: INV-42")
    assert result.confidence >= 0.9
    assert result.confidence_label == "high"


def test_multidoc_embeds_query_once() -> None:
    from rag_multi.agents.document_qa import MultiDocumentQAAgent

    class _CountingEmbeddings(DeterministicFakeEmbeddings):
        def __init__(self) -> None:
            super().__init__()
            self.query_calls = 0

        def embed_query(self, text: str) -> list[float]:
            self.query_calls += 1
            return super().embed_query(text)

    emb = _CountingEmbeddings()
    corpus = CorpusIndex.open(embeddings=emb, collection_name=f"perf_{uuid4().hex}")
    docs = []
    for name in ("a", "b", "c"):
        corpus.add([DocumentChunk(chunk_id=f"{name}::0", doc_id=name, text=name, page=1, index=0)])
        docs.append(IngestedDocument(doc_id=name, filename=f"{name}.pdf", file_type="pdf",
                                     page_count=1, full_text="", pages=[""], structured=None,
                                     chunk_count=1))
    MultiDocumentQAAgent(ScriptedModel([AIMessage(content="ok")]), corpus, docs).answer("q")
    # One embed for three documents (not three) — the perf optimization.
    assert emb.query_calls == 1


def test_without_thread_id_no_memory() -> None:
    from langgraph.checkpoint.memory import MemorySaver

    doc, index = _document_and_index()
    model = ScriptedModel([AIMessage(content="A."), AIMessage(content="B.")])
    agent = DocumentQAAgent(model, index, doc, checkpointer=MemorySaver())

    agent.answer("First question")   # no thread_id -> one-shot
    agent.answer("Second question")  # no thread_id -> no carried memory
    joined = " ".join(str(getattr(m, "content", "")) for m in model.calls[1])
    assert "First question" not in joined
