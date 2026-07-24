"""Uploads API: ingest, library, RAG ask — with injected offline deps."""
from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from rag_multi.api import deps
from rag_multi.api.app import create_app
from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.generation.render import render_pdf
from tests.support import ScriptedModel


def _pdf_bytes(tmp_path) -> bytes:
    invoice = generate_records(load_persona(), seed=42, statements=0, invoices=1, receipts=0)[0]
    pdf = tmp_path / "invoice.pdf"
    render_pdf(invoice, pdf)
    return pdf.read_bytes()


def _client_with_overrides(app) -> TestClient:
    app.dependency_overrides[deps.require_ingest_deps] = lambda: (
        DeterministicFakeEmbeddings(), None, None)
    app.dependency_overrides[deps.require_qa_model] = lambda: ScriptedModel([
        AIMessage(content="The invoice number is on page 1."),
    ])
    return TestClient(app)


def test_upload_requires_key() -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.post("/api/v1/uploads", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
    assert resp.status_code == 503


def test_ingest_library_ask_and_delete(tmp_path) -> None:
    app = create_app()
    client = _client_with_overrides(app)
    try:
        # Upload + ingest.
        up = client.post("/api/v1/uploads",
                         files={"file": ("invoice.pdf", _pdf_bytes(tmp_path), "application/pdf")})
        assert up.status_code == 200, up.text
        doc_id = up.json()["doc_id"]
        assert up.json()["page_count"] >= 1
        assert up.json()["chunk_count"] > 0

        # Library listing.
        listing = client.get("/api/v1/uploads").json()
        assert any(d["doc_id"] == doc_id for d in listing)

        # RAG ask.
        ans = client.post(f"/api/v1/uploads/{doc_id}/ask", json={"question": "Invoice number?"})
        assert ans.status_code == 200, ans.text
        body = ans.json()
        assert "invoice number" in body["answer"].lower()
        assert body["retrieved"] > 0
        assert body["sources"]
        assert "processing_time_s" in body

        # Delete.
        assert client.delete(f"/api/v1/uploads/{doc_id}").json()["deleted"] is True
        assert client.get(f"/api/v1/uploads/{doc_id}").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_conversation_memory_across_requests(tmp_path) -> None:
    app = create_app()
    shared = ScriptedModel([
        AIMessage(content="The seller is FreshCart Market."),
        AIMessage(content="Their GST number is 22AAAAA0000A1Z5."),
    ])
    app.dependency_overrides[deps.require_ingest_deps] = lambda: (
        DeterministicFakeEmbeddings(), None, None)
    app.dependency_overrides[deps.require_qa_model] = lambda: shared
    client = TestClient(app)
    try:
        doc_id = client.post(
            "/api/v1/uploads",
            files={"file": ("invoice.pdf", _pdf_bytes(tmp_path), "application/pdf")}).json()["doc_id"]

        r1 = client.post(f"/api/v1/uploads/{doc_id}/ask",
                         json={"question": "Who is the seller?", "session_id": "s1"})
        r2 = client.post(f"/api/v1/uploads/{doc_id}/ask",
                         json={"question": "What is their GST number?", "session_id": "s1"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert "22AAAAA" in r2.json()["answer"]

        # Memory persisted across the two HTTP requests (same session_id).
        joined = " ".join(str(getattr(m, "content", "")) for m in shared.calls[1])
        assert "Who is the seller?" in joined
        assert "FreshCart Market" in joined
    finally:
        app.dependency_overrides.clear()


def test_ask_multi_across_documents(tmp_path) -> None:
    app = create_app()
    shared = ScriptedModel([AIMessage(content="Both documents were compared.")])
    app.dependency_overrides[deps.require_ingest_deps] = lambda: (
        DeterministicFakeEmbeddings(), None, None)
    app.dependency_overrides[deps.require_qa_model] = lambda: shared
    client = TestClient(app)
    try:
        client.post("/api/v1/uploads", files={"file": ("a.csv", b"Vendor\nNimbusCloud\n", "text/csv")})
        client.post("/api/v1/uploads", files={"file": ("b.csv", b"Vendor\nFreshCart\n", "text/csv")})

        resp = client.post("/api/v1/uploads/ask-multi",
                           json={"question": "compare the vendors", "session_id": "s1"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "compared" in body["answer"].lower()
        # Multi-doc citations carry the source filename, spanning both documents.
        cited = {s["document"] for s in body["sources"]}
        assert cited == {"a.csv", "b.csv"}
    finally:
        app.dependency_overrides.clear()


def test_reindex_endpoint(tmp_path) -> None:
    app = create_app()
    app.dependency_overrides[deps.require_ingest_deps] = lambda: (
        DeterministicFakeEmbeddings(), None, None)
    client = TestClient(app)
    try:
        doc_id = client.post(
            "/api/v1/uploads",
            files={"file": ("a.csv", b"Vendor\nNimbusCloud\n", "text/csv")}).json()["doc_id"]
        resp = client.post(f"/api/v1/uploads/{doc_id}/reindex")
        assert resp.status_code == 200
        assert resp.json()["chunk_count"] >= 1
    finally:
        app.dependency_overrides.clear()


def test_ask_unknown_document_404() -> None:
    app = create_app()
    client = _client_with_overrides(app)
    try:
        resp = client.post(f"/api/v1/uploads/nope-{uuid4().hex}/ask", json={"question": "hi"})
        assert resp.status_code == 404
    finally:
        app.dependency_overrides.clear()
