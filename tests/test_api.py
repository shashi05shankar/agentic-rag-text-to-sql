"""API surface: health, document listing, and key-gated extract/explain (via overrides)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from rag_multi.agents.agent import ChargeExplainer
from rag_multi.api import deps
from rag_multi.api.app import create_app
from rag_multi.generation.pipeline import generate_dataset
from rag_multi.ingestion.schema import ExtractedDocument
from tests.support import ScriptedModel, fake_retriever, loaded_warehouse


class _StubExtractor:
    def invoke(self, messages):
        return ExtractedDocument(
            doc_type="receipt", primary_entity="FreshCart Market", total="42.00", lines=[]
        )


@pytest.fixture()
def app_and_data(tmp_path):
    generate_dataset(tmp_path, seed=42, statements=1, invoices=1, receipts=1, render=True, dpi=100)
    app = create_app(data_dir=tmp_path)
    return app, tmp_path


def test_health_reports_catalog_and_key_state(app_and_data) -> None:
    app, _ = app_and_data
    client = TestClient(app)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] == 3
    assert body["chat_model_available"] is False  # no keys in tests


def test_list_and_get_documents(app_and_data) -> None:
    app, _ = app_and_data
    client = TestClient(app)
    docs = client.get("/api/v1/documents").json()
    assert len(docs) == 3
    doc_id = docs[0]["doc_id"]

    detail = client.get(f"/api/v1/documents/{doc_id}")
    assert detail.status_code == 200
    assert detail.json()["doc_id"] == doc_id
    assert client.get("/api/v1/documents/nope").status_code == 404


def test_explain_requires_key_then_works_with_override(app_and_data) -> None:
    app, _ = app_and_data
    client = TestClient(app)
    doc_id = client.get("/api/v1/documents").json()[0]["doc_id"]

    # Without a key the dependency 503s.
    resp = client.post("/api/v1/explain", json={"doc_id": doc_id, "question": "why this charge?"})
    assert resp.status_code == 503

    # Override the agent with a scripted one (no network).
    def _fake_explainer():
        model = ScriptedModel([AIMessage(content="That is a foreign transaction fee.")])
        return ChargeExplainer(model, loaded_warehouse(), fake_retriever())

    app.dependency_overrides[deps.require_explainer] = _fake_explainer
    try:
        ok = client.post("/api/v1/explain", json={"doc_id": doc_id, "question": "why?"})
        assert ok.status_code == 200
        assert "foreign transaction fee" in ok.json()["answer"].lower()
    finally:
        app.dependency_overrides.clear()


def test_explain_uploaded_with_override(app_and_data) -> None:
    app, _ = app_and_data
    client = TestClient(app)
    payload = {
        "document": {
            "doc_type": "receipt", "primary_entity": "FreshCart Market",
            "total": "42.00", "currency": "USD",
            "lines": [{"description": "Bananas", "amount": "42.00"}],
        },
        "question": "Why was I charged $42?",
    }
    assert client.post("/api/v1/explain-uploaded", json=payload).status_code == 503

    def _fake_explainer():
        model = ScriptedModel([AIMessage(content="That is a groceries charge from FreshCart.")])
        return ChargeExplainer(model, loaded_warehouse(), fake_retriever())

    app.dependency_overrides[deps.require_explainer] = _fake_explainer
    try:
        ok = client.post("/api/v1/explain-uploaded", json=payload)
        assert ok.status_code == 200
        assert "groceries" in ok.json()["answer"].lower()
    finally:
        app.dependency_overrides.clear()


def test_extract_requires_key_then_works_with_override(app_and_data) -> None:
    app, data_dir = app_and_data
    client = TestClient(app)
    png = next((data_dir / "png").glob("*.png"))

    with png.open("rb") as fh:
        resp = client.post("/api/v1/extract", files={"file": ("d.png", fh, "image/png")})
    assert resp.status_code == 503

    app.dependency_overrides[deps.require_extractor] = lambda: _StubExtractor()
    try:
        with png.open("rb") as fh:
            ok = client.post("/api/v1/extract", files={"file": ("d.png", fh, "image/png")})
        assert ok.status_code == 200
        assert ok.json()["primary_entity"] == "FreshCart Market"
    finally:
        app.dependency_overrides.clear()
