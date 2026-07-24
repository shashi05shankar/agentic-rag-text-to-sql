"""UI client talks to the real API in-process (TestClient is an httpx.Client)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_multi.api.app import create_app
from rag_multi.generation.pipeline import generate_dataset
from rag_multi.ui.client import ApiClient, ApiError


def _api(tmp_path, **counts) -> ApiClient:
    generate_dataset(tmp_path, render=False, **counts)
    app = create_app(data_dir=tmp_path)
    return ApiClient(client=TestClient(app))


def test_client_reads_health_and_documents(tmp_path) -> None:
    api = _api(tmp_path, seed=42, statements=1, invoices=1, receipts=1)
    assert api.health()["documents"] == 3
    docs = api.list_documents()
    assert len(docs) == 3
    assert api.get_document(docs[0]["doc_id"])["doc_id"] == docs[0]["doc_id"]


def test_client_raises_apierror_on_503(tmp_path) -> None:
    api = _api(tmp_path, seed=42, statements=1, invoices=0, receipts=0)
    doc_id = api.list_documents()[0]["doc_id"]
    with pytest.raises(ApiError) as excinfo:
        api.explain(doc_id, "why was I charged?")
    assert excinfo.value.status_code == 503
