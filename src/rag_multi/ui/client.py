"""
Purpose:        Thin HTTP client for the RAG_MULTI API (used by the Streamlit UI).
Responsibilities: Wrap the `/api/v1` endpoints; no business logic.
Dependencies:   httpx. The underlying client is injectable for in-process testing
    (e.g. httpx ASGITransport against the FastAPI app).
"""
from __future__ import annotations

from typing import Any

import httpx


class ApiError(RuntimeError):
    """Raised for non-2xx API responses, carrying the server's detail message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class ApiClient:
    """Minimal typed wrapper over the RAG_MULTI HTTP API."""

    def __init__(self, base_url: str = "http://localhost:8000",
                 client: httpx.Client | None = None, timeout: float = 120.0) -> None:
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def _unwrap(self, resp: httpx.Response) -> Any:
        if resp.is_success:
            return resp.json()
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001 - non-JSON error body
            detail = resp.text
        raise ApiError(resp.status_code, detail)

    def health(self) -> dict[str, Any]:
        return self._unwrap(self._client.get("/health"))

    def list_documents(self) -> list[dict[str, Any]]:
        return self._unwrap(self._client.get("/api/v1/documents"))

    def get_document(self, doc_id: str) -> dict[str, Any]:
        return self._unwrap(self._client.get(f"/api/v1/documents/{doc_id}"))

    def explain(self, doc_id: str, question: str) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            "/api/v1/explain", json={"doc_id": doc_id, "question": question}))

    def extract(self, filename: str, data: bytes, content_type: str) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            "/api/v1/extract", files={"file": (filename, data, content_type)}))

    def explain_uploaded(self, document: dict[str, Any], question: str) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            "/api/v1/explain-uploaded", json={"document": document, "question": question}))

    # -- document RAG (Phase 1) ------------------------------------------- #
    def upload_document(self, filename: str, data: bytes, content_type: str) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            "/api/v1/uploads", files={"file": (filename, data, content_type)}))

    def list_uploads(self) -> list[dict[str, Any]]:
        return self._unwrap(self._client.get("/api/v1/uploads"))

    def ask_document(self, doc_id: str, question: str,
                     session_id: str | None = None) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            f"/api/v1/uploads/{doc_id}/ask",
            json={"question": question, "session_id": session_id}))

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        return self._unwrap(self._client.delete(f"/api/v1/uploads/{doc_id}"))

    def reindex_document(self, doc_id: str) -> dict[str, Any]:
        return self._unwrap(self._client.post(f"/api/v1/uploads/{doc_id}/reindex"))

    def ask_across(self, question: str, doc_ids: list[str] | None = None,
                   session_id: str | None = None) -> dict[str, Any]:
        return self._unwrap(self._client.post(
            "/api/v1/uploads/ask-multi",
            json={"question": question, "doc_ids": doc_ids, "session_id": session_id}))
