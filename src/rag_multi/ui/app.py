"""
Purpose:        Streamlit UI for the financial-charge explainer (thin client).
Run:            streamlit run src/rag_multi/ui/app.py
Dependencies:   streamlit; ui.client (httpx). No business logic here.

Set the API base URL via the sidebar (defaults to http://localhost:8000). The API must
be running: uvicorn rag_multi.api.app:app
"""
from __future__ import annotations

import os

import streamlit as st

from rag_multi.ui.client import ApiClient, ApiError

_DEFAULT_API = os.getenv("RAG_MULTI_API_URL", "http://localhost:8000")


def _client(base_url: str) -> ApiClient:
    return ApiClient(base_url=base_url)


def main() -> None:
    st.set_page_config(page_title="Charge Explainer", page_icon="💳", layout="wide")
    st.title("💳 Financial Charge Explainer")
    st.caption("Vision + RAG over synthetic statements, invoices, and receipts.")

    base_url = st.sidebar.text_input("API base URL", value=_DEFAULT_API)
    client = _client(base_url)

    try:
        health = client.health()
        st.sidebar.success(f"API OK · {health['documents']} documents")
        st.sidebar.write("Chat model:", "✅" if health["chat_model_available"] else "⚠️ no key")
        st.sidebar.write("Embeddings:", "✅" if health["embeddings_available"] else "⚠️ no key")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"API unreachable: {exc}")
        st.stop()

    explain_tab, extract_tab = st.tabs(["Explain a charge", "Extract a document"])

    with explain_tab:
        _explain_view(client)
    with extract_tab:
        _extract_view(client)


def _explain_view(client: ApiClient) -> None:
    docs = client.list_documents()
    if not docs:
        st.info("No documents in the catalog. Run scripts/generate_data.py first.")
        return
    labels = {f"{d['doc_id']} · {d['doc_type']} · {d['primary_entity']}": d["doc_id"] for d in docs}
    choice = st.selectbox("Document", list(labels))
    doc_id = labels[choice]

    doc = client.get_document(doc_id)
    with st.expander("Document lines", expanded=False):
        st.dataframe([
            {"date": l.get("line_date"), "description": l["description"],
             "vendor": l.get("vendor"), "amount": l["amount"]}
            for l in doc["lines"]
        ], use_container_width=True)

    question = st.text_input("Ask about a charge",
                             placeholder="Why was I charged a foreign transaction fee?")
    if st.button("Explain", type="primary") and question:
        try:
            with st.spinner("Reasoning over your charge..."):
                result = client.explain(doc_id, question)
        except ApiError as exc:
            st.error(f"{exc.detail}")
            return
        st.markdown("### Answer")
        st.write(result["answer"])
        if result.get("tools_used"):
            st.caption("Tools used: " + ", ".join(result["tools_used"]))
        if result.get("citations"):
            st.markdown("**Sources:** " + " · ".join(f"`{c}`" for c in result["citations"]))


def _extract_view(client: ApiClient) -> None:
    st.write("Upload a statement, invoice, or receipt (PDF or image) to extract its fields.")
    upload = st.file_uploader("Document", type=["pdf", "png", "jpg", "jpeg", "webp"])
    if upload is not None and st.button("Extract", type="primary"):
        try:
            with st.spinner("Reading the document..."):
                result = client.extract(upload.name, upload.getvalue(),
                                        upload.type or "application/octet-stream")
        except ApiError as exc:
            st.error(f"{exc.detail}")
            return
        st.json(result)


if __name__ == "__main__":
    main()
