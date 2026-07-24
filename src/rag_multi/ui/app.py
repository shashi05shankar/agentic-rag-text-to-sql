"""
Purpose:        Streamlit UI for the financial-charge explainer (thin client).
Run:            streamlit run src/rag_multi/ui/app.py
Dependencies:   streamlit; ui.client (httpx). No business logic here.

Set the API base URL via the sidebar (defaults to http://localhost:8000). The API must
be running: uvicorn rag_multi.api.app:app
"""
from __future__ import annotations

import os
from uuid import uuid4

import streamlit as st

from rag_multi.ui.client import ApiClient, ApiError

_DEFAULT_API = os.getenv("RAG_MULTI_API_URL", "http://localhost:8000")


def _client(base_url: str) -> ApiClient:
    return ApiClient(base_url=base_url)


def main() -> None:
    st.set_page_config(page_title="Charge Explainer", page_icon="💳", layout="wide")
    st.title("Multimodal Document Intelligence Platform")
    st.caption("Chat with PDFs, Images, Excel, CSV, Word, and PowerPoint using Vision AI, RAG, and Conversational Memory.")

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

    doc_tab, explain_tab = tab_doc, tab_charge = st.tabs([
    "📄 Document Intelligence",
    "💳 Financial Charge Demo"
])

    with doc_tab:
        _document_qa_view(client)
    with explain_tab:
        _explain_view(client)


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


def _document_qa_view(client: ApiClient) -> None:
    st.session_state.setdefault("session_id", uuid4().hex)
    st.write(
        "Upload a **PDF or image**. The whole document is preserved, indexed, and made "
        "searchable — then ask anything that appears in it (invoice number, GST number, "
        "billing address, totals, line items, summaries…)."
    )

    upload = st.file_uploader(
        "Upload document", key="doc_upload",
        type=["pdf", "png", "jpg", "jpeg", "webp", "csv", "xlsx", "docx", "pptx"])
    if upload is not None and st.button("Ingest", type="primary"):
        try:
            with st.spinner("Ingesting & indexing the full document…"):
                summary = client.upload_document(
                    upload.name, upload.getvalue(), upload.type or "application/octet-stream")
            st.session_state["active_doc"] = summary["doc_id"]
            st.success(
                f"Ingested **{summary['filename']}** — {summary['page_count']} page(s), "
                f"{summary['chunk_count']} chunks indexed"
            )
        except ApiError as exc:
            st.error(exc.detail)

    # Document library (server-side; survives reruns for the session).
    try:
        library = client.list_uploads()
    except ApiError as exc:
        st.error(exc.detail)
        return
    if not library:
        st.info("No documents ingested yet — upload one above.")
        return

    st.markdown("#### Document library")
    labels = {f"{d['filename']} · {d['file_type']} · {d['page_count']}p · {d['chunk_count']} chunks":
              d["doc_id"] for d in library}
    choice = st.selectbox("Select a document", list(labels))
    doc_id = labels[choice]
    if st.button("🗑 Delete", key="doc_delete"):
        client.delete_document(doc_id)
        st.rerun()

    # --- conversation (ChatGPT-style; persists in session_state, per document) ---
    st.markdown("#### Chat")
    chats: dict = st.session_state.setdefault("chats", {})
    history: list = chats.setdefault(doc_id, [])

    for msg in history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            _render_meta(msg)

    question = st.chat_input("Ask about this document (follow-up questions are remembered)…")
    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the document…"):
                    result = client.ask_document(
                        doc_id, question, session_id=st.session_state["session_id"])
            except ApiError as exc:
                st.error(exc.detail)
                return
            st.write(result["answer"])
            entry = {
                "role": "assistant", "content": result["answer"],
                "retrieved": result.get("retrieved", 0),
                "processing_time_s": result.get("processing_time_s", 0),
                "sources": result.get("sources", []),
            }
            _render_meta(entry)
        history.append(entry)


def _render_meta(msg: dict) -> None:
    if msg["role"] != "assistant":
        return
    st.caption(f"retrieved {msg.get('retrieved', 0)} passages · "
               f"{msg.get('processing_time_s', 0)}s")
    if msg.get("sources"):
        with st.expander("Sources"):
            for s in msg["sources"]:
                page = f"p.{s['page']}" if s.get("page") else "p.?"
                st.markdown(f"- `{page}` · score {s['score']} — {s['snippet']}")


if __name__ == "__main__":
    main()
