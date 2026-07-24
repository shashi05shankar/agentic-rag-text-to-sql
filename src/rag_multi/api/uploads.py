"""
Purpose:        API routes for the document-RAG capability: ingest, ask, library.
Endpoints (mounted under /api/v1):
    POST   /uploads               upload+ingest a PDF/image -> UploadSummary
    GET    /uploads               list ingested documents (library)
    GET    /uploads/{doc_id}      one library entry
    DELETE /uploads/{doc_id}      remove a document + its index
    POST   /uploads/{doc_id}/ask  RAG question answering over the document
Dependencies:   fastapi; api.deps, api.schemas; documents.ingest, agents.document_qa.
Future extensions: re-index endpoint; multi-document ask (Phase 5).

Additive: does not modify the existing /documents, /extract, /explain* routes.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from rag_multi.agents.document_qa import (
    DocumentAnswer,
    DocumentQAAgent,
    MultiDocumentQAAgent,
)
from rag_multi.api.deps import (
    get_checkpointer,
    get_document_store,
    require_ingest_deps,
    require_qa_model,
)
from rag_multi.api.schemas import AskRequest, MultiAskRequest, UploadSummary
from rag_multi.documents.ingest import ingest_file
from rag_multi.ingestion.document import IngestedDocument
from rag_multi.ingestion.parsers import UnsupportedFileTypeError

router = APIRouter()


def _summary(doc: IngestedDocument) -> UploadSummary:
    return UploadSummary(
        doc_id=doc.doc_id, filename=doc.filename, file_type=doc.file_type,
        page_count=doc.page_count, chunk_count=doc.chunk_count,
        has_structured=doc.structured is not None, created_at=doc.created_at,
    )


@router.post("/uploads", response_model=UploadSummary)
async def upload(
    file: UploadFile = File(...),
    deps=Depends(require_ingest_deps),
    store=Depends(get_document_store),
) -> UploadSummary:
    """Ingest an uploaded PDF or image into a preserved, indexed document."""
    embeddings, vision_model, extractor = deps
    data = await file.read()
    suffix = Path(file.filename or "upload").suffix or ".bin"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"upload{suffix}"
        src.write_bytes(data)
        try:
            document, chunks = ingest_file(
                path=src, filename=file.filename or f"upload{suffix}",
                vision_model=vision_model, extractor=extractor,
            )
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
    store.add(document, chunks, embeddings=embeddings)
    return _summary(document)


@router.get("/uploads", response_model=list[UploadSummary])
def list_uploads(store=Depends(get_document_store)) -> list[UploadSummary]:
    return [_summary(d) for d in store.list()]


@router.post("/uploads/ask-multi", response_model=DocumentAnswer)
def ask_multi(
    req: MultiAskRequest,
    store=Depends(get_document_store),
    model=Depends(require_qa_model),
    checkpointer=Depends(get_checkpointer),
) -> DocumentAnswer:
    """Answer a question ACROSS documents (all, or the selected `doc_ids`).

    Enables compare / find-inconsistencies / summarize-all with per-document citations.
    """
    corpus = store.corpus
    if corpus is None or len(store) == 0:
        raise HTTPException(status_code=404, detail="No documents have been ingested yet.")
    if req.doc_ids:
        documents = [d for d in (store.get(i) for i in req.doc_ids) if d is not None]
    else:
        documents = store.list()
    if not documents:
        raise HTTPException(status_code=404, detail="None of the requested documents were found.")
    agent = MultiDocumentQAAgent(model, corpus, documents, checkpointer=checkpointer)
    thread_id = f"{req.session_id}:multi" if req.session_id else None
    return agent.answer(req.question, thread_id=thread_id)


@router.get("/uploads/{doc_id}", response_model=UploadSummary)
def get_upload(doc_id: str, store=Depends(get_document_store)) -> UploadSummary:
    document = store.get(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Unknown document: {doc_id!r}")
    return _summary(document)


@router.delete("/uploads/{doc_id}")
def delete_upload(doc_id: str, store=Depends(get_document_store)) -> dict[str, bool]:
    return {"deleted": store.delete(doc_id)}


@router.post("/uploads/{doc_id}/reindex", response_model=UploadSummary)
def reindex_upload(
    doc_id: str,
    deps=Depends(require_ingest_deps),
    store=Depends(get_document_store),
) -> UploadSummary:
    """Rebuild a document's vectors from its preserved text."""
    embeddings, _, _ = deps
    if not store.reindex(doc_id, embeddings=embeddings):
        raise HTTPException(status_code=404, detail=f"Unknown document: {doc_id!r}")
    return _summary(store.get(doc_id))


@router.post("/uploads/{doc_id}/ask", response_model=DocumentAnswer)
def ask_document(
    doc_id: str,
    req: AskRequest,
    store=Depends(get_document_store),
    model=Depends(require_qa_model),
    checkpointer=Depends(get_checkpointer),
) -> DocumentAnswer:
    """Answer a question about an ingested document using structured + retrieved chunks.

    With a `session_id`, the conversation is remembered (per session+document), so
    follow-up questions resolve against earlier turns.
    """
    document = store.get(doc_id)
    view = store.view(doc_id)
    if document is None or view is None:
        raise HTTPException(status_code=404, detail=f"Unknown document: {doc_id!r}")
    agent = DocumentQAAgent(model, view, document, checkpointer=checkpointer)
    thread_id = f"{req.session_id}:{doc_id}" if req.session_id else None
    return agent.answer(req.question, thread_id=thread_id)
