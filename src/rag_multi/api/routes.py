"""
Purpose:        API routes: list/get documents, extract (vision), explain (agent).
Dependencies:   fastapi; api.deps, api.schemas; ingestion, agents, generation.render.
Future extensions: async extraction jobs; upload -> session -> explain linkage.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from rag_multi.agents.agent import ChargeExplainer
from rag_multi.agents.state import AgentResult
from rag_multi.api.deps import get_catalog, require_explainer, require_extractor
from rag_multi.api.schemas import DocumentSummary, ExplainRequest, ExplainUploadedRequest
from rag_multi.generation.render import rasterize
from rag_multi.ingestion.schema import (
    CanonicalDocument,
    ExtractedDocument,
    extracted_to_canonical,
)

router = APIRouter()

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@router.get("/documents", response_model=list[DocumentSummary])
def list_documents(catalog=Depends(get_catalog)) -> list[DocumentSummary]:
    return [
        DocumentSummary(
            doc_id=d.doc_id, doc_type=d.doc_type, primary_entity=d.primary_entity,
            document_date=d.document_date, total=d.total, currency=d.currency,
            line_count=len(d.lines),
        )
        for d in catalog.all()
    ]


@router.get("/documents/{doc_id}", response_model=CanonicalDocument)
def get_document(doc_id: str, catalog=Depends(get_catalog)) -> CanonicalDocument:
    doc = catalog.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Unknown doc_id: {doc_id!r}")
    return doc


@router.post("/extract", response_model=ExtractedDocument)
async def extract(file: UploadFile = File(...), extractor=Depends(require_extractor)) -> ExtractedDocument:
    """Vision-extract structured fields from an uploaded PDF or image."""
    from PIL import Image

    data = await file.read()
    suffix = Path(file.filename or "upload").suffix.lower()
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"upload{suffix or '.bin'}"
        src.write_bytes(data)
        png = Path(td) / "upload.png"
        if suffix == ".pdf":
            rasterize(src, png)
        elif suffix in _IMAGE_SUFFIXES:
            Image.open(src).convert("RGB").save(png, "PNG")
        else:
            raise HTTPException(status_code=415, detail="Upload a PDF or image file.")
        from rag_multi.ingestion.extractor import extract_from_image
        return extract_from_image(png, extractor=extractor)


@router.post("/explain", response_model=AgentResult)
def explain(
    req: ExplainRequest,
    request: Request,
    explainer: ChargeExplainer = Depends(require_explainer),
) -> AgentResult:
    """Explain a charge on a known (catalog) document."""
    doc = request.app.state.catalog.get(req.doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Unknown doc_id: {req.doc_id!r}")
    return explainer.explain(req.question, document=doc)


@router.post("/explain-uploaded", response_model=AgentResult)
def explain_uploaded(
    req: ExplainUploadedRequest,
    explainer: ChargeExplainer = Depends(require_explainer),
) -> AgentResult:
    """Explain a charge on an ad-hoc, just-uploaded (extracted) document."""
    canonical = extracted_to_canonical(req.document)
    return explainer.explain(req.question, document=canonical)
