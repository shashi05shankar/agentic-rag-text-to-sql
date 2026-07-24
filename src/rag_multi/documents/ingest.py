"""
Purpose:        Orchestrate ingestion of one uploaded file into a preserved document
                representation plus a per-document vector index.
Responsibilities:
    - Extract full per-page text (never discarded).
    - Best-effort structured extraction (reuses the existing vision extractor) — preserved
      ALONGSIDE the full text, never instead of it.
    - Chunk + embed the full text into a DocumentIndex.
Dependencies:   ingestion.document, ingestion.extractor, rag.document_index; generation.render
    (PDF→PNG for the structured pass), Pillow (image→PNG).
Future extensions: table/object extraction; async ingestion jobs; dedup by content hash.
"""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.document import (
    IngestedDocument,
    chunk_pages,
    detect_file_type,
    extract_pages,
)
from rag_multi.ingestion.extractor import extract_from_image
from rag_multi.rag.document_index import DocumentIndex

_LOG = get_logger(__name__)


def _first_page_png(path: Path, file_type: str, dst: Path) -> Path:
    """Produce a PNG of the document (page 1 for PDF) for the structured extractor."""
    if file_type == "pdf":
        from rag_multi.generation.render import rasterize

        return rasterize(path, dst)
    from PIL import Image

    Image.open(path).convert("RGB").save(dst, "PNG")
    return dst


def _best_effort_structured(path: Path, file_type: str, extractor: Any | None) -> Any:
    """Run the existing vision extractor; never fail ingestion if it errors."""
    if extractor is None:
        return None
    try:
        with tempfile.TemporaryDirectory() as td:
            png = _first_page_png(path, file_type, Path(td) / "page1.png")
            return extract_from_image(png, extractor=extractor)
    except Exception as exc:  # noqa: BLE001 - structured extraction is optional
        _LOG.warning("structured extraction failed (%s); continuing with full text", exc)
        return None


def ingest_file(
    *,
    path: Path,
    filename: str,
    embeddings: Any,
    vision_model: Any | None = None,
    extractor: Any | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> tuple[IngestedDocument, DocumentIndex]:
    """Ingest a file into a preserved document + a populated vector index.

    `embeddings` (required) powers chunk embedding. `vision_model` transcribes images /
    scanned PDFs. `extractor` (structured-output vision model) provides the optional
    structured extraction. All are injectable for offline testing.
    """
    path = Path(path)
    file_type = detect_file_type(filename)
    doc_id = f"doc-{uuid.uuid4().hex[:12]}"

    pages = extract_pages(path, file_type, vision_model=vision_model)
    full_text = "\n\n".join(pages).strip()
    structured = _best_effort_structured(path, file_type, extractor)
    chunks = chunk_pages(doc_id, pages, size=chunk_size, overlap=chunk_overlap)

    document = IngestedDocument(
        doc_id=doc_id, filename=filename, file_type=file_type,
        page_count=len(pages), full_text=full_text, pages=pages,
        structured=structured, chunk_count=len(chunks),
        metadata={"bytes": path.stat().st_size},
    )

    index = DocumentIndex.open(collection_name=doc_id, embeddings=embeddings)
    index.add(chunks)
    _LOG.info("Ingested %s (%s): %d pages, %d chunks",
              filename, doc_id, document.page_count, document.chunk_count)
    return document, index
