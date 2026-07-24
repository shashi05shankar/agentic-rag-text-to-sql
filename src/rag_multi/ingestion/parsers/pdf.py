"""
Purpose:        PDF parser -> UnifiedDocument (per-page text + best-effort structured).
Responsibilities: Extract the embedded text layer per page (PyMuPDF); transcribe with the
    vision model when the PDF is scanned (empty text layer).
Dependencies:   pymupdf; parsers.{base, vision_ocr, structured}.
"""
from __future__ import annotations

import base64
from pathlib import Path

import fitz  # PyMuPDF

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.parsers.base import (
    DocumentSegment,
    ParseContext,
    UnifiedDocument,
)
from rag_multi.ingestion.parsers.structured import best_effort_structured
from rag_multi.ingestion.parsers.vision_ocr import transcribe_data_url

_LOG = get_logger(__name__)

_MIN_PDF_TEXT_CHARS = 24     # below this, treat as scanned and transcribe
_MAX_TRANSCRIBE_PAGES = 15   # bound quota on large scanned PDFs


def _extract_pdf_pages(path: Path, *, vision_model) -> list[str]:
    pages: list[str] = []
    with fitz.open(path) as pdf:
        for page in pdf:
            pages.append(page.get_text("text").strip())
        if sum(len(p) for p in pages) < _MIN_PDF_TEXT_CHARS and vision_model is not None:
            _LOG.info("PDF %s looks scanned — transcribing with vision", path.name)
            transcribed: list[str] = []
            for i, page in enumerate(pdf):
                if i >= _MAX_TRANSCRIBE_PAGES:
                    break
                data_url = "data:image/png;base64," + base64.b64encode(
                    page.get_pixmap(dpi=150).tobytes("png")).decode("ascii")
                transcribed.append(transcribe_data_url(data_url, vision_model=vision_model))
            if transcribed:
                pages = transcribed
    return pages


class PdfParser:
    name = "pdf"
    file_type = "pdf"
    extensions = (".pdf",)

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        pages = _extract_pdf_pages(path, vision_model=context.vision_model)
        segments = [DocumentSegment(ordinal=i, text=t, kind="page")
                    for i, t in enumerate(pages, start=1)]
        structured = best_effort_structured(path, "pdf", context.extractor)
        return UnifiedDocument(
            file_type=self.file_type, segments=segments, structured=structured,
            metadata={"pages": len(pages)},
        )
