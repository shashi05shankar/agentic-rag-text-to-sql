"""
Purpose:        Full-document representation + text extraction for uploaded files.
Responsibilities:
    - Detect the file type (Phase 1: PDF + image; later phases add xlsx/csv/docx/pptx).
    - Preserve the COMPLETE document: per-page text (PDF via PyMuPDF text layer, or
      Gemini transcription for images / scanned PDFs) — never discarded.
    - Chunk the preserved text (page-aware) for embedding + retrieval.
Dependencies:   pymupdf (PDF), Pillow (image normalization), core.vision (lazy, for
    transcription); pydantic. No new dependencies vs. the existing project.
Future extensions: xlsx/csv (pandas), docx (python-docx), pptx (python-pptx), audio/video.

Design: this is the "Unified Document Representation" seam. Adding a new file type means
adding a branch in `extract_pages` + `detect_file_type`, not touching downstream code.
"""
from __future__ import annotations

import base64
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.schema import ExtractedDocument

_LOG = get_logger(__name__)

# Below this many characters of embedded text, a PDF is treated as scanned and
# transcribed with the vision model instead of trusting an empty text layer.
_MIN_PDF_TEXT_CHARS = 24
_MAX_TRANSCRIBE_PAGES = 15  # bound quota use on large scanned PDFs

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_PDF_EXTS = {".pdf"}

_TRANSCRIBE_SYSTEM = (
    "You are a precise document-transcription engine. Transcribe the document image to "
    "clean Markdown. Preserve ALL text verbatim: field labels and their values (e.g. "
    "Invoice Number, Order ID, GST Number, PAN, Billing Address, Shipping Address, dates, "
    "totals), every table (as a Markdown table), headings, and line items. Do not summarize "
    "or omit anything. Output only the transcription."
)


class UnsupportedFileTypeError(ValueError):
    """Raised for file types not yet supported by the ingestion pipeline."""


class DocumentChunk(BaseModel):
    """A retrievable slice of a document's preserved text."""

    chunk_id: str
    doc_id: str
    text: str
    page: int | None = None      # 1-based page number when known
    index: int                   # ordinal within the document


class IngestedDocument(BaseModel):
    """The complete preserved representation of one uploaded document."""

    doc_id: str
    filename: str
    file_type: str               # "pdf" | "image" (extensible)
    page_count: int
    full_text: str
    pages: list[str] = Field(default_factory=list)   # per-page text
    structured: ExtractedDocument | None = None       # best-effort structured extraction
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def summary_text(self) -> str:
        """Compact structured summary for the QA agent's system prompt."""
        s = self.structured
        if s is None:
            return "(no structured extraction available)"
        lines = "; ".join(f"{li.description}={li.amount}" for li in s.lines[:12])
        return (
            f"type={s.doc_type}; entity={s.primary_entity}; date={s.document_date}; "
            f"total={s.total} {s.currency}; lines=[{lines}]"
        )


# --------------------------------------------------------------------------- #
# File-type detection
# --------------------------------------------------------------------------- #
def detect_file_type(filename: str) -> str:
    """Return the pipeline file type, or raise for unsupported types."""
    ext = Path(filename).suffix.lower()
    if ext in _PDF_EXTS:
        return "pdf"
    if ext in _IMAGE_EXTS:
        return "image"
    if ext in {".xlsx", ".csv", ".docx", ".pptx"}:
        raise UnsupportedFileTypeError(
            f"'{ext}' is planned for a later phase; Phase 1 supports PDF and images."
        )
    raise UnsupportedFileTypeError(f"Unsupported file type: {ext!r}")


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def _png_data_url(path: Path) -> str:
    """Return a base64 PNG data URL, converting non-PNG images as needed."""
    if path.suffix.lower() == ".png":
        raw = path.read_bytes()
    else:
        from PIL import Image

        buf = io.BytesIO()
        Image.open(path).convert("RGB").save(buf, "PNG")
        raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _transcribe_png_data_url(data_url: str, *, vision_model: Any) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    result = vision_model.invoke([
        SystemMessage(content=_TRANSCRIBE_SYSTEM),
        HumanMessage(content=[
            {"type": "text", "text": "Transcribe this document image."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]),
    ])
    content = result.content
    return content if isinstance(content, str) else str(content)


def transcribe_image(path: Path, *, vision_model: Any) -> str:
    """Transcribe an image document to full Markdown text via the vision model."""
    return _transcribe_png_data_url(_png_data_url(path), vision_model=vision_model)


def _extract_pdf_pages(path: Path, *, vision_model: Any | None) -> list[str]:
    """Per-page PDF text via the embedded text layer; transcribe if scanned."""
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
                pix = page.get_pixmap(dpi=150)
                data_url = "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode("ascii")
                transcribed.append(_transcribe_png_data_url(data_url, vision_model=vision_model))
            if transcribed:
                pages = transcribed
    return pages


def extract_pages(path: Path, file_type: str, *, vision_model: Any | None = None) -> list[str]:
    """Return per-page preserved text for a document (Phase 1: PDF + image)."""
    if file_type == "pdf":
        return _extract_pdf_pages(path, vision_model=vision_model)
    if file_type == "image":
        if vision_model is None:
            raise ValueError("image transcription requires a vision model")
        return [transcribe_image(path, vision_model=vision_model)]
    raise UnsupportedFileTypeError(f"cannot extract text for file_type={file_type!r}")


# --------------------------------------------------------------------------- #
# Chunking (page-aware, overlapping windows)
# --------------------------------------------------------------------------- #
def _window(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    step = max(size - overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # prefer to break on whitespace near the window end
        if end < len(text):
            cut = text.rfind(" ", start + step, end)
            if cut != -1:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def chunk_pages(
    doc_id: str, pages: list[str], *, size: int = 900, overlap: int = 150
) -> list[DocumentChunk]:
    """Chunk each page's text into overlapping windows with page metadata."""
    chunks: list[DocumentChunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for window in _window(page_text, size, overlap):
            chunks.append(DocumentChunk(
                chunk_id=f"{doc_id}::{len(chunks)}", doc_id=doc_id,
                text=window, page=page_no, index=len(chunks),
            ))
    return chunks
