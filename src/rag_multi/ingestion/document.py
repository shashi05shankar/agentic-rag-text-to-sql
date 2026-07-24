"""
Purpose:        Stored document representation + page-aware chunking.
Responsibilities:
    - `IngestedDocument`: the session-stored representation built from a parser's
      UnifiedDocument (adds doc_id, chunk_count, timestamps).
    - `DocumentChunk` + `chunk_pages`: split preserved per-segment text into overlapping,
      locator-tagged windows for embedding + retrieval.
Dependencies:   pydantic; ingestion.schema (ExtractedDocument, optional structured field).
    File parsing lives in `ingestion.parsers` (open/closed parser layer).
Future extensions: token-aware chunking; per-segment sub-splitting for very large tables.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from rag_multi.ingestion.schema import ExtractedDocument


class DocumentChunk(BaseModel):
    """A retrievable slice of a document's preserved text."""

    chunk_id: str
    doc_id: str
    text: str
    page: int | None = None      # 1-based segment number (page / sheet / slide)
    index: int                   # ordinal within the document


class IngestedDocument(BaseModel):
    """The complete preserved representation of one uploaded document (session-stored)."""

    doc_id: str
    filename: str
    file_type: str               # pdf | image | excel | csv (extensible)
    page_count: int              # number of segments (pages / sheets / slides)
    full_text: str
    pages: list[str] = Field(default_factory=list)    # per-segment text
    structured: ExtractedDocument | None = None        # best-effort financial extraction
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def summary_text(self) -> str:
        """Compact structured summary for the QA agent's system prompt."""
        s = self.structured
        if s is None:
            return "(no structured financial extraction; answer from retrieved passages)"
        lines = "; ".join(f"{li.description}={li.amount}" for li in s.lines[:12])
        return (
            f"type={s.doc_type}; entity={s.primary_entity}; date={s.document_date}; "
            f"total={s.total} {s.currency}; lines=[{lines}]"
        )


def _window(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    step = max(size - overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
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
    """Chunk each segment's text into overlapping windows with segment metadata."""
    chunks: list[DocumentChunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for window in _window(page_text, size, overlap):
            chunks.append(DocumentChunk(
                chunk_id=f"{doc_id}::{len(chunks)}", doc_id=doc_id,
                text=window, page=page_no, index=len(chunks),
            ))
    return chunks
