"""
Purpose:        Orchestrate ingestion: parse -> UnifiedDocument -> chunk -> embed -> index.
Responsibilities:
    - Select a parser via the registry (open/closed — no per-type branching here).
    - Preserve the full document (all segments) + best-effort structured extraction.
    - Chunk + embed into a per-document DocumentIndex.
Dependencies:   ingestion.parsers (registry + UnifiedDocument), ingestion.document
    (IngestedDocument, chunk_pages), rag.document_index.
Future extensions: async ingestion; dedup by content hash.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.document import DocumentChunk, IngestedDocument, chunk_pages
from rag_multi.ingestion.parsers import ParseContext, ParserRegistry, default_registry

_LOG = get_logger(__name__)


def ingest_file(
    *,
    path: Path,
    filename: str,
    vision_model: Any | None = None,
    extractor: Any | None = None,
    registry: ParserRegistry | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> tuple[IngestedDocument, list[DocumentChunk]]:
    """Parse + chunk a file into a preserved document and its chunks.

    The parser is chosen by the registry from the filename extension; every file type
    yields a `UnifiedDocument`, so this orchestration is type-agnostic. The returned
    chunks are added to the shared corpus index by the caller (see documents.store).
    """
    path = Path(path)
    registry = registry or default_registry()
    parser = registry.get(filename)  # raises UnsupportedFileTypeError for unknown types

    unified = parser.parse(
        path, context=ParseContext(vision_model=vision_model, extractor=extractor))
    pages = unified.page_texts()
    doc_id = f"doc-{uuid.uuid4().hex[:12]}"
    chunks = chunk_pages(doc_id, pages, size=chunk_size, overlap=chunk_overlap)

    document = IngestedDocument(
        doc_id=doc_id, filename=filename, file_type=unified.file_type,
        page_count=len(pages), full_text=unified.full_text, pages=pages,
        structured=unified.structured, tables=unified.tables, chunk_count=len(chunks),
        metadata={**unified.metadata, "bytes": path.stat().st_size},
    )
    _LOG.info("Parsed %s (%s, %s): %d segments, %d chunks",
              filename, doc_id, unified.file_type, document.page_count, document.chunk_count)
    return document, chunks
