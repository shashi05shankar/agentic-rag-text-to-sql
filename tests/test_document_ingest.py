"""Ingestion orchestration: preserves full text + indexes; routes via the parser registry."""
from __future__ import annotations

import pytest

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.documents.ingest import ingest_file
from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.generation.render import render_pdf
from rag_multi.ingestion.parsers import UnsupportedFileTypeError


def test_ingest_pdf_preserves_full_text_and_indexes(tmp_path) -> None:
    invoice = generate_records(load_persona(), seed=42, statements=0, invoices=1, receipts=0)[0]
    pdf = tmp_path / "invoice.pdf"
    render_pdf(invoice, pdf)

    document, index = ingest_file(
        path=pdf, filename="invoice.pdf",
        embeddings=DeterministicFakeEmbeddings(), vision_model=None, extractor=None,
    )

    # Full text preserved (contains fields absent from the tiny structured schema).
    assert document.file_type == "pdf"
    assert document.page_count >= 1
    assert invoice.invoice_number in document.full_text
    assert invoice.vendor in document.full_text
    # Chunks embedded into the per-document index.
    assert document.chunk_count > 0
    assert index.count() == document.chunk_count


def test_ingest_unsupported_type_raises(tmp_path) -> None:
    # An audio type — not yet supported (future phase), so no parser is registered.
    f = tmp_path / "clip.mp3"
    f.write_bytes(b"placeholder")
    with pytest.raises(UnsupportedFileTypeError):
        ingest_file(path=f, filename="clip.mp3", embeddings=DeterministicFakeEmbeddings())
