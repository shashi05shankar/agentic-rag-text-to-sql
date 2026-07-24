"""Ingestion preserves the FULL document text + builds a populated index (offline)."""
from __future__ import annotations

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.documents.ingest import ingest_file
from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.generation.render import render_pdf
from rag_multi.ingestion.document import UnsupportedFileTypeError, detect_file_type


def test_detect_file_type() -> None:
    assert detect_file_type("a.pdf") == "pdf"
    assert detect_file_type("a.PNG") == "image"
    assert detect_file_type("a.jpg") == "image"


def test_unsupported_type_names_future_phase() -> None:
    try:
        detect_file_type("data.xlsx")
    except UnsupportedFileTypeError as exc:
        assert "later phase" in str(exc)
    else:
        raise AssertionError("expected UnsupportedFileTypeError")


def test_ingest_pdf_preserves_full_text_and_indexes(tmp_path) -> None:
    invoice = generate_records(load_persona(), seed=42, statements=0, invoices=1, receipts=0)[0]
    pdf = tmp_path / "invoice.pdf"
    render_pdf(invoice, pdf)

    document, index = ingest_file(
        path=pdf, filename="invoice.pdf",
        embeddings=DeterministicFakeEmbeddings(), vision_model=None, extractor=None,
    )

    # The full text is preserved (not discarded) and contains fields absent from the
    # tiny structured schema — e.g. the invoice number.
    assert document.file_type == "pdf"
    assert document.page_count >= 1
    assert invoice.invoice_number in document.full_text
    assert invoice.vendor in document.full_text
    # Chunks were embedded into the per-document index.
    assert document.chunk_count > 0
    assert index.count() == document.chunk_count
