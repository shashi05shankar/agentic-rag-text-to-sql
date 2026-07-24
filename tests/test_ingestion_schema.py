"""Canonical projection: correct fields per document type."""
from __future__ import annotations

from decimal import Decimal

from rag_multi.generation.generator import generate_records
from rag_multi.generation.models import CreditCardStatement
from rag_multi.generation.persona import load_persona
from rag_multi.ingestion.schema import (
    ExtractedDocument,
    ExtractedLine,
    extracted_to_canonical,
    to_canonical,
)


def test_canonical_statement_uses_issuer_and_new_balance() -> None:
    docs = generate_records(load_persona(), seed=42, statements=1, invoices=0, receipts=0)
    stmt = docs[0]
    assert isinstance(stmt, CreditCardStatement)
    canon = to_canonical(stmt)
    assert canon.primary_entity == stmt.issuer
    assert canon.document_date == stmt.statement_date
    assert canon.total == stmt.new_balance
    assert len(canon.lines) == len(stmt.transactions)
    assert all(l.vendor for l in canon.lines)  # statements carry per-line vendor


def test_canonical_invoice_and_receipt_use_vendor_and_total() -> None:
    docs = generate_records(load_persona(), seed=42, statements=0, invoices=1, receipts=1)
    for doc in docs:
        canon = to_canonical(doc)
        assert canon.primary_entity == doc.vendor
        assert canon.total == doc.total
        assert len(canon.lines) == len(doc.line_items)


def test_extracted_to_canonical_fills_missing_defaults() -> None:
    # A vision extraction with no date/total (the model didn't find them) must still
    # produce an explainable canonical doc.
    ext = ExtractedDocument(
        doc_type="receipt", primary_entity="FreshCart Market",
        document_date=None, total=None,
        lines=[ExtractedLine(description="Milk", amount="3.50")],
    )
    canon = extracted_to_canonical(ext)
    assert canon.doc_id == "uploaded"
    assert canon.primary_entity == "FreshCart Market"
    assert canon.total == Decimal("0.00")           # None -> 0
    assert canon.document_date is not None           # None -> today
    assert canon.lines[0].vendor == "FreshCart Market"  # per-line vendor defaults to entity
