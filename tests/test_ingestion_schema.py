"""Canonical projection: correct fields per document type."""
from __future__ import annotations

from rag_multi.generation.generator import generate_records
from rag_multi.generation.models import CreditCardStatement
from rag_multi.generation.persona import load_persona
from rag_multi.ingestion.schema import to_canonical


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
