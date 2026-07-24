"""
Purpose:        The vision-extraction target schema + a canonical view of ground truth.
Responsibilities:
    - `ExtractedDocument`: the strict schema the vision model must return from an image.
    - `CanonicalDocument`: a flat, comparable projection of a ground-truth document,
      shared by grading (the oracle) and the warehouse loader.
    - `to_canonical`: map any generated document onto that flat projection.
Dependencies:   pydantic; generation.models.
Future extensions: confidence scores per field; bounding boxes from the vision model.

The extraction schema is intentionally a *common denominator* across doc types so one
prompt + one grader handle statements, invoices, and receipts uniformly.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from rag_multi.generation.models import (
    CreditCardStatement,
    Document,
    Invoice,
    Money,
    Receipt,
)


class ExtractedLine(BaseModel):
    """A single line the vision model reads off the document."""

    description: str = Field(description="The line/transaction description text.")
    amount: Decimal = Field(description="Signed amount; negative for credits/refunds/payments.")


class ExtractedDocument(BaseModel):
    """Strict schema the vision model fills from a document image."""

    doc_type: Literal["statement", "invoice", "receipt"] = Field(
        description="Kind of financial document."
    )
    primary_entity: str = Field(
        description="Bank/issuer for a statement; vendor/merchant for an invoice or receipt."
    )
    document_date: date | None = Field(
        default=None,
        description="Statement date, invoice issue date, or receipt purchase date (YYYY-MM-DD).",
    )
    total: Decimal | None = Field(
        default=None,
        description="Statement new balance, or invoice/receipt grand total.",
    )
    currency: str = Field(default="USD")
    lines: list[ExtractedLine] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Canonical projection of ground truth (shared by grading + warehouse)
# --------------------------------------------------------------------------- #
class CanonicalLine(BaseModel):
    description: str
    amount: Money
    line_date: date | None = None
    vendor: str | None = None


class CanonicalDocument(BaseModel):
    doc_id: str
    doc_type: str
    primary_entity: str
    document_date: date
    total: Money
    currency: str
    lines: list[CanonicalLine]


def extracted_to_canonical(extracted: ExtractedDocument, doc_id: str = "uploaded") -> CanonicalDocument:
    """Adapt a vision-extracted document into the canonical view the agent consumes.

    Extraction may omit the date/total; fall back to sensible defaults so an uploaded
    document is still explainable. Per-line vendor defaults to the primary entity.
    """
    from datetime import date as _date

    return CanonicalDocument(
        doc_id=doc_id,
        doc_type=extracted.doc_type,
        primary_entity=extracted.primary_entity or "Unknown",
        document_date=extracted.document_date or _date.today(),
        total=extracted.total if extracted.total is not None else Decimal("0"),
        currency=extracted.currency,
        lines=[
            CanonicalLine(description=li.description, amount=li.amount,
                          vendor=extracted.primary_entity)
            for li in extracted.lines
        ],
    )


def to_canonical(doc: Document) -> CanonicalDocument:
    """Flatten a ground-truth document into the comparable canonical view."""
    if isinstance(doc, CreditCardStatement):
        lines = [
            CanonicalLine(description=t.description, amount=t.amount,
                          line_date=t.posted_date, vendor=t.vendor)
            for t in doc.transactions
        ]
        return CanonicalDocument(
            doc_id=doc.doc_id, doc_type=doc.doc_type.value, primary_entity=doc.issuer,
            document_date=doc.statement_date, total=doc.new_balance,
            currency=doc.currency, lines=lines,
        )
    if isinstance(doc, Invoice):
        lines = [CanonicalLine(description=li.description, amount=li.amount,
                               line_date=doc.issue_date, vendor=doc.vendor)
                 for li in doc.line_items]
        return CanonicalDocument(
            doc_id=doc.doc_id, doc_type=doc.doc_type.value, primary_entity=doc.vendor,
            document_date=doc.issue_date, total=doc.total, currency=doc.currency, lines=lines,
        )
    if isinstance(doc, Receipt):
        lines = [CanonicalLine(description=li.description, amount=li.amount,
                               line_date=doc.purchased_at, vendor=doc.vendor)
                 for li in doc.line_items]
        return CanonicalDocument(
            doc_id=doc.doc_id, doc_type=doc.doc_type.value, primary_entity=doc.vendor,
            document_date=doc.purchased_at, total=doc.total, currency=doc.currency, lines=lines,
        )
    raise TypeError(f"cannot canonicalize {type(doc)!r}")
