"""
Purpose:        Typed domain models for synthetic financial documents + their ground truth.
Responsibilities:
    - Define statements, invoices, receipts and their line items with exact money math.
    - Enforce internal consistency (totals reconcile) via validators, so every
      generated document is a *correct* oracle for extraction eval.
    - Serialize losslessly to/from JSON (Decimals as strings, dates as ISO).
Dependencies:   pydantic, decimal (stdlib).
Future extensions: multi-currency, itemized tax, statement interest/APR lines.

The JSON produced by `model_dump(mode="json")` IS the Phase-2 extraction target schema.
"""
from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Annotated, Any, Union

from pydantic import BaseModel, BeforeValidator, Field, model_validator

_CENTS = Decimal("0.01")


def to_money(value: Any) -> Decimal:
    """Coerce any numeric/str value to a 2-dp Decimal (half-up)."""
    return Decimal(str(value)).quantize(_CENTS, rounding=ROUND_HALF_UP)


# Money fields are quantized on assignment so equality/reconciliation is exact.
Money = Annotated[Decimal, BeforeValidator(to_money)]


class DocumentType(str, Enum):
    STATEMENT = "statement"
    INVOICE = "invoice"
    RECEIPT = "receipt"


class ChargeKind(str, Enum):
    PURCHASE = "purchase"
    SUBSCRIPTION = "subscription"
    PAYMENT = "payment"      # cardholder paying the card (credit, negative amount)
    REFUND = "refund"        # merchant refund (credit, negative amount)
    FEE = "fee"
    FX_FEE = "fx_fee"        # foreign-transaction fee
    LATE_FEE = "late_fee"

    @property
    def is_credit(self) -> bool:
        return self in {ChargeKind.PAYMENT, ChargeKind.REFUND}

    @property
    def is_fee(self) -> bool:
        return self in {ChargeKind.FEE, ChargeKind.FX_FEE, ChargeKind.LATE_FEE}


# --------------------------------------------------------------------------- #
# Line-level records
# --------------------------------------------------------------------------- #
class Transaction(BaseModel):
    """A single posted line on a credit-card statement."""

    charge_id: str
    posted_date: date
    vendor: str
    description: str
    kind: ChargeKind
    amount: Money            # positive = charge, negative = credit


class LineItem(BaseModel):
    """A single billed line on an invoice or receipt."""

    description: str
    quantity: int = Field(ge=1)
    unit_price: Money
    amount: Money

    @model_validator(mode="after")
    def _check_amount(self) -> "LineItem":
        expected = to_money(self.unit_price * self.quantity)
        if self.amount != expected:
            raise ValueError(
                f"line amount {self.amount} != quantity*unit_price {expected}"
            )
        return self


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
class CreditCardStatement(BaseModel):
    doc_type: DocumentType = DocumentType.STATEMENT
    doc_id: str
    currency: str = "USD"

    issuer: str
    product: str
    cardholder: str
    card_last4: str
    period_start: date
    period_end: date
    statement_date: date
    payment_due_date: date

    previous_balance: Money
    transactions: list[Transaction]
    payments_credits: Money   # positive number shown as a credit
    purchases: Money
    fees: Money
    new_balance: Money
    minimum_payment: Money

    @model_validator(mode="after")
    def _reconcile(self) -> "CreditCardStatement":
        credits = to_money(-sum((t.amount for t in self.transactions if t.kind.is_credit), Decimal(0)))
        purchases = to_money(sum((t.amount for t in self.transactions if not t.kind.is_credit and not t.kind.is_fee), Decimal(0)))
        fees = to_money(sum((t.amount for t in self.transactions if t.kind.is_fee), Decimal(0)))
        expected_balance = to_money(self.previous_balance - credits + purchases + fees)
        if (self.payments_credits, self.purchases, self.fees) != (credits, purchases, fees):
            raise ValueError("statement category subtotals do not match transactions")
        if self.new_balance != expected_balance:
            raise ValueError(
                f"new_balance {self.new_balance} != reconciled {expected_balance}"
            )
        return self


class Invoice(BaseModel):
    doc_type: DocumentType = DocumentType.INVOICE
    doc_id: str
    currency: str = "USD"

    invoice_number: str
    vendor: str
    vendor_category: str
    bill_to: str
    issue_date: date
    due_date: date

    line_items: list[LineItem]
    subtotal: Money
    tax: Money
    total: Money

    @model_validator(mode="after")
    def _reconcile(self) -> "Invoice":
        subtotal = to_money(sum((li.amount for li in self.line_items), Decimal(0)))
        if self.subtotal != subtotal:
            raise ValueError(f"subtotal {self.subtotal} != sum(line items) {subtotal}")
        if self.total != to_money(self.subtotal + self.tax):
            raise ValueError(f"total {self.total} != subtotal + tax")
        return self


class Receipt(BaseModel):
    doc_type: DocumentType = DocumentType.RECEIPT
    doc_id: str
    currency: str = "USD"

    receipt_number: str
    vendor: str
    vendor_category: str
    purchased_at: date
    payment_method: str

    line_items: list[LineItem]
    subtotal: Money
    tax: Money
    total: Money

    @model_validator(mode="after")
    def _reconcile(self) -> "Receipt":
        subtotal = to_money(sum((li.amount for li in self.line_items), Decimal(0)))
        if self.subtotal != subtotal:
            raise ValueError(f"subtotal {self.subtotal} != sum(line items) {subtotal}")
        if self.total != to_money(self.subtotal + self.tax):
            raise ValueError(f"total {self.total} != subtotal + tax")
        return self


Document = Union[CreditCardStatement, Invoice, Receipt]

_DOC_BY_TYPE: dict[str, type[BaseModel]] = {
    DocumentType.STATEMENT.value: CreditCardStatement,
    DocumentType.INVOICE.value: Invoice,
    DocumentType.RECEIPT.value: Receipt,
}


def load_document(data: dict[str, Any]) -> Document:
    """Rebuild the correct document subclass from a ground-truth JSON dict."""
    doc_type = data.get("doc_type")
    model = _DOC_BY_TYPE.get(doc_type)
    if model is None:
        raise ValueError(f"unknown doc_type: {doc_type!r}")
    return model.model_validate(data)  # type: ignore[return-value]


class ManifestEntry(BaseModel):
    """One row in the dataset manifest (metadata + artifact paths, relative to data dir)."""

    doc_id: str
    doc_type: DocumentType
    vendor: str | None = None
    total: Money | None = None
    ground_truth: str
    pdf: str | None = None
    png: str | None = None


class Manifest(BaseModel):
    seed: int
    count: int
    entries: list[ManifestEntry]
