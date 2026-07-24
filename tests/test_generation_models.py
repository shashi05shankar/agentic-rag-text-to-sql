"""Model invariants: money quantization, line-item and document reconciliation."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from rag_multi.generation.models import (
    ChargeKind,
    CreditCardStatement,
    Invoice,
    LineItem,
    Receipt,
    Transaction,
    load_document,
    to_money,
)


def test_money_quantizes_half_up() -> None:
    assert to_money("42.005") == Decimal("42.01")
    assert to_money(9.999) == Decimal("10.00")


def test_line_item_amount_validator_rejects_mismatch() -> None:
    with pytest.raises(ValueError):
        LineItem(description="x", quantity=2, unit_price="5.00", amount="9.00")


def test_invoice_reconciles_and_round_trips() -> None:
    items = [
        LineItem(description="Pro plan", quantity=1, unit_price="20.00", amount="20.00"),
        LineItem(description="Seat", quantity=2, unit_price="5.00", amount="10.00"),
    ]
    inv = Invoice(
        doc_id="inv-1", invoice_number="INV-1", vendor="NimbusCloud",
        vendor_category="SaaS", bill_to="Jordan Rivera",
        issue_date=date(2025, 1, 5), due_date=date(2025, 2, 4),
        line_items=items, subtotal="30.00", tax="2.63", total="32.63",
    )
    assert inv.total == Decimal("32.63")
    # JSON round-trip via the type-dispatching loader.
    reloaded = load_document(inv.model_dump(mode="json"))
    assert isinstance(reloaded, Invoice)
    assert reloaded == inv


def test_invoice_rejects_wrong_total() -> None:
    with pytest.raises(ValueError):
        Invoice(
            doc_id="inv-2", invoice_number="INV-2", vendor="V", vendor_category="C",
            bill_to="J", issue_date=date(2025, 1, 1), due_date=date(2025, 1, 31),
            line_items=[LineItem(description="a", quantity=1, unit_price="10.00", amount="10.00")],
            subtotal="10.00", tax="1.00", total="12.00",  # should be 11.00
        )


def test_statement_reconciles() -> None:
    txns = [
        Transaction(charge_id="t1", posted_date=date(2025, 1, 3), vendor="Bank",
                    description="Payment", kind=ChargeKind.PAYMENT, amount="-100.00"),
        Transaction(charge_id="t2", posted_date=date(2025, 1, 8), vendor="FreshCart",
                    description="Groceries", kind=ChargeKind.PURCHASE, amount="60.00"),
        Transaction(charge_id="t3", posted_date=date(2025, 1, 9), vendor="Bank",
                    description="Late fee", kind=ChargeKind.LATE_FEE, amount="39.00"),
    ]
    stmt = CreditCardStatement(
        doc_id="stmt-1", issuer="Meridian Trust Bank", product="Visa", cardholder="Jordan",
        card_last4="5027", period_start=date(2025, 1, 1), period_end=date(2025, 1, 31),
        statement_date=date(2025, 1, 31), payment_due_date=date(2025, 2, 24),
        previous_balance="200.00", transactions=txns,
        payments_credits="100.00", purchases="60.00", fees="39.00",
        new_balance="199.00", minimum_payment="25.00",
    )
    assert stmt.new_balance == Decimal("199.00")  # 200 - 100 + 60 + 39
    assert isinstance(load_document(stmt.model_dump(mode="json")), CreditCardStatement)
