"""
Purpose:        Deterministically synthesize correct financial-document records.
Responsibilities:
    - Build credit-card statements, invoices, and receipts from the persona catalog.
    - Guarantee coverage of the "interesting" charge types (subscription, refund,
      foreign-transaction fee, late fee) so downstream RAG/explanation has something
      to reason about.
    - Be fully seeded: same seed -> byte-identical records.
Dependencies:   models, persona (stdlib random, datetime, decimal).
Future extensions: interest accrual, disputed charges, installment plans.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

from rag_multi.generation.models import (
    ChargeKind,
    CreditCardStatement,
    Document,
    Invoice,
    LineItem,
    Receipt,
    Transaction,
    to_money,
)
from rag_multi.generation.persona import Persona, VendorSpec

# Base period; fixed so runs are reproducible regardless of wall-clock time.
_BASE_MONTH = date(2025, 1, 1)

_ITEMS_BY_CATEGORY: dict[str, list[str]] = {
    "Groceries": ["Organic bananas", "Whole milk 1 gal", "Sourdough loaf", "Free-range eggs",
                  "Cheddar block", "Roma tomatoes", "Ground coffee 12oz", "Olive oil 500ml"],
    "Dining": ["Margherita pizza", "Caesar salad", "Double espresso", "Tiramisu",
               "House red (glass)", "Bruschetta"],
    "Fuel": ["Unleaded fuel", "Car wash", "Wiper fluid"],
    "Retail": ["Trail jacket", "Merino wool socks", "Insulated bottle", "A5 notebook",
               "Paperback novel", "LED desk lamp"],
    "Travel": ["Economy fare", "Seat selection", "Checked bag"],
    "_saas": ["Pro plan (monthly)", "Additional seat", "Storage add-on 100GB",
              "API usage overage", "Priority support"],
}


def _month_bounds(offset: int) -> tuple[date, date]:
    start = date(_BASE_MONTH.year + (offset // 12), (offset % 12) + 1, 1)
    next_month = date(start.year + (start.month // 12), (start.month % 12) + 1, 1)
    return start, next_month - timedelta(days=1)


def _items_for(category: str, subscription: bool) -> list[str]:
    if subscription or category in {"SaaS / Cloud", "Software", "Entertainment"}:
        return _ITEMS_BY_CATEGORY["_saas"]
    return _ITEMS_BY_CATEGORY.get(category, ["Item"])


class DocumentGenerator:
    """Seeded generator; construct once per dataset build."""

    def __init__(self, persona: Persona, seed: int = 42) -> None:
        self.persona = persona
        self.rng = random.Random(seed)
        self._seq = 0

    # -- helpers ----------------------------------------------------------- #
    def _next(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:04d}"

    def _amount(self, vendor: VendorSpec) -> Decimal:
        lo, hi = vendor.amount
        return to_money(self.rng.uniform(lo, hi))

    def _day_in(self, start: date, end: date) -> date:
        span = (end - start).days
        return start + timedelta(days=self.rng.randint(0, max(span, 0)))

    # -- statements -------------------------------------------------------- #
    def statement(self, offset: int, *, force_specials: bool = False) -> CreditCardStatement:
        p = self.persona
        start, end = _month_bounds(offset)
        statement_date = end
        due = end + timedelta(days=24)
        txns: list[Transaction] = []

        # Monthly payment against last cycle (a credit).
        txns.append(Transaction(
            charge_id=self._next("txn"), posted_date=self._day_in(start, end),
            vendor=p.card.issuer, description="Payment received - thank you",
            kind=ChargeKind.PAYMENT, amount=-to_money(self.rng.uniform(150, 600)),
        ))

        # A block of purchases/subscriptions.
        n_purchases = self.rng.randint(6, 10)
        foreign_vendor: VendorSpec | None = None
        refundable: Transaction | None = None
        for _ in range(n_purchases):
            v = self.rng.choice(p.vendors)
            amount = self._amount(v)
            kind = ChargeKind.SUBSCRIPTION if v.kind == ChargeKind.SUBSCRIPTION else ChargeKind.PURCHASE
            txn = Transaction(
                charge_id=self._next("txn"), posted_date=self._day_in(start, end),
                vendor=v.name, description=f"{v.name} - {v.category}",
                kind=kind, amount=amount,
            )
            txns.append(txn)
            if v.foreign and foreign_vendor is None:
                foreign_vendor = v
                txns.append(Transaction(
                    charge_id=self._next("txn"), posted_date=txn.posted_date,
                    vendor=v.name, description=f"Foreign transaction fee - {v.name}",
                    kind=ChargeKind.FX_FEE,
                    amount=to_money(amount * Decimal(str(p.policy.foreign_transaction_fee_rate))),
                ))
            if kind == ChargeKind.PURCHASE and refundable is None:
                refundable = txn

        # Force a foreign purchase + fee on the first cycle if none occurred.
        if force_specials and foreign_vendor is None:
            fv = next((v for v in p.vendors if v.foreign), None)
            if fv is not None:
                amount = self._amount(fv)
                d = self._day_in(start, end)
                txns.append(Transaction(
                    charge_id=self._next("txn"), posted_date=d, vendor=fv.name,
                    description=f"{fv.name} - {fv.category}", kind=ChargeKind.PURCHASE, amount=amount,
                ))
                txns.append(Transaction(
                    charge_id=self._next("txn"), posted_date=d, vendor=fv.name,
                    description=f"Foreign transaction fee - {fv.name}", kind=ChargeKind.FX_FEE,
                    amount=to_money(amount * Decimal(str(p.policy.foreign_transaction_fee_rate))),
                ))

        # A refund (credit) referencing a prior purchase.
        if (force_specials or self.rng.random() < 0.4) and refundable is not None:
            txns.append(Transaction(
                charge_id=self._next("txn"), posted_date=self._day_in(start, end),
                vendor=refundable.vendor, description=f"Refund - {refundable.vendor}",
                kind=ChargeKind.REFUND, amount=-refundable.amount,
            ))

        # A late fee.
        if force_specials or self.rng.random() < 0.25:
            txns.append(Transaction(
                charge_id=self._next("txn"), posted_date=self._day_in(start, end),
                vendor=p.card.issuer, description="Late payment fee",
                kind=ChargeKind.LATE_FEE, amount=to_money(p.policy.late_fee),
            ))

        txns.sort(key=lambda t: t.posted_date)

        credits = to_money(-sum((t.amount for t in txns if t.kind.is_credit), Decimal(0)))
        purchases = to_money(sum((t.amount for t in txns if not t.kind.is_credit and not t.kind.is_fee), Decimal(0)))
        fees = to_money(sum((t.amount for t in txns if t.kind.is_fee), Decimal(0)))
        previous_balance = to_money(self.rng.uniform(200, 900))
        new_balance = to_money(previous_balance - credits + purchases + fees)
        minimum_payment = self._minimum_payment(new_balance)

        return CreditCardStatement(
            doc_id=self._next("stmt"), issuer=p.card.issuer, product=p.card.product,
            cardholder=p.cardholder.name, card_last4=p.card.last4,
            period_start=start, period_end=end, statement_date=statement_date,
            payment_due_date=due, previous_balance=previous_balance, transactions=txns,
            payments_credits=credits, purchases=purchases, fees=fees,
            new_balance=new_balance, minimum_payment=minimum_payment,
        )

    def _minimum_payment(self, new_balance: Decimal) -> Decimal:
        if new_balance <= 0:
            return to_money(0)
        pct = to_money(new_balance * Decimal(str(self.persona.policy.minimum_payment_rate)))
        floor = to_money(25)
        return min(new_balance, max(pct, floor))

    # -- invoices ---------------------------------------------------------- #
    def invoice(self, offset: int) -> Invoice:
        p = self.persona
        vendor = self.rng.choice([v for v in p.vendors] )
        issue = self._day_in(*_month_bounds(offset))
        due = issue + timedelta(days=30)
        items = self._line_items(vendor, count=self.rng.randint(2, 5))
        subtotal = to_money(sum((li.amount for li in items), Decimal(0)))
        tax = to_money(subtotal * Decimal(str(p.policy.tax_rate)))
        return Invoice(
            doc_id=self._next("inv"), invoice_number=self._next("INV").upper(),
            vendor=vendor.name, vendor_category=vendor.category, bill_to=p.cardholder.name,
            issue_date=issue, due_date=due, line_items=items,
            subtotal=subtotal, tax=tax, total=to_money(subtotal + tax),
        )

    # -- receipts ---------------------------------------------------------- #
    def receipt(self, offset: int) -> Receipt:
        p = self.persona
        pos_vendors = [v for v in p.vendors if v.kind == ChargeKind.PURCHASE and not v.foreign]
        vendor = self.rng.choice(pos_vendors or p.vendors)
        when = self._day_in(*_month_bounds(offset))
        items = self._line_items(vendor, count=self.rng.randint(1, 6))
        subtotal = to_money(sum((li.amount for li in items), Decimal(0)))
        tax = to_money(subtotal * Decimal(str(p.policy.tax_rate)))
        return Receipt(
            doc_id=self._next("rcpt"), receipt_number=self._next("R").upper(),
            vendor=vendor.name, vendor_category=vendor.category, purchased_at=when,
            payment_method=f"Visa ****{p.card.last4}", line_items=items,
            subtotal=subtotal, tax=tax, total=to_money(subtotal + tax),
        )

    def _line_items(self, vendor: VendorSpec, count: int) -> list[LineItem]:
        names = _items_for(vendor.category, vendor.kind == ChargeKind.SUBSCRIPTION)
        lo, hi = vendor.amount
        items: list[LineItem] = []
        for _ in range(count):
            desc = self.rng.choice(names)
            qty = self.rng.randint(1, 3)
            unit = to_money(self.rng.uniform(lo / 4, hi / 2))
            items.append(LineItem(description=desc, quantity=qty, unit_price=unit,
                                  amount=to_money(unit * qty)))
        return items


def generate_records(
    persona: Persona,
    *,
    seed: int = 42,
    statements: int = 3,
    invoices: int = 4,
    receipts: int = 5,
) -> list[Document]:
    """Generate a mixed dataset of document records (no rendering)."""
    gen = DocumentGenerator(persona, seed=seed)
    docs: list[Document] = []
    for i in range(statements):
        docs.append(gen.statement(i, force_specials=(i == 0)))
    for i in range(invoices):
        docs.append(gen.invoice(i))
    for i in range(receipts):
        docs.append(gen.receipt(i))
    return docs
