"""Warehouse: load canonical records and run the Phase-4 query surface (in-memory)."""
from __future__ import annotations

from decimal import Decimal

from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.ingestion.schema import to_canonical
from rag_multi.warehouse.store import Warehouse


def _loaded_warehouse() -> Warehouse:
    docs = generate_records(load_persona(), seed=42, statements=2, invoices=2, receipts=2)
    wh = Warehouse.open(":memory:")
    wh.load_dataset(to_canonical(d) for d in docs)
    return wh


def test_load_and_count() -> None:
    with _loaded_warehouse() as wh:
        assert wh.count() == 6
        assert len(wh.documents()) == 6


def test_charges_for_vendor_and_totals() -> None:
    with _loaded_warehouse() as wh:
        # FreshCart Market appears across statements/receipts in seed 42.
        charges = wh.charges_for_vendor("freshcart market")  # case-insensitive
        assert charges, "expected FreshCart charges in the dataset"
        assert all("amount" in c and "line_date" in c for c in charges)

        totals = wh.vendor_totals()
        assert totals and all(isinstance(row["total"], Decimal) for row in totals)


def test_load_is_idempotent() -> None:
    docs = generate_records(load_persona(), seed=42, statements=1, invoices=0, receipts=0)
    canon = to_canonical(docs[0])
    with Warehouse.open(":memory:") as wh:
        wh.load_document(canon)
        wh.load_document(canon)  # second load must not duplicate
        assert wh.count() == 1
