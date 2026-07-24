"""Generator: determinism and coverage of the interesting charge types."""
from __future__ import annotations

from rag_multi.generation.generator import generate_records
from rag_multi.generation.models import ChargeKind, CreditCardStatement
from rag_multi.generation.persona import load_persona


def test_generation_is_deterministic() -> None:
    persona = load_persona()
    a = generate_records(persona, seed=7, statements=2, invoices=2, receipts=2)
    b = generate_records(persona, seed=7, statements=2, invoices=2, receipts=2)
    assert [d.model_dump(mode="json") for d in a] == [d.model_dump(mode="json") for d in b]


def test_first_statement_covers_special_charges() -> None:
    persona = load_persona()
    docs = generate_records(persona, seed=42, statements=1, invoices=0, receipts=0)
    stmt = docs[0]
    assert isinstance(stmt, CreditCardStatement)
    kinds = {t.kind for t in stmt.transactions}
    # force_specials on the first statement guarantees these exist.
    assert ChargeKind.FX_FEE in kinds
    assert ChargeKind.REFUND in kinds
    assert ChargeKind.LATE_FEE in kinds
    assert ChargeKind.PAYMENT in kinds


def test_dataset_type_counts() -> None:
    persona = load_persona()
    docs = generate_records(persona, seed=1, statements=3, invoices=4, receipts=5)
    assert sum(d.doc_type.value == "statement" for d in docs) == 3
    assert sum(d.doc_type.value == "invoice" for d in docs) == 4
    assert sum(d.doc_type.value == "receipt" for d in docs) == 5
