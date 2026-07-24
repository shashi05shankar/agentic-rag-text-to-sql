"""
Purpose:        Derive a golden Q&A set from the synthetic documents (no manual labeling).
Responsibilities:
    - For recognizable charges (FX fee, late fee, refund, subscription), emit a
      natural-language question, the doc it concerns, and the policy that should be
      cited to answer it.
Dependencies:   pydantic; ingestion.schema (CanonicalDocument).
Future extensions: paraphrase questions with an LLM; add expected-answer rubrics.

The `expected_policy` labels double as retrieval ground truth (see retrieval_eval).
"""
from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel

from rag_multi.ingestion.schema import CanonicalDocument


class GoldenQA(BaseModel):
    doc_id: str
    question: str
    expected_policy: str            # policy source stem that answers the question
    charge_description: str
    charge_amount: Decimal


def _fmt(amount: Decimal) -> str:
    return f"${abs(amount):,.2f}"


def _classify(description: str) -> str | None:
    d = description.lower()
    if "foreign transaction fee" in d:
        return "foreign_transaction_fee"
    if "late payment fee" in d or "late fee" in d:
        return "late_payment_fee"
    if "refund" in d:
        return "refunds_and_chargebacks"
    if any(cat in d for cat in ("saas", "cloud", "entertainment", "software")):
        return "subscription_renewals"
    return None


def _question(policy: str, description: str, amount: Decimal) -> str:
    money = _fmt(amount)
    if policy == "foreign_transaction_fee":
        return f"Why was I charged a {money} foreign transaction fee?"
    if policy == "late_payment_fee":
        return f"Why is there a {money} late payment fee on my statement?"
    if policy == "refunds_and_chargebacks":
        return f"What is the {money} refund credit on my statement for?"
    if policy == "subscription_renewals":
        return f"Why am I being charged {money} for '{description}'?"
    return f"Why was I charged {money} for '{description}'?"


def build_golden(documents: list[CanonicalDocument]) -> list[GoldenQA]:
    """Build golden Q&A items from recognizable charges across the documents."""
    golden: list[GoldenQA] = []
    seen: set[tuple[str, str]] = set()
    for doc in documents:
        for line in doc.lines:
            policy = _classify(line.description)
            if policy is None:
                continue
            key = (doc.doc_id, policy)
            if key in seen:  # one exemplar per (doc, policy) keeps the set balanced
                continue
            seen.add(key)
            golden.append(GoldenQA(
                doc_id=doc.doc_id,
                question=_question(policy, line.description, line.amount),
                expected_policy=policy,
                charge_description=line.description,
                charge_amount=line.amount,
            ))
    return golden
