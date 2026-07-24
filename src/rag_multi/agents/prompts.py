"""
Purpose:        System/rewrite prompts + a compact document summary for the agent.
Dependencies:   ingestion.schema (CanonicalDocument). Pure string building.
Future extensions: few-shot exemplars; locale-aware money formatting.
"""
from __future__ import annotations

from decimal import Decimal

from rag_multi.ingestion.schema import CanonicalDocument

_MAX_SUMMARY_LINES = 25

REWRITE_SYSTEM = (
    "Given the conversation so far and a follow-up question, rewrite the follow-up as a "
    "single standalone question that makes sense without the prior context. "
    "Output only the rewritten question, nothing else."
)

SYSTEM_TEMPLATE = """You are a financial charge-explanation assistant. The user asks why a \
specific charge appears on their financial document. Explain it accurately and concisely.

Use the tools to ground every answer:
- find_charge: locate the exact charge on the current document.
- lookup_prior_charges / compare_charges: check the vendor's history in the warehouse.
- retrieve_policy: fetch billing-policy passages, and CITE them by their tag, e.g. \
(foreign_transaction_fee > How the fee is calculated).

Never invent policy or amounts. If the tools do not support an answer, say what is missing.

{document_block}"""


def _fmt(value: Decimal) -> str:
    return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"


def summarize_document(doc: CanonicalDocument | None) -> str:
    if doc is None:
        return "No document is currently loaded. Answer only from tools and policy."
    header = (
        f"Current document [{doc.doc_type}] {doc.doc_id}\n"
        f"  Entity: {doc.primary_entity} | Date: {doc.document_date} | "
        f"Total: {_fmt(doc.total)} {doc.currency}\n  Lines:"
    )
    rows = []
    for line in doc.lines[:_MAX_SUMMARY_LINES]:
        when = line.line_date.isoformat() if line.line_date else "n/a"
        rows.append(f"    - {when} | {line.description} | {_fmt(line.amount)}")
    if len(doc.lines) > _MAX_SUMMARY_LINES:
        rows.append(f"    - ... ({len(doc.lines) - _MAX_SUMMARY_LINES} more)")
    return header + "\n" + "\n".join(rows)


def system_prompt(doc: CanonicalDocument | None) -> str:
    return SYSTEM_TEMPLATE.format(document_block=summarize_document(doc))
