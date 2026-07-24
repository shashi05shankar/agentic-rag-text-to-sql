"""
Purpose:        The agent's typed tools, bound to the current request's dependencies.
Responsibilities:
    - `find_charge`: locate a charge in the currently-loaded document.
    - `lookup_prior_charges`: pull a vendor's history from the warehouse.
    - `compare_charges`: summarize a vendor's amounts (recurring? fee? anomalous?).
    - `retrieve_policy`: fetch citation-ready billing-policy passages (RAG).
Dependencies:   langchain-core tools; warehouse.Warehouse; rag.PolicyRetriever.
Future extensions: dispute-filing tool; date-range filters; currency conversion.

Tools are built per request via `build_tools` so they close over the specific document
under discussion while sharing the process-wide warehouse and retriever.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from langchain_core.tools import BaseTool, tool

from rag_multi.ingestion.schema import CanonicalDocument
from rag_multi.rag.retriever import PolicyRetriever, format_context
from rag_multi.warehouse.store import Warehouse

_AMOUNT_RE = re.compile(r"-?\$?\d+(?:\.\d{1,2})?")


def _fmt_amount(value: Decimal) -> str:
    return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"


def _parse_amount(text: str) -> Decimal | None:
    match = _AMOUNT_RE.search(text)
    if not match:
        return None
    try:
        return Decimal(match.group().replace("$", ""))
    except InvalidOperation:
        return None


def build_tools(
    *,
    warehouse: Warehouse,
    retriever: PolicyRetriever,
    document: CanonicalDocument | None,
) -> list[BaseTool]:
    """Build the agent tool set bound to this request's document + dependencies."""

    @tool
    def find_charge(query: str) -> str:
        """Locate a charge on the current document by description, vendor, or dollar amount.
        Use this to pin down the exact charge the user is asking about."""
        if document is None:
            return "No document is currently loaded."
        needle = query.strip().lower()
        amount = _parse_amount(query)
        matches = []
        for line in document.lines:
            hay = f"{line.description} {line.vendor or ''}".lower()
            if (needle and needle in hay) or (amount is not None and line.amount == amount):
                when = line.line_date.isoformat() if line.line_date else "n/a"
                matches.append(
                    f"- {when} | {line.description} | {line.vendor or 'n/a'} | {_fmt_amount(line.amount)}"
                )
        if not matches:
            return f"No charge matching {query!r} was found on the current document."
        return "Matching charges:\n" + "\n".join(matches[:10])

    @tool
    def lookup_prior_charges(vendor: str) -> str:
        """Look up the cardholder's historical charges from a vendor across all documents.
        Use this to see whether a charge is recurring or has appeared before."""
        rows = warehouse.charges_for_vendor(vendor)
        if not rows:
            return f"No prior charges found for vendor {vendor!r}."
        lines = [
            f"- {r['line_date']} | {r['description']} | {_fmt_amount(Decimal(str(r['amount'])))}"
            for r in rows
        ]
        return f"Prior charges for {vendor!r} ({len(rows)}):\n" + "\n".join(lines[:20])

    @tool
    def compare_charges(vendor: str) -> str:
        """Summarize a vendor's charge history (count, min, max, average, latest) to judge
        whether the current charge is consistent, recurring, or unusual."""
        rows = warehouse.charges_for_vendor(vendor)
        amounts = [Decimal(str(r["amount"])) for r in rows if Decimal(str(r["amount"])) > 0]
        if not amounts:
            return f"No positive charges on record for {vendor!r} to compare against."
        avg = sum(amounts) / len(amounts)
        latest = rows[-1]
        return (
            f"{vendor!r}: {len(amounts)} charges | min {_fmt_amount(min(amounts))} | "
            f"max {_fmt_amount(max(amounts))} | avg ${avg:,.2f} | "
            f"latest {latest['line_date']} {_fmt_amount(Decimal(str(latest['amount'])))}"
        )

    @tool
    def retrieve_policy(query: str) -> str:
        """Retrieve relevant billing-policy passages to cite when explaining a charge
        (e.g. foreign transaction fees, late fees, refunds, subscriptions)."""
        return format_context(retriever.retrieve_policy(query, k=4))

    return [find_charge, lookup_prior_charges, compare_charges, retrieve_policy]
