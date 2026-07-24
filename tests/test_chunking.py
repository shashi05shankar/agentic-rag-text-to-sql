"""Heading-aware chunking + corpus loading."""
from __future__ import annotations

from rag_multi.rag.chunking import chunk_markdown, load_policy_chunks

_SAMPLE = """# Foreign Transaction Fee Policy

_Some issuer._

## What the fee is

A foreign transaction fee applies to purchases processed outside the United States.

## How the fee is calculated

The fee is 3% of the U.S.-dollar amount of each qualifying purchase.

## Tiny
x
"""


def test_chunk_markdown_splits_on_h2_and_keeps_headings() -> None:
    chunks = chunk_markdown(_SAMPLE, source="foreign_transaction_fee")
    headings = [c.heading for c in chunks]
    assert "What the fee is" in headings
    assert "How the fee is calculated" in headings
    # The near-empty "Tiny" section (body "x") is dropped.
    assert "Tiny" not in headings
    # Title + provenance captured; ids unique.
    assert all(c.title == "Foreign Transaction Fee Policy" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_load_policy_chunks_from_knowledge_dir() -> None:
    chunks = load_policy_chunks()
    assert len(chunks) >= 10, "expected multiple sections across the policy corpus"
    assert all(c.text and c.source and c.heading for c in chunks)
    sources = {c.source for c in chunks}
    assert "foreign_transaction_fee" in sources
    assert "late_payment_fee" in sources
