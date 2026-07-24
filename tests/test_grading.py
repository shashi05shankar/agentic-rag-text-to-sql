"""Grading: perfect extraction scores 1.0; specific errors dock the right field."""
from __future__ import annotations

from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.ingestion.grading import grade_dataset, grade_document
from rag_multi.ingestion.schema import ExtractedDocument, ExtractedLine, to_canonical


def _perfect_extraction(canon) -> ExtractedDocument:
    return ExtractedDocument(
        doc_type=canon.doc_type, primary_entity=canon.primary_entity,
        document_date=canon.document_date, total=canon.total, currency=canon.currency,
        lines=[ExtractedLine(description=l.description, amount=l.amount) for l in canon.lines],
    )


def test_perfect_extraction_scores_full() -> None:
    docs = generate_records(load_persona(), seed=42, statements=1, invoices=1, receipts=1)
    pairs = [(c, _perfect_extraction(c)) for c in map(to_canonical, docs)]
    grade = grade_dataset(pairs)
    assert grade.overall_field_accuracy == 1.0
    assert grade.mean_line_amount_recall == 1.0
    assert all(v == 1.0 for v in grade.per_field_accuracy.values())


def test_wrong_total_docks_only_total_field() -> None:
    docs = generate_records(load_persona(), seed=1, statements=0, invoices=1, receipts=0)
    canon = to_canonical(docs[0])
    extracted = _perfect_extraction(canon)
    extracted.total = canon.total + 1  # off by a dollar

    grade = grade_document(canon, extracted)
    by_field = {f.field: f.correct for f in grade.fields}
    assert by_field["total"] is False
    assert by_field["primary_entity"] and by_field["document_date"] and by_field["line_count"]
    assert grade.accuracy == 0.75  # 3 of 4 fields correct
