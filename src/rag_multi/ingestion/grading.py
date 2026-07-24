"""
Purpose:        Grade vision extraction against ground truth -> field-extraction accuracy.
Responsibilities:
    - Compare an `ExtractedDocument` to a `CanonicalDocument` field by field
      (primary_entity, document_date, total, line_count) plus a line-amount recall.
    - Aggregate per-field and overall accuracy across a dataset.
Dependencies:   pydantic; ingestion.schema. Pure/deterministic — no model calls.
Future extensions: fuzzy entity matching; per-line description scoring; currency checks.

This module produces the headline resume metric: field-extraction accuracy.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal

from pydantic import BaseModel

from rag_multi.ingestion.schema import CanonicalDocument, ExtractedDocument

_KEY_FIELDS = ("primary_entity", "document_date", "total", "line_count")


class FieldResult(BaseModel):
    field: str
    expected: str
    extracted: str | None
    correct: bool


class DocumentGrade(BaseModel):
    doc_id: str
    doc_type: str
    fields: list[FieldResult]
    line_amount_recall: float

    @property
    def accuracy(self) -> float:
        return sum(f.correct for f in self.fields) / len(self.fields)


class DatasetGrade(BaseModel):
    n_docs: int
    overall_field_accuracy: float
    per_field_accuracy: dict[str, float]
    mean_line_amount_recall: float
    grades: list[DocumentGrade]


def _norm_entity(value: str | None) -> str:
    return (value or "").strip().lower()


def _line_amount_recall(expected: CanonicalDocument, extracted: ExtractedDocument) -> float:
    """Fraction of ground-truth line amounts that appear in the extraction (multiset)."""
    if not expected.lines:
        return 1.0
    want = Counter(l.amount for l in expected.lines)
    got = Counter(Decimal(str(l.amount)) for l in extracted.lines)
    matched = sum(min(count, got.get(amount, 0)) for amount, count in want.items())
    return matched / sum(want.values())


def grade_document(expected: CanonicalDocument, extracted: ExtractedDocument) -> DocumentGrade:
    """Grade one extraction against its canonical ground truth."""
    checks: list[FieldResult] = [
        FieldResult(
            field="primary_entity", expected=expected.primary_entity,
            extracted=extracted.primary_entity,
            correct=_norm_entity(expected.primary_entity) == _norm_entity(extracted.primary_entity),
        ),
        FieldResult(
            field="document_date", expected=expected.document_date.isoformat(),
            extracted=extracted.document_date.isoformat() if extracted.document_date else None,
            correct=extracted.document_date == expected.document_date,
        ),
        FieldResult(
            field="total", expected=str(expected.total),
            extracted=str(extracted.total) if extracted.total is not None else None,
            correct=extracted.total is not None and Decimal(str(extracted.total)) == expected.total,
        ),
        FieldResult(
            field="line_count", expected=str(len(expected.lines)),
            extracted=str(len(extracted.lines)),
            correct=len(extracted.lines) == len(expected.lines),
        ),
    ]
    return DocumentGrade(
        doc_id=expected.doc_id, doc_type=expected.doc_type, fields=checks,
        line_amount_recall=_line_amount_recall(expected, extracted),
    )


def grade_dataset(pairs: list[tuple[CanonicalDocument, ExtractedDocument]]) -> DatasetGrade:
    """Aggregate grades across (canonical, extracted) pairs."""
    grades = [grade_document(exp, ext) for exp, ext in pairs]
    n = len(grades)
    if n == 0:
        return DatasetGrade(n_docs=0, overall_field_accuracy=0.0, per_field_accuracy={},
                            mean_line_amount_recall=0.0, grades=[])

    per_field: dict[str, float] = {}
    for field in _KEY_FIELDS:
        correct = sum(next(f.correct for f in g.fields if f.field == field) for g in grades)
        per_field[field] = correct / n

    overall = sum(g.accuracy for g in grades) / n
    recall = sum(g.line_amount_recall for g in grades) / n
    return DatasetGrade(
        n_docs=n, overall_field_accuracy=overall, per_field_accuracy=per_field,
        mean_line_amount_recall=recall, grades=grades,
    )
