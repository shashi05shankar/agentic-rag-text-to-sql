"""
Purpose:        Run vision extraction over a dataset and grade it (field-extraction accuracy).
Responsibilities: Glue `extract_from_image` -> `grade_dataset` over (canonical, png) pairs.
Dependencies:   ingestion.extractor, ingestion.grading, ingestion.schema.
Future extensions: per-doc-type breakdown; confusion of doc_type; latency capture.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.extractor import extract_from_image
from rag_multi.ingestion.grading import DatasetGrade, grade_dataset
from rag_multi.ingestion.schema import CanonicalDocument

_LOG = get_logger(__name__)


def evaluate_extraction(
    pairs: list[tuple[CanonicalDocument, Path]],
    *,
    extractor: Any | None = None,
) -> DatasetGrade:
    """Extract each (canonical, png) pair and grade against ground truth."""
    graded: list[tuple[CanonicalDocument, Any]] = []
    for canonical, png in pairs:
        extracted = extract_from_image(png, extractor=extractor)
        graded.append((canonical, extracted))
        _LOG.debug("extracted %s", canonical.doc_id)
    return grade_dataset(graded)
