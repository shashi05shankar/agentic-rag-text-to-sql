"""
Purpose:        Build the warehouse from ground truth, then (if a key is present) run
                vision extraction over the dataset and grade it.
Usage:
    python scripts/extract.py                      # load warehouse; extract if GROQ_API_KEY set
    python scripts/extract.py --no-extract         # warehouse only (offline)
    python scripts/extract.py --data data/synthetic --limit 5
Dependencies:   generation.models, ingestion.*, warehouse.*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.core.logging import get_logger
from rag_multi.core.vision import vision_available
from rag_multi.generation.models import Manifest, load_document
from rag_multi.ingestion.extractor import build_extractor, extract_from_image
from rag_multi.ingestion.grading import grade_dataset
from rag_multi.ingestion.schema import CanonicalDocument, to_canonical
from rag_multi.warehouse.store import Warehouse

_LOG = get_logger("extract")


def _load_canonicals(data_dir: Path) -> tuple[Manifest, list[tuple[CanonicalDocument, Path | None]]]:
    manifest = Manifest.model_validate_json((data_dir / "manifest.json").read_text("utf-8"))
    out: list[tuple[CanonicalDocument, Path | None]] = []
    for entry in manifest.entries:
        doc = load_document(json.loads((data_dir / entry.ground_truth).read_text("utf-8")))
        png = (data_dir / entry.png) if entry.png else None
        out.append((to_canonical(doc), png))
    return manifest, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Load warehouse + grade vision extraction.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--warehouse", type=Path, default=None)
    parser.add_argument("--report", type=Path,
                        default=PROJECT_ROOT / "data" / "reports" / "extraction_grade.json")
    parser.add_argument("--limit", type=int, default=None, help="Grade only the first N docs.")
    parser.add_argument("--no-extract", action="store_true", help="Load warehouse only.")
    args = parser.parse_args()

    manifest, canonicals = _load_canonicals(args.data)

    # 1) Warehouse is always built from ground truth (deterministic, offline).
    with Warehouse.open(args.warehouse) as wh:
        wh.load_dataset(c for c, _ in canonicals)
        _LOG.info("Warehouse loaded: %d documents", wh.count())

    # 2) Vision extraction + grading (needs a key).
    if args.no_extract:
        _LOG.info("Extraction skipped (--no-extract).")
        return
    if not vision_available():
        _LOG.warning("GOOGLE_API_KEY not set — skipping vision extraction. "
                     "Set it in .env to produce the field-extraction accuracy metric.")
        return

    extractor = build_extractor()
    pairs = []
    subset = canonicals[: args.limit] if args.limit else canonicals
    for canonical, png in subset:
        if png is None:
            continue
        _LOG.info("Extracting %s ...", canonical.doc_id)
        extracted = extract_from_image(png, extractor=extractor)
        pairs.append((canonical, extracted))

    grade = grade_dataset(pairs)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(grade.model_dump_json(indent=2), encoding="utf-8")
    _LOG.info(
        "Field-extraction accuracy: %.1f%% (n=%d) | per-field=%s | line-amount recall=%.1f%%",
        100 * grade.overall_field_accuracy, grade.n_docs,
        {k: round(v, 3) for k, v in grade.per_field_accuracy.items()},
        100 * grade.mean_line_amount_recall,
    )
    _LOG.info("Report: %s", args.report)


if __name__ == "__main__":
    main()
