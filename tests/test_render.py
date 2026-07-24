"""Rendering + full pipeline: artifacts exist, JSON round-trips, manifest is consistent."""
from __future__ import annotations

import json

from rag_multi.generation.models import load_document
from rag_multi.generation.pipeline import generate_dataset


def test_pipeline_writes_all_artifacts(tmp_path) -> None:
    manifest = generate_dataset(
        tmp_path, seed=3, statements=1, invoices=1, receipts=1, render=True, dpi=100
    )
    assert manifest.count == 3
    assert (tmp_path / "manifest.json").is_file()

    for entry in manifest.entries:
        gt = tmp_path / entry.ground_truth
        pdf = tmp_path / entry.pdf
        png = tmp_path / entry.png
        assert gt.is_file() and pdf.is_file() and png.is_file()
        assert pdf.stat().st_size > 0 and png.stat().st_size > 0
        # Ground truth reloads into a valid, reconciling document.
        doc = load_document(json.loads(gt.read_text(encoding="utf-8")))
        assert doc.doc_id == entry.doc_id


def test_pipeline_no_render_skips_images(tmp_path) -> None:
    manifest = generate_dataset(tmp_path, seed=3, statements=1, invoices=1, receipts=0, render=False)
    for entry in manifest.entries:
        assert (tmp_path / entry.ground_truth).is_file()
        assert entry.pdf is None and entry.png is None
