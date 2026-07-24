"""
Purpose:        Orchestrate a full synthetic-dataset build.
Responsibilities:
    - Generate records, write ground-truth JSON, render PDF + PNG per document.
    - Emit a manifest.json indexing every artifact (paths relative to the data dir).
Dependencies:   generator, render, models, persona.
Future extensions: parallel rendering; train/eval split; dataset versioning.
"""
from __future__ import annotations

from pathlib import Path

from rag_multi.core.logging import get_logger
from rag_multi.generation.generator import generate_records
from rag_multi.generation.models import (
    CreditCardStatement,
    Document,
    Manifest,
    ManifestEntry,
)
from rag_multi.generation.persona import Persona, load_persona
from rag_multi.generation.render import (
    render_pdf,
    rasterize,
    write_ground_truth,
)

_LOG = get_logger(__name__)

GROUND_TRUTH_DIR = "ground_truth"
PDF_DIR = "pdf"
PNG_DIR = "png"


def _entry_meta(doc: Document) -> tuple[str | None, object | None]:
    """Return (vendor, total) surfaced into the manifest for quick filtering."""
    if isinstance(doc, CreditCardStatement):
        return None, doc.new_balance
    return doc.vendor, doc.total  # Invoice | Receipt


def generate_dataset(
    out_dir: Path,
    *,
    persona: Persona | None = None,
    seed: int = 42,
    statements: int = 3,
    invoices: int = 4,
    receipts: int = 5,
    render: bool = True,
    dpi: int = 150,
) -> Manifest:
    """Build the dataset under `out_dir` and return its manifest.

    `render=False` writes only ground-truth JSON (fast path for tests / dry runs).
    """
    persona = persona or load_persona()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = generate_records(
        persona, seed=seed, statements=statements, invoices=invoices, receipts=receipts
    )
    entries: list[ManifestEntry] = []

    for doc in docs:
        gt_rel = f"{GROUND_TRUTH_DIR}/{doc.doc_id}.json"
        write_ground_truth(doc, out_dir / gt_rel)
        pdf_rel = png_rel = None
        if render:
            pdf_rel = f"{PDF_DIR}/{doc.doc_id}.pdf"
            png_rel = f"{PNG_DIR}/{doc.doc_id}.png"
            render_pdf(doc, out_dir / pdf_rel)
            rasterize(out_dir / pdf_rel, out_dir / png_rel, dpi=dpi)

        vendor, total = _entry_meta(doc)
        entries.append(ManifestEntry(
            doc_id=doc.doc_id, doc_type=doc.doc_type, vendor=vendor, total=total,
            ground_truth=gt_rel, pdf=pdf_rel, png=png_rel,
        ))

    manifest = Manifest(seed=seed, count=len(entries), entries=entries)
    (out_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    _LOG.info(
        "Generated %d documents (%d rendered) under %s",
        manifest.count, len(entries) if render else 0, out_dir,
    )
    return manifest
