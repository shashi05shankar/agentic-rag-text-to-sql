"""
Purpose:        Best-effort financial structured extraction for visual documents.
Responsibilities: Rasterize (PDF page 1) / normalize (image) to PNG and run the existing
    vision extractor; never fail parsing if structured extraction errors.
Dependencies:   ingestion.extractor (existing), generation.render (PDF->PNG), Pillow.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from rag_multi.core.logging import get_logger
from rag_multi.ingestion.extractor import extract_from_image
from rag_multi.ingestion.schema import ExtractedDocument

_LOG = get_logger(__name__)


def _to_png(path: Path, file_type: str, dst: Path) -> Path:
    if file_type == "pdf":
        from rag_multi.generation.render import rasterize

        return rasterize(path, dst)
    from PIL import Image

    Image.open(path).convert("RGB").save(dst, "PNG")
    return dst


def best_effort_structured(
    path: Path, file_type: str, extractor: Any | None
) -> ExtractedDocument | None:
    """Run the vision extractor; return None (and log) on any failure."""
    if extractor is None:
        return None
    try:
        with tempfile.TemporaryDirectory() as td:
            png = _to_png(path, file_type, Path(td) / "page1.png")
            return extract_from_image(png, extractor=extractor)
    except Exception as exc:  # noqa: BLE001 - structured extraction is optional
        _LOG.warning("structured extraction failed (%s); continuing with full text", exc)
        return None
