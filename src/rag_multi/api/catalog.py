"""
Purpose:        In-process catalog of the synthetic documents the API serves.
Responsibilities:
    - Load canonical documents (from a dataset manifest) keyed by doc_id.
    - Build a fresh in-memory warehouse loaded from those documents (per request),
      avoiding shared DuckDB connections across request threads.
Dependencies:   generation.models, ingestion.schema, warehouse.store.
Future extensions: back the catalog with the persistent warehouse; pagination.
"""
from __future__ import annotations

import json
from pathlib import Path

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.generation.models import Manifest, load_document
from rag_multi.ingestion.schema import CanonicalDocument, to_canonical
from rag_multi.warehouse.store import Warehouse

DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "synthetic"


class Catalog:
    """Loaded synthetic documents + a factory for a warehouse over them."""

    def __init__(self, documents: dict[str, CanonicalDocument]) -> None:
        self._documents = documents

    @classmethod
    def load(cls, data_dir: Path | None = None) -> "Catalog":
        data_dir = data_dir or DEFAULT_DATA_DIR
        manifest_path = data_dir / "manifest.json"
        documents: dict[str, CanonicalDocument] = {}
        if manifest_path.is_file():
            manifest = Manifest.model_validate_json(manifest_path.read_text("utf-8"))
            for entry in manifest.entries:
                doc = load_document(json.loads((data_dir / entry.ground_truth).read_text("utf-8")))
                documents[doc.doc_id] = to_canonical(doc)
        return cls(documents)

    def ids(self) -> list[str]:
        return sorted(self._documents)

    def all(self) -> list[CanonicalDocument]:
        return list(self._documents.values())

    def get(self, doc_id: str) -> CanonicalDocument | None:
        return self._documents.get(doc_id)

    def warehouse(self) -> Warehouse:
        """A fresh in-memory warehouse loaded with the catalog (per-request safe)."""
        wh = Warehouse.open(":memory:")
        wh.load_dataset(self._documents.values())
        return wh
