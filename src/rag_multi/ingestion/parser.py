"""
Purpose:        Pluggable text/layout parsing of document files (the RAG + cross-check source).
Responsibilities:
    - Define a `DocumentParser` protocol and select a backend by name.
    - `PyMuPDFParser` (default): fast, dependency-light text extraction from the PDF's
      text layer — ideal for the clean digital PDFs we generate.
    - `DoclingParser` (optional): layout-aware parsing for scanned/complex docs; lazily
      imports `docling` and raises a clear message if the extra isn't installed.
Dependencies:   pymupdf (default). docling (optional, `pip install -e ".[docling]"`).
Future extensions: table-structure extraction; image (PNG) OCR path via docling/rapidocr.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import fitz  # PyMuPDF


@runtime_checkable
class DocumentParser(Protocol):
    """Extracts plain text from a document file (PDF)."""

    name: str

    def parse_text(self, path: Path) -> str:  # pragma: no cover - protocol
        ...


class PyMuPDFParser:
    """Default backend: extract the embedded text layer, page by page."""

    name = "pymupdf"

    def parse_text(self, path: Path) -> str:
        parts: list[str] = []
        with fitz.open(path) as pdf:
            for page in pdf:
                parts.append(page.get_text("text"))
        return "\n".join(parts).strip()


class DoclingParser:
    """Optional layout-aware backend. Requires the `docling` extra."""

    name = "docling"

    def __init__(self) -> None:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "The docling backend requires the optional dependency. "
                'Install it with: pip install -e ".[docling]"'
            ) from exc
        self._converter = DocumentConverter()

    def parse_text(self, path: Path) -> str:  # pragma: no cover - heavy optional path
        result = self._converter.convert(str(path))
        return result.document.export_to_markdown()


_BACKENDS = {"pymupdf": PyMuPDFParser, "docling": DoclingParser}


def get_parser(name: str = "pymupdf") -> DocumentParser:
    """Return a parser backend by name (`pymupdf` default, `docling` optional)."""
    try:
        return _BACKENDS[name]()
    except KeyError:
        raise ValueError(f"unknown parser backend: {name!r} (choose from {list(_BACKENDS)})")
