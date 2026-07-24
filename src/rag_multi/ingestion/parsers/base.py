"""
Purpose:        The extensible parser abstraction — one UnifiedDocument for every file type.
Responsibilities:
    - Define `UnifiedDocument` (+ `DocumentSegment`, `DocumentTable`): the single
      representation ALL parsers produce, consumed by the unchanged
      chunk -> embed -> retrieve -> memory -> generate pipeline.
    - Define the `DocumentParser` protocol and a `ParserRegistry` that maps file
      extensions to parsers.
Dependencies:   pydantic; ingestion.schema (ExtractedDocument, for the optional
    vision-only structured field).
Future extensions: Word/PowerPoint/Audio/Video parsers register with no change here
    (open for extension, closed for modification).

A segment generalizes "page": PDF pages, spreadsheet sheets, and (later) slides all map
to segments with an ordinal + label, so downstream chunking/citation is type-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

# DocumentTable/TableColumn live with the other stored models (and carry the structured
# records + to_dataframe()); re-exported here so parsers import them from one place.
from rag_multi.ingestion.document import DocumentTable, TableColumn
from rag_multi.ingestion.schema import ExtractedDocument


class UnsupportedFileTypeError(ValueError):
    """Raised when no registered parser handles a file's extension."""


class DocumentSegment(BaseModel):
    """A unit of document content (a page, sheet, slide, or section)."""

    ordinal: int                     # 1-based
    text: str                        # includes a locator header line for citations
    kind: str = "page"               # page | sheet | slide | section
    label: str | None = None         # e.g. a sheet name


class UnifiedDocument(BaseModel):
    """The canonical parser output. Every file type produces exactly this."""

    file_type: str
    segments: list[DocumentSegment]
    tables: list[DocumentTable] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    structured: ExtractedDocument | None = None   # vision-only financial extraction

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.segments).strip()

    def page_texts(self) -> list[str]:
        """Per-segment text — the input the existing chunker expects."""
        return [s.text for s in self.segments]


def table_from_dataframe(name: str, df: Any, *, max_rows: int = 300) -> DocumentTable:
    """Build a DocumentTable with BOTH markdown (RAG) and structured records (computation).

    Shared by every parser that emits tables (tabular, Word, PowerPoint) so the dual
    representation is produced identically everywhere.
    """
    return DocumentTable(
        name=name,
        markdown=df.head(max_rows).to_markdown(index=False),
        columns=[TableColumn(name=str(c), dtype=str(df[c].dtype)) for c in df.columns],
        records=df.to_dict(orient="records"),
        n_rows=len(df),
        n_cols=len(df.columns),
    )


@dataclass
class ParseContext:
    """Optional dependencies a parser may use (kept out of the parser's constructor so
    the registry can hold stateless, reusable parser instances)."""

    vision_model: Any | None = None   # for image / scanned-PDF transcription
    extractor: Any | None = None      # structured-output vision model (financial fields)


@runtime_checkable
class DocumentParser(Protocol):
    """Contract every parser implements."""

    name: str
    file_type: str
    extensions: tuple[str, ...]

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:  # pragma: no cover
        ...


class ParserRegistry:
    """Maps file extensions to parsers. New types register without modifying callers."""

    def __init__(self) -> None:
        self._by_ext: dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser) -> "ParserRegistry":
        for ext in parser.extensions:
            self._by_ext[ext.lower()] = parser
        return self

    def get(self, filename: str) -> DocumentParser:
        ext = Path(filename).suffix.lower()
        parser = self._by_ext.get(ext)
        if parser is None:
            raise UnsupportedFileTypeError(
                f"Unsupported file type: {ext!r}. Supported: {sorted(self._by_ext)}")
        return parser

    def supported_extensions(self) -> set[str]:
        return set(self._by_ext)
