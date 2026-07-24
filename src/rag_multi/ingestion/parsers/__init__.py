"""
Extensible document-parser layer (Phase 3).

Every file type is parsed into the same `UnifiedDocument`. The default registry wires the
built-in parsers; adding a new type (Word, PowerPoint, audio, video) is a matter of writing
a parser class and registering it here — no change to the pipeline or existing parsers
(open for extension, closed for modification).
"""
from __future__ import annotations

from functools import lru_cache

from rag_multi.ingestion.parsers.base import (
    DocumentParser,
    DocumentSegment,
    DocumentTable,
    ParseContext,
    ParserRegistry,
    UnifiedDocument,
    UnsupportedFileTypeError,
)
from rag_multi.ingestion.parsers.image import ImageParser
from rag_multi.ingestion.parsers.pdf import PdfParser
from rag_multi.ingestion.parsers.pptx import PptxParser
from rag_multi.ingestion.parsers.tabular import CsvParser, ExcelParser
from rag_multi.ingestion.parsers.word import WordParser

__all__ = [
    "DocumentParser", "DocumentSegment", "DocumentTable", "ParseContext",
    "ParserRegistry", "UnifiedDocument", "UnsupportedFileTypeError",
    "PdfParser", "ImageParser", "CsvParser", "ExcelParser", "WordParser", "PptxParser",
    "default_registry",
]


@lru_cache(maxsize=1)
def default_registry() -> ParserRegistry:
    """The process-wide registry of built-in parsers."""
    registry = ParserRegistry()
    registry.register(PdfParser())
    registry.register(ImageParser())
    registry.register(ExcelParser())
    registry.register(CsvParser())
    registry.register(WordParser())
    registry.register(PptxParser())
    return registry
