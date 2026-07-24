"""
Purpose:        Word (.docx) parser -> UnifiedDocument (headings/paragraphs/tables).
Responsibilities:
    - Read the body in reading order (paragraphs + tables interleaved).
    - Split into sections at headings; render tables as markdown AND preserve them as
      structured DocumentTables (dual representation guarantee).
Dependencies:   python-docx, pandas; parsers.base.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd
from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph

from rag_multi.ingestion.parsers.base import (
    DocumentSegment,
    DocumentTable,
    ParseContext,
    UnifiedDocument,
    table_from_dataframe,
)


def _iter_blocks(document: DocxDocument) -> Iterator[object]:
    """Yield Paragraph and Table objects in document reading order."""
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield DocxTable(child, document)


def _table_to_df(table: DocxTable) -> pd.DataFrame:
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        return pd.DataFrame()
    header, *data = rows
    return pd.DataFrame(data, columns=header)


class WordParser:
    name = "word"
    file_type = "word"
    extensions = (".docx",)

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        document = DocxDocument(str(path))
        segments: list[DocumentSegment] = []
        tables: list[DocumentTable] = []
        lines: list[str] = []
        label: str | None = None

        def flush() -> None:
            nonlocal lines, label
            body = "\n".join(x for x in lines if x).strip()
            if not (body or label):
                lines = []
                return
            text = (f"## {label}\n{body}" if label else body).strip()
            segments.append(DocumentSegment(
                ordinal=len(segments) + 1, text=text, kind="section", label=label))
            lines = []

        for block in _iter_blocks(document):
            if isinstance(block, Paragraph):
                style = (block.style.name or "") if block.style else ""
                if style.startswith("Heading") and block.text.strip():
                    flush()
                    label = block.text.strip()
                elif block.text.strip():
                    lines.append(block.text.strip())
            else:  # DocxTable
                df = _table_to_df(block)
                if not df.empty:
                    table = table_from_dataframe(f"Table {len(tables) + 1}", df)
                    tables.append(table)
                    lines.append(table.markdown)
        flush()

        if not segments:  # no headings and no content captured -> whole doc as one segment
            full = "\n".join(p.text for p in document.paragraphs if p.text.strip())
            segments = [DocumentSegment(ordinal=1, text=full, kind="section")]

        return UnifiedDocument(
            file_type=self.file_type, segments=segments, tables=tables,
            metadata={"sections": len(segments), "tables": len(tables)},
        )
