"""
Purpose:        PowerPoint (.pptx) parser -> UnifiedDocument (one segment per slide).
Responsibilities:
    - Extract each slide's title, body text, tables (markdown + structured), and speaker
      notes. Segments are per-slide so "explain slide 5" and citations map naturally.
Dependencies:   python-pptx, pandas; parsers.base.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation

from rag_multi.ingestion.parsers.base import (
    DocumentSegment,
    DocumentTable,
    ParseContext,
    UnifiedDocument,
    table_from_dataframe,
)


def _table_to_df(graphic_table) -> pd.DataFrame:
    rows = [[cell.text.strip() for cell in row.cells] for row in graphic_table.rows]
    if not rows:
        return pd.DataFrame()
    header, *data = rows
    return pd.DataFrame(data, columns=header)


class PptxParser:
    name = "powerpoint"
    file_type = "powerpoint"
    extensions = (".pptx",)

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        prs = Presentation(str(path))
        segments: list[DocumentSegment] = []
        tables: list[DocumentTable] = []

        for i, slide in enumerate(prs.slides, start=1):
            title_shape = slide.shapes.title if slide.shapes.title is not None else None
            title = title_shape.text.strip() if title_shape and title_shape.has_text_frame else None

            lines: list[str] = []
            for shape in slide.shapes:
                if shape is title_shape:
                    continue
                if shape.has_table:
                    df = _table_to_df(shape.table)
                    if not df.empty:
                        table = table_from_dataframe(f"Slide {i} table", df)
                        tables.append(table)
                        lines.append(table.markdown)
                elif shape.has_text_frame and shape.text_frame.text.strip():
                    lines.append(shape.text_frame.text.strip())

            header = f"[Slide {i}" + (f": {title}" if title else "") + "]"
            text = "\n".join([header, *lines])
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    text += f"\n\nSpeaker notes:\n{notes}"
            segments.append(DocumentSegment(ordinal=i, text=text, kind="slide", label=title))

        return UnifiedDocument(
            file_type=self.file_type, segments=segments, tables=tables,
            metadata={"slides": len(segments), "tables": len(tables)},
        )
