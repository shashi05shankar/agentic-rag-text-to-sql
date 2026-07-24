"""
Purpose:        Excel (.xlsx) and CSV parsers -> UnifiedDocument (tables as text + schema + stats).
Responsibilities:
    - Load sheets/dataframes with pandas; serialize each into a retrievable text segment
      (locator header + column schema + numeric summary stats + the table itself).
    - Record DocumentTable metadata (name, size, markdown).
Dependencies:   pandas, openpyxl (xlsx), tabulate (markdown tables).
Future extensions: a computed-query tool (SQL/pandas) for precise aggregation over large
    tables — this parser makes tables *readable*; exact large-scale analytics is later work.

Note: rows beyond `_MAX_ROWS` per table are truncated in the text (schema + stats still
cover the whole table), so retrieval-based analytics is exact for small/medium tables and
approximate for very large ones.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from rag_multi.ingestion.parsers.base import (
    DocumentSegment,
    DocumentTable,
    ParseContext,
    UnifiedDocument,
)

_MAX_ROWS = 300


def _table_text(name: str, df: pd.DataFrame, *, kind_label: str) -> str:
    parts = [f"[{kind_label}: {name}]"]
    parts.append("Columns: " + ", ".join(f"{c} ({df[c].dtype})" for c in df.columns))
    parts.append(f"Row count: {len(df)}")

    numeric = df.select_dtypes("number")
    if not numeric.empty:
        parts.append("Summary statistics:\n" + numeric.describe().round(2).to_markdown())

    shown = df.head(_MAX_ROWS)
    heading = "Data:" if len(df) <= _MAX_ROWS else f"Data (first {_MAX_ROWS} of {len(df)} rows):"
    parts.append(heading + "\n" + shown.to_markdown(index=False))
    return "\n\n".join(parts)


def _unified_from_frames(
    frames: dict[str, pd.DataFrame], *, file_type: str, kind: str, kind_label: str
) -> UnifiedDocument:
    segments: list[DocumentSegment] = []
    tables: list[DocumentTable] = []
    for ordinal, (name, df) in enumerate(frames.items(), start=1):
        segments.append(DocumentSegment(
            ordinal=ordinal, text=_table_text(name, df, kind_label=kind_label),
            kind=kind, label=name,
        ))
        tables.append(DocumentTable(
            name=name, markdown=df.head(_MAX_ROWS).to_markdown(index=False),
            n_rows=len(df), n_cols=len(df.columns),
        ))
    return UnifiedDocument(
        file_type=file_type, segments=segments, tables=tables,
        metadata={"table_count": len(frames),
                  "total_rows": int(sum(len(df) for df in frames.values()))},
    )


class CsvParser:
    name = "csv"
    file_type = "csv"
    extensions = (".csv",)

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        df = pd.read_csv(path)
        return _unified_from_frames(
            {path.stem: df}, file_type=self.file_type, kind="table", kind_label="CSV")


class ExcelParser:
    name = "excel"
    file_type = "excel"
    extensions = (".xlsx",)

    def parse(self, path: Path, *, context: ParseContext) -> UnifiedDocument:
        frames = pd.read_excel(path, sheet_name=None)  # dict[sheet_name -> DataFrame]
        return _unified_from_frames(
            frames, file_type=self.file_type, kind="sheet", kind_label="Sheet")
