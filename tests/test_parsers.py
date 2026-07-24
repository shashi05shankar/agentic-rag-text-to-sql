"""Parser abstraction: registry open/closed + Excel/CSV -> UnifiedDocument."""
from __future__ import annotations

import pandas as pd
import pytest

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.documents.ingest import ingest_file
from rag_multi.ingestion.parsers import (
    CsvParser,
    DocumentSegment,
    ExcelParser,
    ParseContext,
    ParserRegistry,
    UnifiedDocument,
    UnsupportedFileTypeError,
    default_registry,
)


# --- registry: open for extension, closed for modification -----------------
def test_default_registry_supports_builtin_types() -> None:
    exts = default_registry().supported_extensions()
    assert {".pdf", ".png", ".jpg", ".jpeg", ".csv", ".xlsx"} <= exts


def test_registry_accepts_a_new_parser_without_modification() -> None:
    class DummyParser:
        name = "dummy"
        file_type = "dummy"
        extensions = (".dummy",)

        def parse(self, path, *, context) -> UnifiedDocument:
            return UnifiedDocument(
                file_type="dummy", segments=[DocumentSegment(ordinal=1, text="hello")])

    registry = ParserRegistry().register(DummyParser())
    assert ".dummy" in registry.supported_extensions()
    assert registry.get("x.dummy").file_type == "dummy"
    with pytest.raises(UnsupportedFileTypeError):
        registry.get("x.unknown")


# --- tabular parsers -------------------------------------------------------
def test_csv_parser_serializes_schema_and_data(tmp_path) -> None:
    csv = tmp_path / "sales.csv"
    pd.DataFrame({"Customer": ["Acme", "Globex", "Acme"],
                  "Amount": [1000, 50000, 7000]}).to_csv(csv, index=False)

    unified = CsvParser().parse(csv, context=ParseContext())
    assert unified.file_type == "csv"
    assert len(unified.segments) == 1
    text = unified.segments[0].text
    assert "Customer" in text and "Amount" in text and "Globex" in text
    assert unified.tables and unified.tables[0].n_rows == 3


def test_excel_parser_one_segment_per_sheet(tmp_path) -> None:
    xlsx = tmp_path / "book.xlsx"
    with pd.ExcelWriter(xlsx) as writer:
        pd.DataFrame({"A": [1, 2]}).to_excel(writer, sheet_name="Sales", index=False)
        pd.DataFrame({"B": [3]}).to_excel(writer, sheet_name="Costs", index=False)

    unified = ExcelParser().parse(xlsx, context=ParseContext())
    assert unified.file_type == "excel"
    assert {s.label for s in unified.segments} == {"Sales", "Costs"}
    assert unified.metadata["table_count"] == 2


def test_ingest_csv_end_to_end(tmp_path) -> None:
    csv = tmp_path / "sales.csv"
    pd.DataFrame({"Customer": ["Acme", "Globex"], "Amount": [1000, 50000]}).to_csv(csv, index=False)

    document, index = ingest_file(
        path=csv, filename="sales.csv", embeddings=DeterministicFakeEmbeddings())
    assert document.file_type == "csv"
    assert "Globex" in document.full_text
    assert document.chunk_count > 0
    assert index.count() == document.chunk_count
