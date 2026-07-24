"""Parser abstraction: registry open/closed + Excel/CSV -> UnifiedDocument."""
from __future__ import annotations

import pandas as pd
import pytest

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
    assert {".pdf", ".png", ".jpg", ".jpeg", ".csv", ".xlsx", ".docx", ".pptx"} <= exts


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

    document, chunks = ingest_file(path=csv, filename="sales.csv")
    assert document.file_type == "csv"
    assert "Globex" in document.full_text
    assert document.chunk_count > 0
    assert len(chunks) == document.chunk_count


def test_parser_exposes_both_representations(tmp_path) -> None:
    # The architectural guarantee: markdown (RAG) AND structured records (computation).
    df = pd.DataFrame({"Customer": ["Acme", "Globex"], "Amount": [1000, 50000]})
    csv = tmp_path / "sales.csv"
    df.to_csv(csv, index=False)

    unified = CsvParser().parse(csv, context=ParseContext())
    table = unified.tables[0]
    # Human-readable form.
    assert "Customer" in table.markdown
    # Structured form — a DataFrame equivalent, reconstructible for DuckDB/pandas/SQL.
    assert [c.name for c in table.columns] == ["Customer", "Amount"]
    assert table.records == [{"Customer": "Acme", "Amount": 1000},
                             {"Customer": "Globex", "Amount": 50000}]
    rebuilt = table.to_dataframe()
    assert list(rebuilt.columns) == ["Customer", "Amount"]
    assert rebuilt["Amount"].sum() == 51000       # computation works on the reconstructed frame


def test_structured_tables_survive_ingestion(tmp_path) -> None:
    csv = tmp_path / "sales.csv"
    pd.DataFrame({"Customer": ["Acme", "Globex"], "Amount": [1000, 50000]}).to_csv(csv, index=False)

    document, _ = ingest_file(path=csv, filename="sales.csv")
    # The structured representation remains available internally on the stored document.
    assert document.tables and document.tables[0].n_rows == 2
    assert document.tables[0].to_dataframe()["Amount"].max() == 50000


# --- Word / PowerPoint parsers (Phase 4) -----------------------------------
def _make_docx(path) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading("Quarterly Report", level=1)
    doc.add_paragraph("Revenue grew strongly this quarter.")
    doc.add_heading("Sales", level=2)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Customer", "Amount"
    table.cell(1, 0).text, table.cell(1, 1).text = "Acme", "1000"
    doc.save(str(path))


def _make_pptx(path) -> None:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Market Overview"
    slide.placeholders[1].text = "Key growth in the APAC region."
    slide.notes_slide.notes_text_frame.text = "Emphasize APAC numbers."
    prs.save(str(path))


def test_word_parser_sections_and_structured_table(tmp_path) -> None:
    from rag_multi.ingestion.parsers import WordParser

    docx = tmp_path / "report.docx"
    _make_docx(docx)
    unified = WordParser().parse(docx, context=ParseContext())

    assert unified.file_type == "word"
    full = unified.full_text
    assert "Quarterly Report" in full and "Revenue grew" in full
    assert "Customer" in full and "Acme" in full            # table serialized (RAG)
    assert unified.tables and unified.tables[0].records[0]["Customer"] == "Acme"  # structured


def test_pptx_parser_slide_text_and_notes(tmp_path) -> None:
    from rag_multi.ingestion.parsers import PptxParser

    pptx = tmp_path / "deck.pptx"
    _make_pptx(pptx)
    unified = PptxParser().parse(pptx, context=ParseContext())

    assert unified.file_type == "powerpoint"
    assert len(unified.segments) == 1
    seg = unified.segments[0]
    assert seg.kind == "slide"
    assert "Market Overview" in seg.text and "APAC" in seg.text
    assert "Speaker notes" in seg.text and "Emphasize APAC" in seg.text


def test_ingest_docx_end_to_end(tmp_path) -> None:
    docx = tmp_path / "report.docx"
    _make_docx(docx)
    document, chunks = ingest_file(path=docx, filename="report.docx")
    assert document.file_type == "word"
    assert "Quarterly Report" in document.full_text
    assert document.chunk_count > 0 and len(chunks) == document.chunk_count


def test_ingest_every_offline_type(tmp_path) -> None:
    """Comprehensive sweep: each offline-parseable type ingests into chunks + a doc."""
    csv = tmp_path / "a.csv"
    pd.DataFrame({"X": [1, 2]}).to_csv(csv, index=False)
    xlsx = tmp_path / "b.xlsx"
    pd.DataFrame({"Y": [3, 4]}).to_excel(xlsx, index=False)
    docx = tmp_path / "c.docx"
    _make_docx(docx)
    pptx = tmp_path / "d.pptx"
    _make_pptx(pptx)

    expected = {"a.csv": "csv", "b.xlsx": "excel", "c.docx": "word", "d.pptx": "powerpoint"}
    for path in (csv, xlsx, docx, pptx):
        document, chunks = ingest_file(path=path, filename=path.name)
        assert document.file_type == expected[path.name]
        assert document.chunk_count > 0
        assert len(chunks) == document.chunk_count
        assert all(c.doc_id == document.doc_id for c in chunks)
