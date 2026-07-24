"""
Purpose:        DuckDB-backed warehouse of canonical document + line-item records.
Responsibilities:
    - Own the schema (documents, line_items) and idempotent loading.
    - Provide the queries the agent needs in Phase 4 (charges by vendor, totals, history).
Dependencies:   duckdb; ingestion.schema (CanonicalDocument).
Future extensions: swap the connection for Postgres in prod (same SQL); indexes;
    a `transactions` view joining documents+line_items with derived charge kinds.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import duckdb

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.ingestion.schema import CanonicalDocument

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id         VARCHAR PRIMARY KEY,
    doc_type       VARCHAR NOT NULL,
    primary_entity VARCHAR NOT NULL,
    document_date  DATE    NOT NULL,
    total          DECIMAL(12, 2) NOT NULL,
    currency       VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS line_items (
    doc_id       VARCHAR NOT NULL,
    line_no      INTEGER NOT NULL,
    vendor       VARCHAR,
    description  VARCHAR NOT NULL,
    amount       DECIMAL(12, 2) NOT NULL,
    line_date    DATE,
    PRIMARY KEY (doc_id, line_no)
);
"""


def default_warehouse_path() -> Path:
    return PROJECT_ROOT / "data" / "warehouse" / "rag_multi.duckdb"


def connect(path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection. `None` -> the default file; `:memory:` for tests."""
    if path is None:
        path = default_warehouse_path()
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        path = str(path)
    return duckdb.connect(path)


def _rows_to_dicts(cursor: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    cols = [c[0] for c in cursor.description]
    return [dict(zip(cols, row)) for row in cursor.fetchall()]


class Warehouse:
    """Thin repository over a DuckDB connection."""

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self.conn = conn

    @classmethod
    def open(cls, path: str | Path | None = None) -> "Warehouse":
        wh = cls(connect(path))
        wh.init_schema()
        return wh

    def init_schema(self) -> None:
        self.conn.execute(_SCHEMA)

    # -- loading ----------------------------------------------------------- #
    def load_document(self, doc: CanonicalDocument) -> None:
        """Insert/replace one document and its line items (idempotent by doc_id)."""
        self.conn.execute("DELETE FROM line_items WHERE doc_id = ?", [doc.doc_id])
        self.conn.execute("DELETE FROM documents WHERE doc_id = ?", [doc.doc_id])
        self.conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            [doc.doc_id, doc.doc_type, doc.primary_entity, doc.document_date,
             doc.total, doc.currency],
        )
        for i, line in enumerate(doc.lines, start=1):
            self.conn.execute(
                "INSERT INTO line_items VALUES (?, ?, ?, ?, ?, ?)",
                [doc.doc_id, i, line.vendor, line.description, line.amount, line.line_date],
            )

    def load_dataset(self, docs: Iterable[CanonicalDocument]) -> int:
        count = 0
        for doc in docs:
            self.load_document(doc)
            count += 1
        return count

    # -- queries (used by the Phase 4 agent tools) ------------------------- #
    def documents(self) -> list[dict[str, Any]]:
        return _rows_to_dicts(self.conn.execute(
            "SELECT doc_id, doc_type, primary_entity, document_date, total, currency "
            "FROM documents ORDER BY document_date, doc_id"
        ))

    def charges_for_vendor(self, vendor: str) -> list[dict[str, Any]]:
        return _rows_to_dicts(self.conn.execute(
            "SELECT doc_id, line_date, description, amount FROM line_items "
            "WHERE lower(vendor) = lower(?) ORDER BY line_date",
            [vendor],
        ))

    def vendor_totals(self) -> list[dict[str, Any]]:
        return _rows_to_dicts(self.conn.execute(
            "SELECT vendor, count(*) AS n, sum(amount) AS total FROM line_items "
            "WHERE vendor IS NOT NULL GROUP BY vendor ORDER BY total DESC"
        ))

    def count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM documents").fetchone()[0]

    # -- lifecycle --------------------------------------------------------- #
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Warehouse":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
