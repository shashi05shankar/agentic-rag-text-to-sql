"""Schema-aware context for Text-to-SQL.

The prompt gets tables, typed columns, keys, human descriptions and — crucially — the
distinct values of low-cardinality text columns (e.g. doc_type, currency). Without those the
model guesses literals like 'Invoice' vs 'invoice', which is the most common cause of a
query that runs but returns nothing.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Business meaning the column names alone don't carry. Kept in code, next to the schema it
# documents, so a column added without a description is easy to spot.
TABLE_DESCRIPTIONS: dict[str, str] = {
    "documents": "One row per ingested financial document (invoice, receipt or statement).",
    "line_items": "One row per charge/line on a document; joins to documents on doc_id.",
}
COLUMN_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("documents", "doc_id"): "unique document id, e.g. 'inv-0045'",
    ("documents", "doc_type"): "kind of document",
    ("documents", "primary_entity"): "the merchant / vendor / account holder the document is about",
    ("documents", "document_date"): "date printed on the document",
    ("documents", "total"): "document total in `currency`",
    ("documents", "currency"): "ISO-ish currency code",
    ("line_items", "doc_id"): "foreign key to documents.doc_id",
    ("line_items", "line_no"): "1-based position of the line on the document",
    ("line_items", "vendor"): "vendor for this line, may be NULL",
    ("line_items", "description"): "free-text description of the charge",
    ("line_items", "amount"): "charge amount in the document's currency",
    ("line_items", "line_date"): "date of this charge, may be NULL",
}
_ENUM_MAX_DISTINCT = 12


class Column(BaseModel):
    name: str
    type: str
    description: str = ""
    values: list[str] = Field(default_factory=list)   # distinct values for low-cardinality text columns


class Table(BaseModel):
    name: str
    description: str = ""
    columns: list[Column]
    row_count: int = 0


class SchemaCatalog(BaseModel):
    tables: list[Table]

    @property
    def table_names(self) -> set[str]:
        return {t.name for t in self.tables}

    def render(self) -> str:
        out: list[str] = []
        for t in self.tables:
            out.append(f"TABLE {t.name} ({t.row_count} rows) -- {t.description}")
            for c in t.columns:
                line = f"  {c.name} {c.type}"
                if c.description:
                    line += f"  -- {c.description}"
                if c.values:
                    line += "  | values: " + ", ".join(repr(v) for v in c.values)
                out.append(line)
        out.append("FOREIGN KEY line_items.doc_id -> documents.doc_id")
        return "\n".join(out)


def introspect(backend: Any, tables: list[str]) -> SchemaCatalog:
    """Build the catalog by reading the live database through `backend` (any SqlBackend)."""
    built: list[Table] = []
    for name in tables:
        cols = backend.columns(name)
        count = backend.scalar(f"SELECT COUNT(*) FROM {name}")
        columns: list[Column] = []
        for col, typ in cols:
            values: list[str] = []
            if typ.lower() in {"text", "character varying", "varchar", "string"}:
                distinct = backend.query(
                    f"SELECT DISTINCT {col} FROM {name} WHERE {col} IS NOT NULL "
                    f"ORDER BY 1 LIMIT {_ENUM_MAX_DISTINCT + 1}").rows
                if len(distinct) <= _ENUM_MAX_DISTINCT and col not in {"doc_id", "description"}:
                    values = [str(r[0]) for r in distinct]
            columns.append(Column(name=col, type=typ,
                                  description=COLUMN_DESCRIPTIONS.get((name, col), ""),
                                  values=values))
        built.append(Table(name=name, description=TABLE_DESCRIPTIONS.get(name, ""),
                           columns=columns, row_count=int(count or 0)))
    return SchemaCatalog(tables=built)
