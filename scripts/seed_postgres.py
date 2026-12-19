"""Copy the DuckDB warehouse into PostgreSQL (the loader connects as the OWNER role; the
agent later connects as the read-only role created by docker/postgres/init.sql).

    python scripts/seed_postgres.py --dsn postgresql://rag_multi:rag_multi@localhost:5432/rag_multi
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb  # noqa: E402
import psycopg  # noqa: E402

from rag_multi.warehouse.store import default_warehouse_path  # noqa: E402

INIT_SQL = Path(__file__).resolve().parents[1] / "docker" / "postgres" / "init.sql"


def seed(dsn: str, warehouse: Path, *, apply_schema: bool = False) -> tuple[int, int]:
    src = duckdb.connect(str(warehouse), read_only=True)
    docs = src.execute("SELECT * FROM documents ORDER BY doc_id").fetchall()
    lines = src.execute("SELECT * FROM line_items ORDER BY doc_id, line_no").fetchall()
    src.close()
    with psycopg.connect(dsn, autocommit=False) as conn, conn.cursor() as cur:
        if apply_schema:
            cur.execute(INIT_SQL.read_text(encoding="utf-8"))
        cur.execute("TRUNCATE line_items, documents")
        cur.executemany("INSERT INTO documents VALUES (%s,%s,%s,%s,%s,%s)", docs)
        cur.executemany("INSERT INTO line_items VALUES (%s,%s,%s,%s,%s,%s)", lines)
    return len(docs), len(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=os.getenv("RAG_MULTI_PG_ADMIN_DSN"),
                    help="owner DSN (or env RAG_MULTI_PG_ADMIN_DSN)")
    ap.add_argument("--warehouse", type=Path, default=default_warehouse_path())
    ap.add_argument("--apply-schema", action="store_true",
                    help="also run docker/postgres/init.sql (for a server not started via compose)")
    a = ap.parse_args()
    if not a.dsn:
        ap.error("--dsn or RAG_MULTI_PG_ADMIN_DSN is required")
    d, l = seed(a.dsn, a.warehouse, apply_schema=a.apply_schema)
    print(f"seeded {d} documents, {l} line items")


if __name__ == "__main__":
    main()
