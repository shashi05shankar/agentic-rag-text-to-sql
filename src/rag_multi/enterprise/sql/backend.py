"""Database backends for the Text-to-SQL agent.

`PostgresBackend` is the production path. Defence in depth on top of the SqlGuard:
  1. connect as a role that only has SELECT on the allow-listed tables (docker/postgres/init.sql)
  2. open every connection with `default_transaction_read_only = on`
  3. cap run time with `statement_timeout`
`DuckDBBackend` implements the same interface over the dev warehouse (opened read-only) so
the agent can run and be tested without a server.
"""
from __future__ import annotations

import datetime as dt
import decimal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]] = field(default_factory=list)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r)) for r in self.rows]


class SqlBackend(Protocol):
    dialect: str

    def query(self, sql: str) -> QueryResult: ...
    def columns(self, table: str) -> list[tuple[str, str]]: ...
    def scalar(self, sql: str) -> Any: ...
    def close(self) -> None: ...


def jsonable(value: Any) -> Any:
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


class _BaseBackend:
    dialect = "postgres"

    def scalar(self, sql: str) -> Any:
        rows = self.query(sql).rows
        return rows[0][0] if rows else None


class DuckDBBackend(_BaseBackend):
    dialect = "duckdb"

    def __init__(self, path: str | Path, *, read_only: bool = True) -> None:
        import duckdb

        self._conn = duckdb.connect(str(path), read_only=read_only)

    def query(self, sql: str) -> QueryResult:
        cur = self._conn.execute(sql)
        return QueryResult([c[0] for c in cur.description], [tuple(r) for r in cur.fetchall()])

    def columns(self, table: str) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position", [table]).fetchall()
        return [(r[0], r[1]) for r in rows]

    def close(self) -> None:
        self._conn.close()


class PostgresBackend(_BaseBackend):
    dialect = "postgres"

    def __init__(self, dsn: str, *, statement_timeout_ms: int = 5000) -> None:
        import psycopg

        # `options` is applied by the server at connect time, before any query can run.
        self._conn = psycopg.connect(
            dsn, autocommit=True,
            options=f"-c default_transaction_read_only=on -c statement_timeout={statement_timeout_ms}",
        )

    def query(self, sql: str) -> QueryResult:
        with self._conn.cursor() as cur:
            cur.execute(sql)
            cols = [d.name for d in cur.description] if cur.description else []
            return QueryResult(cols, [tuple(r) for r in cur.fetchall()] if cols else [])

    def columns(self, table: str) -> list[tuple[str, str]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
                (table,))
            return [(r[0], r[1]) for r in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
