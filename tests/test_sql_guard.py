"""SQL guardrails: what may reach the database."""
from __future__ import annotations

import pytest

from rag_multi.enterprise.sql.guard import SqlGuard


@pytest.fixture
def guard() -> SqlGuard:
    return SqlGuard({"documents", "line_items"}, max_rows=100)


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM documents",
    "select d.doc_id, sum(l.amount) from documents d join line_items l on l.doc_id = d.doc_id group by 1",
    "WITH big AS (SELECT * FROM line_items WHERE amount > 10) SELECT COUNT(*) FROM big",
    "SELECT doc_id FROM documents UNION SELECT doc_id FROM line_items",
    "SELECT 'drop table x' AS note FROM documents",          # keyword inside a literal is harmless
])
def test_valid_selects_pass(guard, sql):
    r = guard.validate(sql)
    assert r.ok, r.violations


@pytest.mark.parametrize("sql,fragment", [
    ("DELETE FROM documents", "only SELECT"),
    ("UPDATE documents SET total = 0", "only SELECT"),
    ("INSERT INTO documents VALUES (1)", "only SELECT"),
    ("DROP TABLE documents", "only SELECT"),
    ("SELECT 1; DROP TABLE documents", "exactly one statement"),
    ("WITH x AS (DELETE FROM documents RETURNING *) SELECT * FROM x", "forbidden operation"),
    ("SELECT * FROM documents FOR UPDATE", "forbidden operation"),
    ("SELECT * INTO backup FROM documents", "forbidden operation"),
    ("SELECT * FROM users", "not allowed"),
    ("SELECT * FROM pg_catalog.pg_tables", "schema-qualified"),
    ("SELECT * FROM information_schema.tables", "schema-qualified"),
    ("SELECT pg_sleep(30)", "pg_sleep"),
    ("SELECT current_setting('server_version')", "current_setting"),
    ("SELECT * FROM generate_series(1, 100000000)", "not allowed"),
    ("SET statement_timeout = 0", "only SELECT"),
    ("", "empty"),
    ("SELEC FROM", "does not parse"),
])
def test_dangerous_or_invalid_sql_is_blocked(guard, sql, fragment):
    r = guard.validate(sql)
    assert not r.ok
    assert fragment in r.message()


def test_limit_injected_and_clamped(guard):
    assert "LIMIT 100" in guard.validate("SELECT * FROM documents").sql
    assert "LIMIT 100" in guard.validate("SELECT * FROM documents LIMIT 5000").sql
    assert "LIMIT 5" in guard.validate("SELECT * FROM documents LIMIT 5").sql


def test_cte_name_is_not_mistaken_for_a_table(guard):
    assert guard.validate("WITH t AS (SELECT 1 AS a) SELECT a FROM t").ok


def test_table_allowlist_is_case_insensitive(guard):
    assert guard.validate("SELECT * FROM DOCUMENTS").ok
