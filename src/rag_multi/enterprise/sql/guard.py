"""SQL guardrails: decide whether model-written SQL may reach the database.

Validation is AST-based (sqlglot), not keyword matching, so `SELECT 'drop'` is fine and
`WITH x AS (DELETE ...) SELECT` is not. This is defence layer 1 of 3; the others are a
read-only database role and a read-only transaction with a statement timeout (see backend.py).
The guard is not a substitute for those — it exists to fail fast with an error message the
repair loop can use.

Policy:
  * exactly one statement, and it must be a SELECT (CTEs / UNION allowed)
  * no DML/DDL/COMMAND anywhere in the tree (catches data-modifying CTEs)
  * only allow-listed tables; no schema-qualified names (blocks pg_catalog, information_schema)
  * no locking reads (FOR UPDATE) and no SELECT ... INTO
  * no dangerous functions (sleep, file/network access, settings, large objects, pg_* admin)
  * a LIMIT is always enforced (injected or clamped to `max_rows`)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t for t in (
        exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
        exp.Command, exp.Copy, exp.TruncateTable, exp.Grant, exp.Set, exp.Use,
        exp.Transaction, exp.Commit, exp.Rollback, exp.Pragma, exp.Into, exp.Lock,
        getattr(exp, "Attach", None), getattr(exp, "Detach", None),
    ) if t is not None
)

# Matched against the lower-cased function name.
_FORBIDDEN_FUNCTIONS_EXACT = {
    "sleep", "pg_sleep", "set_config", "current_setting", "dblink", "dblink_exec",
    "generate_series", "version", "current_user", "session_user", "current_database",
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_text", "glob",
    "query", "load_extension", "install",
}
_FORBIDDEN_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink", "read_", "copy_", "duckdb_")


@dataclass
class GuardResult:
    ok: bool
    sql: str | None = None                      # normalised SQL (with enforced LIMIT) when ok
    violations: list[str] = field(default_factory=list)

    def message(self) -> str:
        return "; ".join(self.violations)


class SqlGuard:
    def __init__(self, allowed_tables: set[str], *, max_rows: int = 200,
                 dialect: str = "postgres") -> None:
        self.allowed_tables = {t.lower() for t in allowed_tables}
        self.max_rows = max_rows
        self.dialect = dialect

    def validate(self, sql: str) -> GuardResult:
        sql = (sql or "").strip()
        if not sql:
            return GuardResult(False, violations=["empty query"])
        try:
            statements = [s for s in sqlglot.parse(sql, read=self.dialect) if s is not None]
        except SqlglotError as exc:
            return GuardResult(False, violations=[f"SQL does not parse: {str(exc).splitlines()[0]}"])
        if len(statements) != 1:
            return GuardResult(False, violations=[
                f"exactly one statement is allowed, got {len(statements)}"])
        tree = statements[0]

        violations: list[str] = []
        if not isinstance(tree, exp.Query):   # Select / Union / Subquery; not DML, DDL, SET, SHOW
            violations.append(f"only SELECT statements are allowed, got {type(tree).__name__}")

        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                violations.append(f"forbidden operation: {type(node).__name__.upper()}")
        # sqlglot represents FOR UPDATE / FOR SHARE as Lock inside Select args.
        if tree.args.get("locks"):
            violations.append("locking reads (FOR UPDATE/SHARE) are not allowed")

        cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            name = table.name.lower()
            if table.args.get("db") or table.args.get("catalog"):
                violations.append(f"schema-qualified table '{table.sql()}' is not allowed")
            elif name in cte_names:
                continue
            elif name not in self.allowed_tables:
                violations.append(
                    f"table '{table.name}' is not allowed (allowed: "
                    f"{', '.join(sorted(self.allowed_tables))})")
            if isinstance(table.this, exp.Func):
                violations.append(f"table function '{table.this.sql()}' is not allowed")

        for fn in tree.find_all(exp.Func):
            name = (fn.sql_name() if not isinstance(fn, exp.Anonymous) else fn.name).lower()
            if name in _FORBIDDEN_FUNCTIONS_EXACT or name.startswith(_FORBIDDEN_FUNCTION_PREFIXES):
                violations.append(f"function '{name}' is not allowed")

        if violations:
            return GuardResult(False, violations=sorted(set(violations)))
        return GuardResult(True, sql=self._enforce_limit(tree))

    def _enforce_limit(self, tree: exp.Expression) -> str:
        limit = tree.args.get("limit")
        current: int | None = None
        if limit is not None and isinstance(limit.expression, exp.Literal) and limit.expression.is_int:
            current = int(limit.expression.this)
        if current is None or current > self.max_rows:
            tree = tree.limit(self.max_rows)
        return tree.sql(dialect=self.dialect)
