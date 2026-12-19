"""Schema-aware Text-to-SQL agent with validation and error recovery.

Graph:  generate -> validate -> execute -> summarize
                 ^        |          |
                 +-- repair loop (guard violation or DB error), bounded by max_attempts

Every attempt is recorded (SQL, stage, error) so callers and the eval harness can see what
the guard blocked and how often recovery worked rather than only the final answer.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from rag_multi.enterprise.sql.backend import SqlBackend, jsonable
from rag_multi.enterprise.sql.guard import SqlGuard
from rag_multi.enterprise.sql.schema import SchemaCatalog

_GEN_SYSTEM = """You translate questions about a financial-documents database into ONE read-only \
SQL query ({dialect} dialect).

Schema:
{schema}

Rules:
- Output only the SQL inside a ```sql fenced block. No explanation.
- A single SELECT statement. Never modify data or schema.
- Use only the tables and columns above. Use the listed enumerated values exactly as written.
- Use table aliases and qualify columns when joining.
- Return only the columns needed to answer. For "how many" use COUNT; for totals use SUM.
- Text comparisons on free-text columns (description, primary_entity, vendor): use ILIKE with %wildcards%.
- If the question cannot be answered from this schema, output exactly: ```sql\nSELECT 'UNANSWERABLE' AS status\n```"""

_REPAIR_TEMPLATE = """Your previous query failed.

Query:
{sql}

Problem ({stage}): {error}

Write a corrected query that fixes this problem. Same rules; output only the ```sql block."""

_ANSWER_SYSTEM = """Answer the user's question using ONLY the SQL result below. State exact values \
from the result; do not add facts, do not estimate, and say so plainly if the result is empty. \
Be concise.

SQL: {sql}
Columns: {columns}
Rows ({n}{truncated}):
{rows}"""

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)
_PREVIEW_ROWS = 50


def extract_sql(text: str) -> str:
    """Pull SQL out of a model reply: fenced block if present, else the raw text."""
    if not isinstance(text, str):
        text = str(text)
    m = _FENCE.search(text)
    sql = (m.group(1) if m else text).strip().rstrip(";").strip()
    return sql


class SqlAttempt(BaseModel):
    sql: str
    stage: str                      # "ok" | "guard" | "execute"
    error: str | None = None


class SqlAnswer(BaseModel):
    answer: str
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    attempts: list[SqlAttempt] = Field(default_factory=list)
    success: bool = False
    error: str | None = None

    @property
    def recovered(self) -> bool:
        return self.success and len(self.attempts) > 1


class _State(TypedDict, total=False):
    question: str
    history: str
    sql: str
    pending_error: str
    pending_stage: str
    attempts: list[SqlAttempt]
    columns: list[str]
    rows: list[list[Any]]
    success: bool
    answer: str


class TextToSQLAgent:
    def __init__(self, model: Any, backend: SqlBackend, schema: SchemaCatalog,
                 guard: SqlGuard | None = None, *, max_attempts: int = 3) -> None:
        self.model = model
        self.backend = backend
        self.schema = schema
        self.guard = guard or SqlGuard(schema.table_names, dialect=backend.dialect)
        self.max_attempts = max_attempts
        self._graph = self._build()

    # -- nodes ------------------------------------------------------------- #
    def _generate(self, state: _State) -> dict[str, Any]:
        system = SystemMessage(content=_GEN_SYSTEM.format(
            dialect=self.backend.dialect, schema=self.schema.render()))
        user = state["question"]
        if state.get("history"):
            user = f"Conversation so far:\n{state['history']}\n\nQuestion: {user}"
        msgs: list[Any] = [system, HumanMessage(content=user)]
        if state.get("pending_error"):
            msgs.append(HumanMessage(content=_REPAIR_TEMPLATE.format(
                sql=state["sql"], stage=state["pending_stage"], error=state["pending_error"])))
        reply = self.model.invoke(msgs)
        return {"sql": extract_sql(reply.content), "pending_error": ""}

    def _check_and_run(self, state: _State) -> dict[str, Any]:
        attempts = list(state.get("attempts", []))
        verdict = self.guard.validate(state["sql"])
        if not verdict.ok:
            attempts.append(SqlAttempt(sql=state["sql"], stage="guard", error=verdict.message()))
            return {"attempts": attempts, "pending_error": verdict.message(),
                    "pending_stage": "guard", "success": False}
        try:
            result = self.backend.query(verdict.sql)
        except Exception as exc:  # noqa: BLE001 - any driver error is feedback for the repair loop
            msg = str(exc).strip().splitlines()[0][:300]
            attempts.append(SqlAttempt(sql=verdict.sql, stage="execute", error=msg))
            return {"attempts": attempts, "sql": verdict.sql, "pending_error": msg,
                    "pending_stage": "execute", "success": False}
        attempts.append(SqlAttempt(sql=verdict.sql, stage="ok"))
        return {"attempts": attempts, "sql": verdict.sql, "pending_error": "", "success": True,
                "columns": result.columns,
                "rows": [[jsonable(v) for v in r] for r in result.rows]}

    def _after_run(self, state: _State) -> str:
        if state.get("success"):
            return "summarize"
        return "generate" if len(state.get("attempts", [])) < self.max_attempts else "give_up"

    def _summarize(self, state: _State) -> dict[str, Any]:
        rows = state.get("rows", [])
        shown = rows[:_PREVIEW_ROWS]
        prompt = _ANSWER_SYSTEM.format(
            sql=state["sql"], columns=state.get("columns", []), n=len(rows),
            truncated=f", showing first {_PREVIEW_ROWS}" if len(rows) > _PREVIEW_ROWS else "",
            rows="\n".join(str(r) for r in shown) or "(no rows)")
        reply = self.model.invoke([SystemMessage(content=prompt),
                                   HumanMessage(content=state["question"])])
        return {"answer": reply.content if isinstance(reply.content, str) else str(reply.content)}

    def _give_up(self, state: _State) -> dict[str, Any]:
        return {"success": False,
                "answer": "I could not produce a valid, safe SQL query for that question "
                          f"after {len(state.get('attempts', []))} attempt(s). "
                          f"Last problem: {state.get('pending_error', 'unknown')}"}

    def _build(self) -> Any:
        g = StateGraph(_State)
        g.add_node("generate", self._generate)
        g.add_node("run", self._check_and_run)
        g.add_node("summarize", self._summarize)
        g.add_node("give_up", self._give_up)
        g.add_edge(START, "generate")
        g.add_edge("generate", "run")
        g.add_conditional_edges("run", self._after_run,
                                {"summarize": "summarize", "generate": "generate", "give_up": "give_up"})
        g.add_edge("summarize", END)
        g.add_edge("give_up", END)
        return g.compile()

    # -- public ------------------------------------------------------------ #
    def ask(self, question: str, *, history: str = "") -> SqlAnswer:
        final = self._graph.invoke({"question": question, "history": history, "attempts": []})
        attempts = final.get("attempts", [])
        ok = bool(final.get("success"))
        return SqlAnswer(
            answer=final.get("answer", ""), sql=final.get("sql"),
            columns=final.get("columns", []), rows=final.get("rows", []),
            row_count=len(final.get("rows", [])), attempts=attempts, success=ok,
            error=None if ok else (attempts[-1].error if attempts else "no attempts"),
        )
