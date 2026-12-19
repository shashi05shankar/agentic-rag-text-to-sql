"""Text-to-SQL agent (validation + repair), schema catalog, backends and the router graph."""
from __future__ import annotations

import duckdb
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from rag_multi.enterprise.agent import EnterpriseAgent, heuristic_route
from rag_multi.enterprise.retrieval.hybrid import HybridRetriever
from rag_multi.enterprise.retrieval.types import Passage
from rag_multi.enterprise.sql.agent import TextToSQLAgent, extract_sql
from rag_multi.enterprise.sql.backend import DuckDBBackend, PostgresBackend
from rag_multi.enterprise.sql.guard import SqlGuard
from rag_multi.enterprise.sql.schema import introspect


class ScriptedModel:
    """Returns queued replies in order and records every prompt it was given."""

    def __init__(self, replies: list[str]) -> None:
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("model called more times than scripted")
        return AIMessage(content=self.replies.pop(0))


class FailingModel:
    def invoke(self, messages):
        raise RuntimeError("provider down")


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("""CREATE TABLE documents (doc_id VARCHAR PRIMARY KEY, doc_type VARCHAR, primary_entity VARCHAR,
                   document_date DATE, total DECIMAL(12,2), currency VARCHAR)""")
    con.execute("""CREATE TABLE line_items (doc_id VARCHAR, line_no INTEGER, vendor VARCHAR, description VARCHAR,
                   amount DECIMAL(12,2), line_date DATE)""")
    con.execute("INSERT INTO documents VALUES ('inv-1','invoice','Acme','2024-01-05',150.00,'USD'),"
                "('rcpt-1','receipt','Cafe','2024-02-01',12.50,'USD')")
    con.execute("INSERT INTO line_items VALUES ('inv-1',1,'Acme','Consulting',100.00,NULL),"
                "('inv-1',2,'Acme','Hosting',50.00,NULL),('rcpt-1',1,'Cafe','Coffee',12.50,NULL)")
    con.close()
    return path


@pytest.fixture
def backend(db_path):
    b = DuckDBBackend(db_path)
    yield b
    b.close()


@pytest.fixture
def schema(backend):
    return introspect(backend, ["documents", "line_items"])


def test_extract_sql_handles_fences_and_bare_text():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here you go:\n```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("SELECT 3;") == "SELECT 3"


def test_schema_catalog_lists_enums_and_row_counts(schema):
    rendered = schema.render()
    assert "documents (2 rows)" in rendered
    assert "'invoice'" in rendered and "'receipt'" in rendered      # enumerated literal values
    assert "doc_id" in rendered and "values:" not in rendered.split("doc_id")[1].split("\n")[0]


def test_happy_path_one_attempt(backend, schema):
    model = ScriptedModel(["```sql\nSELECT COUNT(*) AS n FROM documents\n```", "There are 2 documents."])
    res = TextToSQLAgent(model, backend, schema).ask("How many documents?")
    assert res.success and res.rows == [[2]] and len(res.attempts) == 1
    assert not res.recovered and res.answer == "There are 2 documents."


def test_guard_violation_triggers_repair(backend, schema):
    model = ScriptedModel(["DELETE FROM documents",
                           "```sql\nSELECT COUNT(*) FROM documents\n```", "2 documents."])
    res = TextToSQLAgent(model, backend, schema).ask("delete everything")
    assert res.success and res.recovered
    assert [a.stage for a in res.attempts] == ["guard", "ok"]
    assert "only SELECT" in res.attempts[0].error
    # the repair prompt must carry the failing SQL and the guard's reason back to the model
    repair_prompt = model.calls[1][-1].content
    assert "DELETE FROM documents" in repair_prompt and "only SELECT" in repair_prompt
    assert backend.scalar("SELECT COUNT(*) FROM documents") == 2    # data untouched


def test_database_error_triggers_repair(backend, schema):
    model = ScriptedModel(["SELECT nope FROM documents", "SELECT SUM(total) FROM documents", "Total is 162.5."])
    res = TextToSQLAgent(model, backend, schema).ask("total?")
    assert res.success and [a.stage for a in res.attempts] == ["execute", "ok"]
    assert float(res.rows[0][0]) == 162.5


def test_gives_up_after_max_attempts(backend, schema):
    model = ScriptedModel(["SELECT * FROM secrets"] * 3)
    res = TextToSQLAgent(model, backend, schema, max_attempts=3).ask("q")
    assert not res.success and len(res.attempts) == 3
    assert "could not produce a valid, safe SQL" in res.answer and res.error


def test_row_limit_is_enforced(backend, schema):
    agent = TextToSQLAgent(ScriptedModel(["SELECT * FROM line_items", "ok"]), backend, schema,
                           SqlGuard(schema.table_names, max_rows=2, dialect="duckdb"))
    assert agent.ask("all lines").row_count == 2


def test_duckdb_backend_is_read_only(db_path):
    b = DuckDBBackend(db_path)
    with pytest.raises(Exception):
        b.query("DELETE FROM documents")
    b.close()


def test_postgres_backend_sets_read_only_session_options(monkeypatch):
    seen = {}

    class FakeConn:
        def close(self): pass

    def fake_connect(dsn, **kw):
        seen.update(dsn=dsn, **kw)
        return FakeConn()

    import psycopg
    monkeypatch.setattr(psycopg, "connect", fake_connect)
    PostgresBackend("postgresql://u:p@h/db", statement_timeout_ms=1234)
    assert "default_transaction_read_only=on" in seen["options"]
    assert "statement_timeout=1234" in seen["options"]


# ---- router ---------------------------------------------------------------- #
@pytest.mark.parametrize("q,expected", [
    ("How many invoices are there?", "sql"),
    ("What is the late payment fee policy?", "rag"),
    ("What is the total I was charged in late fees and why is it charged?", "both"),
    ("hello", "rag"),
])
def test_heuristic_router(q, expected):
    assert heuristic_route(q) == expected


def _policy_retriever():
    ps = [Passage(passage_id="p1", text="A late fee of $25 applies after the grace period.", source="Late Fee Policy")]
    return HybridRetriever(ps, None)


def _agent(model, backend, schema, **kw):
    return EnterpriseAgent(model, _policy_retriever(), TextToSQLAgent(model, backend, schema), **kw)


def test_router_sends_sql_question_to_sql(backend, schema):
    model = ScriptedModel(["SQL", "SELECT COUNT(*) FROM documents", "2 documents."])
    r = _agent(model, backend, schema).ask("How many documents?")
    assert r.route == "sql" and r.trace.route_source == "llm"
    assert r.rows == [[2]] and r.answer == "2 documents." and r.citations == []


def test_router_sends_policy_question_to_rag(backend, schema):
    model = ScriptedModel(["RAG", "A $25 late fee applies [1]."])
    r = _agent(model, backend, schema).ask("late fee grace period")
    assert r.route == "rag" and r.citations == ["Late Fee Policy"] and r.sql is None
    assert "Late Fee Policy" in model.calls[1][0].content          # passage reached the prompt


def test_both_route_runs_rag_then_sql_then_composes(backend, schema):
    model = ScriptedModel(["BOTH", "Policy: $25 late fee [1].", "SELECT SUM(total) FROM documents",
                           "Total is 162.5.", "You paid 162.5; a $25 late fee applies after grace."])
    r = _agent(model, backend, schema).ask("How much total and what is the late fee?")
    assert r.route == "both" and r.sql and r.citations
    assert r.answer.startswith("You paid 162.5")
    assert [s.split(":")[0] for s in r.trace.steps] == ["route", "rag", "sql"]


def test_classifier_failure_falls_back_to_heuristic(backend, schema):
    class RouterDown(ScriptedModel):
        def invoke(self, messages):
            if "route questions" in messages[0].content:
                raise RuntimeError("classifier down")
            return super().invoke(messages)
    model = RouterDown(["SELECT COUNT(*) FROM documents", "2 documents."])
    r = _agent(model, backend, schema).ask("How many documents are there?")
    assert r.route == "sql" and r.trace.route_source == "heuristic" and r.rows == [[2]]


def test_garbled_classifier_output_falls_back(backend, schema):
    model = ScriptedModel(["I think maybe", "A late fee [1]."])
    r = _agent(model, backend, schema).ask("what is the late fee policy")
    assert r.trace.route_source == "heuristic" and r.route == "rag"


def test_multi_turn_memory_reaches_the_sql_prompt(backend, schema):
    model = ScriptedModel(["SQL", "SELECT COUNT(*) FROM documents", "2.",
                           "SQL", "SELECT COUNT(*) FROM line_items", "3."])
    agent = _agent(model, backend, schema, checkpointer=MemorySaver())
    agent.ask("How many documents?", thread_id="t1")
    agent.ask("and how many line items?", thread_id="t1")
    followup_prompt = model.calls[4][1].content          # 2nd turn, SQL generation user message
    assert "How many documents?" in followup_prompt


def test_no_memory_without_thread_id(backend, schema):
    model = ScriptedModel(["SQL", "SELECT 1 FROM documents", "x", "SQL", "SELECT 1 FROM documents", "y"])
    agent = _agent(model, backend, schema, checkpointer=MemorySaver())
    agent.ask("one"); agent.ask("two")
    assert "Conversation so far" not in model.calls[4][1].content
