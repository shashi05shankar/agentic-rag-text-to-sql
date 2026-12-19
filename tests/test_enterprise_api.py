"""POST /api/v1/enterprise/ask — wiring, memory thread ids, and 503 degradation."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_multi.api.app import create_app
from rag_multi.api.enterprise import get_enterprise_agent
from rag_multi.enterprise.agent import AgentTrace, EnterpriseResponse


class StubAgent:
    def __init__(self): self.calls = []

    def ask(self, question, *, thread_id=None):
        self.calls.append((question, thread_id))
        return EnterpriseResponse(
            answer="2 documents.", route="sql", sql="SELECT COUNT(*) FROM documents LIMIT 200",
            rows=[[2]], columns=["count"],
            trace=AgentTrace(route="sql", route_source="llm", steps=["route:sql(llm)"], sql_attempts=1))


@pytest.fixture
def client_and_agent():
    app = create_app()
    agent = StubAgent()
    app.dependency_overrides[get_enterprise_agent] = lambda: agent
    return TestClient(app), agent


def test_ask_returns_route_sql_and_a_thread_id(client_and_agent):
    client, agent = client_and_agent
    r = client.post("/api/v1/enterprise/ask", json={"question": "How many documents?"})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "sql" and body["rows"] == [[2]] and body["trace"]["route_source"] == "llm"
    assert body["thread_id"].startswith("ent:") and agent.calls[0][1] == body["thread_id"]


def test_thread_id_is_passed_through_for_memory(client_and_agent):
    client, agent = client_and_agent
    client.post("/api/v1/enterprise/ask", json={"question": "q", "thread_id": "abc"})
    assert agent.calls[-1] == ("q", "abc")


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "x" * 2001}, {}])
def test_invalid_questions_are_rejected(client_and_agent, body):
    client, _ = client_and_agent
    assert client.post("/api/v1/enterprise/ask", json=body).status_code == 422


def test_503_when_groq_key_missing():
    client = TestClient(create_app())            # conftest clears GROQ_API_KEY
    r = client.post("/api/v1/enterprise/ask", json={"question": "hi"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]
