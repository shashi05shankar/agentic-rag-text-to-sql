"""Multi-agent orchestrator: routes a question to document RAG, Text-to-SQL, or both.

        START -> route --+--> rag ------+
                         +--> sql ------+--> compose -> END
                         +--> (both: rag then sql)

`route` is an LLM classifier with a deterministic keyword fallback, so a classifier failure
degrades routing quality instead of failing the request. The route and its source are
returned so mis-routes are visible in evaluation rather than hidden inside an answer.
Conversation memory is a LangGraph checkpointer keyed by `thread_id`.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from rag_multi.enterprise.retrieval.hybrid import HybridRetriever
from rag_multi.enterprise.retrieval.types import ScoredPassage
from rag_multi.enterprise.sql.agent import SqlAnswer, TextToSQLAgent

Route = Literal["rag", "sql", "both"]

_ROUTER_SYSTEM = """You route questions for a finance assistant with two tools:
- SQL: the structured database of ingested documents and their line items — counts, totals, \
sums, averages, rankings, lists of documents/charges, dates, vendors, amounts.
- RAG: unstructured knowledge — fee and billing POLICIES, how things work, rules, eligibility, \
timelines, definitions, and the text of documents.
- BOTH: the question needs data from the database AND a policy/explanation.

Use the conversation to resolve follow-ups. Reply with exactly one word: SQL, RAG or BOTH."""

_RAG_SYSTEM = """Answer the question using ONLY the numbered passages below. Cite the passages \
you use like [1] or [2]. If the passages do not contain the answer, say you could not find it \
in the knowledge base — do not guess.

Passages:
{passages}"""

_COMPOSE_SYSTEM = """Combine these two findings into one answer to the user's question. Keep \
every number and policy statement exactly as given; do not add new facts.

Database finding: {sql_answer}

Policy finding: {rag_answer}"""

_SQL_HINTS = re.compile(
    r"\b(how many|count|total|sum|average|avg|mean|highest|lowest|largest|smallest|top|most|"
    r"least|list|show me|which (?:document|invoice|receipt|statement|vendor)|per|each|between|"
    r"spent|charged|amount)\b", re.I)
_RAG_HINTS = re.compile(
    r"\b(policy|policies|fee|fees|why|how (?:does|do|is|are|long|can)|what (?:is|are|happens)|"
    r"eligible|refund|chargeback|dispute|grace|waive|waiver|rule|explain|renew)\b", re.I)


def heuristic_route(question: str) -> Route:
    sql, rag = bool(_SQL_HINTS.search(question)), bool(_RAG_HINTS.search(question))
    return "both" if sql and rag else "rag" if rag and not sql else "sql" if sql else "rag"


class AgentTrace(BaseModel):
    route: Route
    route_source: Literal["llm", "heuristic"]
    steps: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)       # passage citations used by RAG
    sql: str | None = None
    sql_attempts: int = 0
    sql_recovered: bool = False
    latency_s: float = 0.0


class EnterpriseResponse(BaseModel):
    answer: str
    route: Route
    citations: list[str] = Field(default_factory=list)
    sql: str | None = None
    rows: list[list[Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    trace: AgentTrace
    # Raw material the answer was grounded in; the evaluator judges faithfulness against it.
    context: list[str] = Field(default_factory=list)


class _State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    route: Route
    route_source: str
    rag_answer: str
    rag_hits: list[ScoredPassage]
    sql_result: SqlAnswer | None
    steps: list[str]
    answer: str


def _text(content: Any) -> str:
    return content if isinstance(content, str) else str(content)


def _history(messages: list) -> str:
    """Prior turns (excluding the current question) as plain text for follow-up resolution."""
    turns = []
    for m in messages[:-1][-6:]:
        who = "User" if isinstance(m, HumanMessage) else "Assistant"
        turns.append(f"{who}: {_text(m.content)[:400]}")
    return "\n".join(turns)


class EnterpriseAgent:
    def __init__(self, model: Any, retriever: HybridRetriever, sql_agent: TextToSQLAgent,
                 *, k: int = 4, checkpointer: Any | None = None) -> None:
        self.model, self.retriever, self.sql_agent, self.k = model, retriever, sql_agent, k
        self._graph = self._build(checkpointer)

    # -- nodes ------------------------------------------------------------- #
    def _route(self, state: _State) -> dict[str, Any]:
        question = _text(state["messages"][-1].content)
        route: Route
        try:
            reply = self.model.invoke([
                SystemMessage(content=_ROUTER_SYSTEM),
                HumanMessage(content=(f"Conversation:\n{_history(state['messages'])}\n\n"
                                      if len(state["messages"]) > 1 else "") + f"Question: {question}")])
            word = _text(reply.content).strip().upper()
            token = next((t for t in ("BOTH", "SQL", "RAG") if re.search(rf"\b{t}\b", word)), None)
            if token is None:
                raise ValueError(f"unparseable route: {word[:40]!r}")
            route, source = token.lower(), "llm"   # type: ignore[assignment]
        except Exception:  # noqa: BLE001 - classifier failure must not fail the request
            route, source = heuristic_route(question), "heuristic"
        return {"route": route, "route_source": source, "steps": [f"route:{route}({source})"],
                "rag_answer": "", "rag_hits": [], "sql_result": None}

    def _go(self, state: _State) -> str:
        return "rag" if state["route"] in ("rag", "both") else "sql"

    def _rag(self, state: _State) -> dict[str, Any]:
        question = _text(state["messages"][-1].content)
        # Fold prior turns into the retrieval query so "and what about refunds?" still retrieves.
        hist = _history(state["messages"])
        hits = self.retriever.retrieve(question if not hist else f"{hist}\n{question}"[-600:], k=self.k)
        passages = "\n\n".join(f"[{i}] ({h.passage.citation()}) {h.passage.text}"
                               for i, h in enumerate(hits, 1)) or "(no passages found)"
        reply = self.model.invoke([SystemMessage(content=_RAG_SYSTEM.format(passages=passages)),
                                   HumanMessage(content=question)])
        return {"rag_answer": _text(reply.content), "rag_hits": hits,
                "steps": state.get("steps", []) + [f"rag:{len(hits)} passages"]}

    def _after_rag(self, state: _State) -> str:
        return "sql" if state["route"] == "both" else "compose"

    def _sql(self, state: _State) -> dict[str, Any]:
        question = _text(state["messages"][-1].content)
        result = self.sql_agent.ask(question, history=_history(state["messages"]))
        return {"sql_result": result,
                "steps": state.get("steps", []) + [f"sql:{len(result.attempts)} attempt(s)"]}

    def _compose(self, state: _State) -> dict[str, Any]:
        sql_res, rag = state.get("sql_result"), state.get("rag_answer", "")
        if state["route"] == "both" and sql_res is not None:
            reply = self.model.invoke([
                SystemMessage(content=_COMPOSE_SYSTEM.format(sql_answer=sql_res.answer, rag_answer=rag)),
                HumanMessage(content=_text(state["messages"][-1].content))])
            answer = _text(reply.content)
        else:
            answer = sql_res.answer if sql_res is not None else rag
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    def _build(self, checkpointer: Any | None) -> Any:
        g = StateGraph(_State)
        g.add_node("route", self._route)
        g.add_node("rag", self._rag)
        g.add_node("sql", self._sql)
        g.add_node("compose", self._compose)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self._go, {"rag": "rag", "sql": "sql"})
        g.add_conditional_edges("rag", self._after_rag, {"sql": "sql", "compose": "compose"})
        g.add_edge("sql", "compose")
        g.add_edge("compose", END)
        return g.compile(checkpointer=checkpointer)

    # -- public ------------------------------------------------------------ #
    def ask(self, question: str, *, thread_id: str | None = None) -> EnterpriseResponse:
        started = time.perf_counter()
        # A checkpointed graph requires a thread id; a throwaway one gives a stateless call.
        config = {"configurable": {"thread_id": thread_id or f"oneshot:{uuid.uuid4().hex}"}}
        final = self._graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        hits: list[ScoredPassage] = final.get("rag_hits", [])
        sql_res: SqlAnswer | None = final.get("sql_result")
        context = [h.passage.text for h in hits]
        if sql_res is not None and sql_res.success:
            context.append(f"SQL: {sql_res.sql}\nColumns: {sql_res.columns}\nRows: {sql_res.rows[:50]}")
        return EnterpriseResponse(
            answer=final["answer"], route=final["route"],
            citations=[h.passage.citation() for h in hits],
            sql=sql_res.sql if sql_res else None,
            rows=sql_res.rows if sql_res else [], columns=sql_res.columns if sql_res else [],
            context=context,
            trace=AgentTrace(
                route=final["route"], route_source=final["route_source"],  # type: ignore[arg-type]
                steps=final.get("steps", []), retrieved=[h.passage.citation() for h in hits],
                sql=sql_res.sql if sql_res else None,
                sql_attempts=len(sql_res.attempts) if sql_res else 0,
                sql_recovered=bool(sql_res and sql_res.recovered),
                latency_s=round(time.perf_counter() - started, 3)),
        )
