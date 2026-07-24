"""
Purpose:        The charge-explanation agent: a hand-assembled LangGraph loop.
Responsibilities:
    - Build a StateGraph (agent <-> tools) with the model bound to the request tools.
    - Rewrite follow-up questions to standalone form using conversation history.
    - Run the loop and return a structured `AgentResult` (answer + tools + citations).
Dependencies:   langgraph, langchain-core; agents.{tools,prompts,state}; warehouse; rag.
    The chat model is INJECTABLE so the whole loop runs offline against a scripted model.
Future extensions: LangSmith tracing; step budget / recursion guard; streaming tokens.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from rag_multi.agents.prompts import REWRITE_SYSTEM, system_prompt
from rag_multi.agents.state import AgentResult, AgentState
from rag_multi.agents.tools import build_tools
from rag_multi.core.llm import build_chat_model
from rag_multi.ingestion.schema import CanonicalDocument
from rag_multi.rag.retriever import PolicyRetriever
from rag_multi.warehouse.store import Warehouse

# Citation tag emitted by retrieve_policy, e.g. "foreign_transaction_fee > How the fee...".
_CITATION_RE = re.compile(r"\(([a-z0-9_]+ [>›] [^)]+)\)")


class ChargeExplainer:
    """Explains a financial charge with grounded, cited reasoning."""

    def __init__(self, model: Any, warehouse: Warehouse, retriever: PolicyRetriever,
                 *, recursion_limit: int = 8) -> None:
        self.model = model
        self.warehouse = warehouse
        self.retriever = retriever
        self.recursion_limit = recursion_limit

    @classmethod
    def build(cls, *, warehouse: Warehouse, retriever: PolicyRetriever,
              model: Any | None = None) -> "ChargeExplainer":
        """Construct with a Groq Scout model unless one is injected (tests inject a stub)."""
        return cls(model or build_chat_model(), warehouse, retriever)

    # -- graph ------------------------------------------------------------- #
    def _compile(self, tools: list[Any]) -> Any:
        bound = self.model.bind_tools(tools)

        def agent_node(state: AgentState) -> dict[str, list]:
            return {"messages": [bound.invoke(state["messages"])]}

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            return "tools" if getattr(last, "tool_calls", None) else END

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        return graph.compile()

    # -- public API -------------------------------------------------------- #
    def explain(
        self,
        question: str,
        *,
        document: CanonicalDocument | None = None,
        history: list | None = None,
    ) -> AgentResult:
        """Answer a question about a charge, grounding via tools and policy."""
        standalone = self._rewrite(question, history) if history else question
        tools = build_tools(warehouse=self.warehouse, retriever=self.retriever, document=document)
        app = self._compile(tools)

        messages = [SystemMessage(content=system_prompt(document)), HumanMessage(content=standalone)]
        final = app.invoke({"messages": messages}, {"recursion_limit": self.recursion_limit})
        out_messages = final["messages"]

        answer = next(
            (m.content for m in reversed(out_messages)
             if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None)),
            "",
        )
        return AgentResult(
            answer=answer if isinstance(answer, str) else str(answer),
            tools_used=_tools_used(out_messages),
            citations=_citations(out_messages),
            standalone_question=standalone if history else None,
        )

    def _rewrite(self, question: str, history: list) -> str:
        prompt = [SystemMessage(content=REWRITE_SYSTEM), *history, HumanMessage(content=question)]
        result = self.model.invoke(prompt)
        text = result.content if isinstance(result.content, str) else str(result.content)
        return text.strip() or question


def _tools_used(messages: list) -> list[str]:
    names: list[str] = []
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name:
                names.append(name)
    return names


def _citations(messages: list) -> list[str]:
    seen: list[str] = []
    for m in messages:
        if isinstance(m, ToolMessage) and getattr(m, "name", None) == "retrieve_policy":
            for tag in _CITATION_RE.findall(str(m.content)):
                if tag not in seen:
                    seen.append(tag)
    return seen
