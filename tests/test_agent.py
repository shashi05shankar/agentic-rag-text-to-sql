"""End-to-end agent loop with a scripted model (offline; real tool execution)."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from rag_multi.agents.agent import ChargeExplainer
from tests.support import (
    ScriptedModel,
    fake_retriever,
    loaded_warehouse,
    statement_with_fx_fee,
)


def test_multi_tool_trajectory_produces_grounded_answer() -> None:
    # Turn 1: model asks for find_charge + retrieve_policy. Turn 2: final answer.
    scripted = ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"name": "find_charge", "args": {"query": "foreign transaction fee"}, "id": "c1"},
            {"name": "retrieve_policy", "args": {"query": "foreign transaction fee"}, "id": "c2"},
        ]),
        AIMessage(content="The $5.49 line is a 3% foreign transaction fee on your SkyMiles Air "
                          "purchase (foreign_transaction_fee > How the fee is calculated)."),
    ])
    agent = ChargeExplainer(scripted, loaded_warehouse(), fake_retriever())

    result = agent.explain(
        "Why was I charged a $5.49 foreign transaction fee?",
        document=statement_with_fx_fee(),
    )

    assert "foreign transaction fee" in result.answer.lower()
    assert result.tools_used == ["find_charge", "retrieve_policy"]
    assert result.citations, "expected at least one policy citation from retrieve_policy"
    assert result.standalone_question is None  # no history -> no rewrite


def test_direct_answer_without_tools() -> None:
    scripted = ScriptedModel([AIMessage(content="That is your monthly NimbusCloud subscription.")])
    agent = ChargeExplainer(scripted, loaded_warehouse(), fake_retriever())

    result = agent.explain("What is the NimbusCloud charge?", document=statement_with_fx_fee())
    assert result.answer.startswith("That is your monthly")
    assert result.tools_used == []
    assert result.citations == []


def test_history_triggers_standalone_rewrite() -> None:
    scripted = ScriptedModel([
        AIMessage(content="Why was I charged a $39 late fee?"),   # rewrite output
        AIMessage(content="A $39 late fee applies when the minimum payment is late."),
    ])
    agent = ChargeExplainer(scripted, loaded_warehouse(), fake_retriever())

    history = [HumanMessage(content="Tell me about my fees."),
               AIMessage(content="You have a late fee and an FX fee.")]
    result = agent.explain("what about that first one?", document=statement_with_fx_fee(),
                           history=history)

    assert result.standalone_question == "Why was I charged a $39 late fee?"
    assert "late fee" in result.answer.lower()
