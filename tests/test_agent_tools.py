"""Agent tools execute correctly against real (in-memory) dependencies."""
from __future__ import annotations

from rag_multi.agents.tools import build_tools
from tests.support import fake_retriever, loaded_warehouse, statement_with_fx_fee


def _tools():
    return {t.name: t for t in build_tools(
        warehouse=loaded_warehouse(), retriever=fake_retriever(),
        document=statement_with_fx_fee(),
    )}


def test_find_charge_locates_fx_fee() -> None:
    out = _tools()["find_charge"].invoke({"query": "foreign transaction fee"})
    assert "Foreign transaction fee" in out
    assert "SkyMiles Air" in out


def test_find_charge_by_amount() -> None:
    # The FX fee on the seed-42 statement is $5.49.
    out = _tools()["find_charge"].invoke({"query": "$5.49"})
    assert "5.49" in out


def test_lookup_prior_charges_returns_history() -> None:
    out = _tools()["lookup_prior_charges"].invoke({"vendor": "SkyMiles Air"})
    assert "SkyMiles Air" in out
    assert "Prior charges" in out


def test_compare_charges_summarizes() -> None:
    out = _tools()["compare_charges"].invoke({"vendor": "SkyMiles Air"})
    assert "min" in out and "max" in out and "avg" in out


def test_retrieve_policy_returns_context() -> None:
    out = _tools()["retrieve_policy"].invoke({"query": "foreign transaction fee"})
    assert out and out != "(no policy context found)"


def test_find_charge_no_document() -> None:
    tools = {t.name: t for t in build_tools(
        warehouse=loaded_warehouse(), retriever=fake_retriever(), document=None)}
    assert "No document" in tools["find_charge"].invoke({"query": "anything"})
