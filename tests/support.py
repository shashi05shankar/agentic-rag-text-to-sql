"""Shared test doubles/builders (not collected as tests)."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from langchain_core.messages import BaseMessage

from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.ingestion.schema import CanonicalDocument, to_canonical
from rag_multi.rag.chunking import load_policy_chunks
from rag_multi.rag.retriever import PolicyRetriever
from rag_multi.rag.vectorstore import PolicyIndex
from rag_multi.warehouse.store import Warehouse


class ScriptedModel:
    """A chat-model stand-in that returns pre-scripted messages in order.

    Tools are executed by LangGraph's ToolNode, not the model, so `bind_tools`
    just returns self. `invoke` pops the next scripted response.
    """

    def __init__(self, responses: list[BaseMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def invoke(self, messages: Any, **kwargs: Any) -> BaseMessage:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("ScriptedModel ran out of scripted responses")
        return self._responses.pop(0)


def fake_retriever() -> PolicyRetriever:
    index = PolicyIndex.open(
        persist_dir=None,
        embeddings=DeterministicFakeEmbeddings(),
        collection_name=f"agent_{uuid4().hex}",
    )
    index.add(load_policy_chunks())
    return PolicyRetriever(index)


def loaded_warehouse(seed: int = 42) -> Warehouse:
    docs = generate_records(load_persona(), seed=seed, statements=3, invoices=4, receipts=5)
    wh = Warehouse.open(":memory:")
    wh.load_dataset(to_canonical(d) for d in docs)
    return wh


def statement_with_fx_fee(seed: int = 42) -> CanonicalDocument:
    """The seed-42 first statement contains a SkyMiles FX fee line."""
    stmt = generate_records(load_persona(), seed=seed, statements=1, invoices=0, receipts=0)[0]
    return to_canonical(stmt)
