"""
Purpose:        Agent graph state + the structured result returned to callers.
Responsibilities: Define `AgentState` (LangGraph message channel) and `AgentResult`.
Dependencies:   langgraph message reducer; pydantic.
Future extensions: carry retrieved-context and per-step timings for tracing/eval.
"""
from __future__ import annotations

from typing import Annotated

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Graph state: the running message list (reduced by `add_messages`)."""

    messages: Annotated[list, add_messages]


class AgentResult(BaseModel):
    """The explanation plus provenance for the UI/eval layers."""

    answer: str
    tools_used: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    standalone_question: str | None = None
