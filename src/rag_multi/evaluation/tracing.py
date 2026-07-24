"""
Purpose:        LangSmith tracing seam.
Responsibilities: Report whether LangChain/LangGraph tracing to LangSmith is enabled.
Dependencies:   stdlib os. LangChain auto-traces when the env vars below are set, so no
    explicit wiring is required at call sites — this module just surfaces the state.
Future extensions: per-run project tagging; a context manager to scope a trace.

Enable by setting in .env:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=<key>
"""
from __future__ import annotations

import os

_TRUE = {"1", "true", "yes", "on"}


def tracing_enabled() -> bool:
    flag = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2") or ""
    return flag.strip().lower() in _TRUE and bool(os.getenv("LANGSMITH_API_KEY"))


def tracing_status() -> str:
    return "LangSmith tracing: enabled" if tracing_enabled() else "LangSmith tracing: disabled"
