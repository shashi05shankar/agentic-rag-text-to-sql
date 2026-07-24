"""LLM seam: availability + graceful degradation without a key (no network)."""
from __future__ import annotations

import pytest

from rag_multi.core import llm


def test_unavailable_without_key(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm.chat_model_available() is False
    assert llm.try_build_chat_model() is None
    with pytest.raises(llm.LLMUnavailableError):
        llm.build_chat_model()


def test_available_flag_follows_key(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert llm.chat_model_available() is True
