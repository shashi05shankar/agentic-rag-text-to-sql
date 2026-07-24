"""Config seam: YAML defaults load, and env vars override them."""
from __future__ import annotations

from rag_multi.core.config import Settings


def test_yaml_defaults_load() -> None:
    settings = Settings()
    # Values come from configs/default.yaml, not just field defaults.
    assert settings.llm.provider == "groq"
    assert settings.llm.model == "llama-3.3-70b-versatile"
    assert settings.vision.provider == "google"
    assert settings.vision.model == "gemini-2.5-flash"
    assert settings.embeddings.provider == "google"
    assert settings.embeddings.model == "gemini-embedding-001"
    assert settings.resilience.groq_rpm == 30


def test_env_overrides_yaml(monkeypatch) -> None:
    monkeypatch.setenv("RAG_MULTI_LLM__MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("RAG_MULTI_EMBEDDINGS__PROVIDER", "fake")
    monkeypatch.setenv("RAG_MULTI_RESILIENCE__GROQ_RPM", "5")

    settings = Settings()
    assert settings.llm.model == "llama-3.1-8b-instant"
    assert settings.embeddings.provider == "fake"
    assert settings.resilience.groq_rpm == 5
    # Untouched nested fields keep their YAML value (deep-merge, not replace).
    assert settings.llm.provider == "groq"
