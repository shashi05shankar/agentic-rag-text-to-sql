"""Embedding seam: fake provider works offline; google needs a key."""
from __future__ import annotations

import pytest

from rag_multi.core import embeddings
from rag_multi.core.config import Settings


def _settings(provider: str) -> Settings:
    return Settings(embeddings={"provider": provider, "model": "gemini-embedding-001"})


def test_fake_embeddings_offline() -> None:
    settings = _settings("fake")
    assert embeddings.embeddings_available(settings) is True
    embedder = embeddings.build_embeddings(settings=settings)
    vector = embedder.embed_query("why was I charged $42?")
    assert isinstance(vector, list) and len(vector) == 768


def test_google_requires_key(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = _settings("google")
    assert embeddings.embeddings_available(settings) is False
    with pytest.raises(embeddings.EmbeddingsUnavailableError):
        embeddings.build_embeddings(settings=settings)
