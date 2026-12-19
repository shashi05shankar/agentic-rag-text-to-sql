"""
Purpose:        The embedding-provider seam for the RAG vector layer.
Responsibilities:
    - Build a `google` (Gemini `gemini-embedding-001`) embedder, or a `fake`
      deterministic embedder for hermetic, offline tests.
    - Report availability so index-build paths degrade gracefully.
Dependencies:   langchain-google-genai (lazy), langchain-core (lazy).
    Note: Groq has NO embeddings API — this seam is Gemini-only by design.
Future extensions: batched embed with the resilience.RateLimiter for the free-tier
    daily cap; a local HuggingFace provider as an offline fallback.
"""
from __future__ import annotations

import hashlib
import os
import random
from typing import Any

from langchain_core.embeddings import Embeddings

from rag_multi.core.config import Settings, get_settings

GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
_FAKE_EMBEDDING_DIM = 768


class EmbeddingsUnavailableError(RuntimeError):
    """Raised when the Gemini embedder is requested but GOOGLE_API_KEY is absent."""


class DeterministicFakeEmbeddings(Embeddings):
    """Offline, dependency-free embedder for hermetic tests and `--dry-run`.

    Each text maps to a fixed pseudo-random vector seeded from its SHA-256 digest, so
    the same text always yields the same vector across processes (needed for stable
    retrieval assertions). Numpy-free by design — the offline path must not rely on
    undeclared transitives.
    """

    def __init__(self, size: int = _FAKE_EMBEDDING_DIM) -> None:
        self._size = size

    def _vector(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        return [rng.uniform(-1.0, 1.0) for _ in range(self._size)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class LocalEmbeddings(Embeddings):
    """sentence-transformers embedder that runs fully offline once the model is cached."""

    def __init__(self, model_name: str) -> None:
        self._name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._load().encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def embeddings_available(settings: Settings | None = None) -> bool:
    """True if the configured embedder can be built. `fake` is always available."""
    settings = settings or get_settings()
    if settings.embeddings.provider in ("fake", "local"):
        return True
    return bool(os.getenv(GOOGLE_API_KEY_ENV))


def build_embeddings(*, settings: Settings | None = None) -> Any:
    """Build the configured embedder (`google` or `fake`).

    Raises `EmbeddingsUnavailableError` for the google provider with no API key.
    """
    settings = settings or get_settings()
    provider = settings.embeddings.provider

    if provider == "fake":
        return DeterministicFakeEmbeddings(size=_FAKE_EMBEDDING_DIM)

    if provider == "local":
        return LocalEmbeddings(settings.embeddings.local_model)

    if provider == "google":
        if not os.getenv(GOOGLE_API_KEY_ENV):
            raise EmbeddingsUnavailableError(
                f"{GOOGLE_API_KEY_ENV} is not set — cannot build the Gemini embedder. "
                "Set it in .env, or configure embeddings.provider=fake for offline use."
            )
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        # langchain-google-genai expects a `models/`-prefixed id.
        model = settings.embeddings.model
        if not model.startswith("models/"):
            model = f"models/{model}"
        return GoogleGenerativeAIEmbeddings(model=model)

    raise ValueError(f"Unknown embeddings provider: {provider!r}")
