"""
Purpose:        The Groq chat/vision model seam (Llama 4 Scout by default).
Responsibilities:
    - Build a configured `ChatGroq` instance, with a client-side rate limiter.
    - Report availability (key presence) so callers degrade gracefully:
      `try_build_chat_model()` returns None instead of raising, enabling a
      `--dry-run` CLI path and a `503` API path when GROQ_API_KEY is absent.
    - Accept an injected model for hermetic tests (no network).
Dependencies:   langchain-groq, langchain-core (both imported lazily).
Future extensions: model fallback (Scout -> 8b-instant for text-only turns),
    streaming helpers, structured-output binding for the vision extractor.
"""
from __future__ import annotations

import os
from typing import Any

from rag_multi.core.config import Settings, get_settings

GROQ_API_KEY_ENV = "GROQ_API_KEY"


class LLMUnavailableError(RuntimeError):
    """Raised when a chat model is requested but no GROQ_API_KEY is configured."""


def chat_model_available() -> bool:
    """True if a Groq chat model can be built (API key present)."""
    return bool(os.getenv(GROQ_API_KEY_ENV))


def build_chat_model(
    *,
    settings: Settings | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> Any:
    """Build and return a configured `ChatGroq`.

    Raises `LLMUnavailableError` if no API key is set. Heavy imports are deferred
    so this module stays importable (and testable) without the Groq stack.
    """
    settings = settings or get_settings()
    if not chat_model_available():
        raise LLMUnavailableError(
            f"{GROQ_API_KEY_ENV} is not set — cannot build a Groq chat model. "
            "Set it in .env, or use a dry-run / injected-model path."
        )

    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_groq import ChatGroq

    rpm = settings.resilience.groq_rpm
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=max(rpm, 1) / 60.0,
        check_every_n_seconds=0.1,
        max_bucket_size=max(rpm, 1),
    )
    return ChatGroq(
        model=model or settings.llm.model,
        temperature=settings.llm.temperature if temperature is None else temperature,
        max_tokens=settings.llm.max_tokens,
        rate_limiter=rate_limiter,
    )


def try_build_chat_model(
    *,
    settings: Settings | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> Any | None:
    """Like `build_chat_model` but returns None when unavailable instead of raising."""
    try:
        return build_chat_model(settings=settings, model=model, temperature=temperature)
    except LLMUnavailableError:
        return None
