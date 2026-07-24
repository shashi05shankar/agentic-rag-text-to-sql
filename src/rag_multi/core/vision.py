"""
Purpose:        The multimodal (vision) model seam — Gemini, for reading document images.
Responsibilities:
    - Build a configured `ChatGoogleGenerativeAI` for image understanding.
    - Report availability (GOOGLE key), mirroring the llm/embeddings seams.
Dependencies:   langchain-google-genai (lazy import).
    Groq has no vision model available here, so this seam is Gemini-only by necessity.
Future extensions: model fallback (flash -> pro) for hard documents; batching.
"""
from __future__ import annotations

import os
from typing import Any

from rag_multi.core.config import Settings, get_settings

GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"


class VisionUnavailableError(RuntimeError):
    """Raised when a vision model is requested but GOOGLE_API_KEY is not configured."""


def vision_available() -> bool:
    """True if a Gemini vision model can be built (API key present)."""
    return bool(os.getenv(GOOGLE_API_KEY_ENV))


def build_vision_model(*, settings: Settings | None = None, model: str | None = None) -> Any:
    """Build a configured Gemini multimodal chat model.

    Raises `VisionUnavailableError` if no API key is set. Heavy import is deferred.
    """
    settings = settings or get_settings()
    if not vision_available():
        raise VisionUnavailableError(
            f"{GOOGLE_API_KEY_ENV} is not set — cannot build the Gemini vision model."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model or settings.vision.model,
        temperature=settings.vision.temperature,
    )
