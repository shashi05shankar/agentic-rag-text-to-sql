"""Shared pytest fixtures.

Tests must be hermetic: they inject stub models / fake embeddings and never call live
APIs. Since `.env` may contain real keys (loaded at import by core.config), clear them
for every test so key-presence checks reflect the test's intent, not the environment.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
