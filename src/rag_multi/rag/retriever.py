"""
Purpose:        High-level policy retrieval used by the Phase-4 agent.
Responsibilities:
    - Wrap `PolicyIndex` with a simple `retrieve_policy(query, k)` surface.
    - Format retrieved chunks into a citation-tagged context block for the LLM.
    - Degrade gracefully when the index is empty (returns no context, never raises).
Dependencies:   rag.vectorstore, rag.chunking.
Future extensions: query rewriting; per-source boosting; score thresholding.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.rag.vectorstore import PolicyIndex, RetrievedChunk

DEFAULT_INDEX_DIR: Path = PROJECT_ROOT / "data" / "vector" / "policies"


class PolicyRetriever:
    """Retrieves citation-ready policy chunks for grounded explanations."""

    def __init__(self, index: PolicyIndex) -> None:
        self._index = index

    @classmethod
    def open(
        cls,
        *,
        persist_dir: str | Path | None = DEFAULT_INDEX_DIR,
        embeddings: Any | None = None,
        settings: Any | None = None,
    ) -> "PolicyRetriever":
        return cls(PolicyIndex.open(persist_dir=persist_dir, embeddings=embeddings, settings=settings))

    def retrieve_policy(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        return self._index.retrieve(query, k=k)

    @property
    def size(self) -> int:
        return self._index.count()


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered, citation-tagged context block."""
    if not chunks:
        return "(no policy context found)"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] ({c.citation()})\n{c.text}")
    return "\n\n".join(blocks)
