"""Shared retrieval value types."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Passage(BaseModel):
    """A retrievable unit of text with provenance."""

    passage_id: str
    text: str
    source: str                       # document / policy name used in citations
    heading: str | None = None
    page: int | None = None
    meta: dict[str, str] = Field(default_factory=dict)

    def citation(self) -> str:
        parts = [self.source]
        if self.heading:
            parts.append(self.heading)
        if self.page is not None:
            parts.append(f"p.{self.page}")
        return " · ".join(parts)


class ScoredPassage(BaseModel):
    passage: Passage
    score: float                      # score of the final stage that ordered the list
    # Rank (1-based) per stage that saw this passage, e.g. {"bm25": 3, "vector": 1, "rrf": 1}
    ranks: dict[str, int] = Field(default_factory=dict)
