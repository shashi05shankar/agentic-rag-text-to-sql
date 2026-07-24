"""
Purpose:        Optional Ragas evaluation of agent answers (faithfulness, context precision).
Responsibilities:
    - Assemble a Ragas dataset from (question, answer, contexts) samples.
    - Run Ragas metrics using Groq (judge LLM) + Gemini (embeddings) — live only.
Dependencies:   ragas (optional extra: `pip install -e ".[eval]"`), lazily imported.
Future extensions: answer-correctness against golden answers; per-metric thresholds.

This is a live-only seam: Ragas calls an LLM judge and an embedder. Offline tests only
cover the availability check and sample assembly; scoring requires keys + the extra.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class RagasSample(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str | None = None


def ragas_available() -> bool:
    """True if the optional `ragas` package is importable."""
    try:
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True


def to_dataset(samples: list[RagasSample]) -> dict[str, list]:
    """Assemble the column-oriented dict Ragas expects (offline-safe)."""
    return {
        "question": [s.question for s in samples],
        "answer": [s.answer for s in samples],
        "contexts": [s.contexts for s in samples],
        "ground_truth": [s.ground_truth or "" for s in samples],
    }


def evaluate_ragas(samples: list[RagasSample], *, llm: Any, embeddings: Any) -> dict[str, float]:
    """Run Ragas faithfulness + context precision. Requires the `ragas` extra + keys."""
    if not ragas_available():
        raise ImportError('Ragas is not installed. Install with: pip install -e ".[eval]"')
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import context_precision, faithfulness

    dataset = Dataset.from_dict(to_dataset(samples))
    result = evaluate(
        dataset, metrics=[faithfulness, context_precision], llm=llm, embeddings=embeddings
    )
    return {name: float(score) for name, score in result.items()}
