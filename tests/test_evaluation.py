"""Evaluation harness: golden generation, retrieval recall/MRR, extraction eval, seams."""
from __future__ import annotations

from pathlib import Path

from rag_multi.evaluation.golden import build_golden
from rag_multi.evaluation.extraction_eval import evaluate_extraction
from rag_multi.evaluation.ragas_eval import RagasSample, ragas_available, to_dataset
from rag_multi.evaluation.retrieval_eval import evaluate_retrieval
from rag_multi.evaluation.tracing import tracing_enabled
from rag_multi.generation.generator import generate_records
from rag_multi.generation.persona import load_persona
from rag_multi.generation.pipeline import generate_dataset
from rag_multi.ingestion.schema import ExtractedDocument, ExtractedLine, to_canonical
from rag_multi.rag.vectorstore import RetrievedChunk


# --- golden ----------------------------------------------------------------
def test_build_golden_covers_fee_refund_subscription() -> None:
    docs = [to_canonical(d) for d in
            generate_records(load_persona(), seed=42, statements=1, invoices=2, receipts=2)]
    golden = build_golden(docs)
    policies = {g.expected_policy for g in golden}
    assert "foreign_transaction_fee" in policies
    assert "late_payment_fee" in policies
    assert "refunds_and_chargebacks" in policies
    assert "subscription_renewals" in policies
    assert all(g.question and g.charge_amount is not None for g in golden)


# --- retrieval eval (metric logic, via a stub retriever) -------------------
class _StubRetriever:
    """Returns predetermined sources per query, so recall/MRR are deterministic."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = mapping

    def retrieve_policy(self, query: str, k: int = 4):
        return [
            RetrievedChunk(chunk_id=f"{s}::0", source=s, title=s, heading="h", text="t", score=1.0)
            for s in self._mapping.get(query, [])[:k]
        ]


def test_retrieval_recall_and_mrr() -> None:
    from rag_multi.evaluation.golden import GoldenQA
    from decimal import Decimal

    golden = [
        GoldenQA(doc_id="d1", question="q1", expected_policy="late_payment_fee",
                 charge_description="Late payment fee", charge_amount=Decimal("39.00")),
        GoldenQA(doc_id="d2", question="q2", expected_policy="foreign_transaction_fee",
                 charge_description="FX fee", charge_amount=Decimal("5.49")),
    ]
    stub = _StubRetriever({
        "q1": ["refunds_and_chargebacks", "late_payment_fee"],  # expected at rank 2
        "q2": ["subscription_renewals", "billing_cycle_and_minimum_payment"],  # miss
    })
    report = evaluate_retrieval(stub, golden, k=4)
    assert report.recall_at_k == 0.5           # 1 of 2 found
    assert report.mrr == 0.25                  # (1/2 + 0) / 2


# --- extraction eval (wiring, perfect extractor) ---------------------------
def test_extraction_eval_scores_perfect(tmp_path: Path) -> None:
    generate_dataset(tmp_path, seed=42, statements=0, invoices=0, receipts=1, render=True, dpi=90)
    from rag_multi.generation.models import Manifest, load_document
    import json

    manifest = Manifest.model_validate_json((tmp_path / "manifest.json").read_text("utf-8"))
    entry = manifest.entries[0]
    canonical = to_canonical(load_document(
        json.loads((tmp_path / entry.ground_truth).read_text("utf-8"))))
    png = tmp_path / entry.png

    perfect = ExtractedDocument(
        doc_type=canonical.doc_type, primary_entity=canonical.primary_entity,
        document_date=canonical.document_date, total=canonical.total,
        lines=[ExtractedLine(description=l.description, amount=l.amount) for l in canonical.lines],
    )

    class _Extractor:
        def invoke(self, messages):
            return perfect

    grade = evaluate_extraction([(canonical, png)], extractor=_Extractor())
    assert grade.n_docs == 1
    assert grade.overall_field_accuracy == 1.0


# --- seams -----------------------------------------------------------------
def test_ragas_dataset_assembly_offline() -> None:
    samples = [RagasSample(question="q", answer="a", contexts=["c1", "c2"], ground_truth="g")]
    ds = to_dataset(samples)
    assert ds["question"] == ["q"] and ds["contexts"] == [["c1", "c2"]]
    assert isinstance(ragas_available(), bool)


def test_tracing_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    assert tracing_enabled() is False
