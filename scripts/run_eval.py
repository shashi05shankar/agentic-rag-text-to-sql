"""
Purpose:        Run the evaluation harness and write a consolidated report.
Usage:
    python scripts/run_eval.py                 # retrieval recall (+ extraction if GROQ set)
    python scripts/run_eval.py --k 3
Dependencies:   evaluation.*, rag.retriever, api.catalog (dataset loading).

Retrieval recall needs GOOGLE_API_KEY (Gemini embeddings) to be meaningful; extraction
accuracy needs GROQ_API_KEY. Each section is skipped with a warning if its key is absent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_multi.api.catalog import Catalog
from rag_multi.core.config import PROJECT_ROOT
from rag_multi.core.embeddings import embeddings_available
from rag_multi.core.logging import get_logger
from rag_multi.core.vision import vision_available
from rag_multi.evaluation.extraction_eval import evaluate_extraction
from rag_multi.evaluation.golden import build_golden
from rag_multi.evaluation.retrieval_eval import evaluate_retrieval
from rag_multi.evaluation.tracing import tracing_status
from rag_multi.generation.models import Manifest, load_document
from rag_multi.ingestion.extractor import build_extractor
from rag_multi.ingestion.schema import to_canonical
from rag_multi.rag.retriever import DEFAULT_INDEX_DIR, PolicyRetriever

_LOG = get_logger("run_eval")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG_MULTI evaluation harness.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--report", type=Path,
                        default=PROJECT_ROOT / "data" / "reports" / "eval.json")
    parser.add_argument("--no-extraction", action="store_true",
                        help="Skip the (quota-heavy) vision extraction accuracy pass.")
    args = parser.parse_args()

    _LOG.info(tracing_status())
    catalog = Catalog.load(args.data)
    canonicals = catalog.all()
    golden = build_golden(canonicals)
    _LOG.info("Loaded %d documents; built %d golden Q&A items", len(canonicals), len(golden))

    report: dict[str, object] = {"n_documents": len(canonicals), "n_golden": len(golden)}

    # -- Retrieval recall@k -------------------------------------------------
    if embeddings_available():
        retriever = PolicyRetriever.open(persist_dir=args.index)
        if retriever.size == 0:
            _LOG.warning("Policy index is empty — run scripts/build_index.py first.")
        else:
            rr = evaluate_retrieval(retriever, golden, k=args.k)
            report["retrieval"] = {"recall_at_k": rr.recall_at_k, "mrr": rr.mrr, "k": rr.k, "n": rr.n}
            _LOG.info("Retrieval: recall@%d=%.3f | MRR=%.3f (n=%d)",
                      rr.k, rr.recall_at_k, rr.mrr, rr.n)
    else:
        _LOG.warning("GOOGLE_API_KEY not set — skipping retrieval eval (needs Gemini embeddings).")

    # -- Field-extraction accuracy -----------------------------------------
    if args.no_extraction:
        _LOG.info("Skipping extraction eval (--no-extraction).")
    elif vision_available():
        manifest = Manifest.model_validate_json((args.data / "manifest.json").read_text("utf-8"))
        pairs = []
        for entry in manifest.entries:
            if not entry.png:
                continue
            doc = load_document(json.loads((args.data / entry.ground_truth).read_text("utf-8")))
            pairs.append((to_canonical(doc), args.data / entry.png))
        grade = evaluate_extraction(pairs, extractor=build_extractor())
        report["extraction"] = {
            "field_accuracy": grade.overall_field_accuracy,
            "per_field": grade.per_field_accuracy,
            "line_amount_recall": grade.mean_line_amount_recall,
            "n": grade.n_docs,
        }
        _LOG.info("Extraction: field-accuracy=%.3f | line-recall=%.3f (n=%d)",
                  grade.overall_field_accuracy, grade.mean_line_amount_recall, grade.n_docs)
    else:
        _LOG.warning("GROQ_API_KEY not set — skipping extraction eval.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _LOG.info("Wrote %s", args.report)


if __name__ == "__main__":
    main()
