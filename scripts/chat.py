"""
Purpose:        CLI to ask the agent why a charge appears on a specific document.
Usage:
    python scripts/chat.py --doc-id stmt-0014 \
        --question "Why was I charged a foreign transaction fee?"
Dependencies:   agents.ChargeExplainer, warehouse, rag.retriever, generation.models.

Requires GROQ_API_KEY (agent reasoning) and GOOGLE_API_KEY (policy retrieval embeddings).
Everything is wired offline-first; only the live model/embeddings calls need keys.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_multi.agents.agent import ChargeExplainer
from rag_multi.core.config import PROJECT_ROOT
from rag_multi.core.llm import chat_model_available
from rag_multi.core.logging import get_logger
from rag_multi.generation.models import Manifest, load_document
from rag_multi.ingestion.schema import CanonicalDocument, to_canonical
from rag_multi.rag.retriever import DEFAULT_INDEX_DIR, PolicyRetriever
from rag_multi.warehouse.store import Warehouse

_LOG = get_logger("chat")


def _load_canonicals(data_dir: Path) -> dict[str, CanonicalDocument]:
    manifest = Manifest.model_validate_json((data_dir / "manifest.json").read_text("utf-8"))
    out: dict[str, CanonicalDocument] = {}
    for entry in manifest.entries:
        doc = load_document(json.loads((data_dir / entry.ground_truth).read_text("utf-8")))
        out[doc.doc_id] = to_canonical(doc)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a charge on a document.")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()

    canonicals = _load_canonicals(args.data)
    document = canonicals.get(args.doc_id)
    if document is None:
        _LOG.error("doc-id %r not found. Available: %s", args.doc_id, ", ".join(sorted(canonicals)))
        return

    if not chat_model_available():
        _LOG.warning("GROQ_API_KEY not set — cannot run the agent. Add it to .env.")
        return

    with Warehouse.open() as warehouse:
        if warehouse.count() == 0:
            warehouse.load_dataset(canonicals.values())
        retriever = PolicyRetriever.open(persist_dir=args.index)
        agent = ChargeExplainer.build(warehouse=warehouse, retriever=retriever)
        result = agent.explain(args.question, document=document)

    print("\n=== Answer ===")
    print(result.answer)
    print("\nTools used:", ", ".join(result.tools_used) or "(none)")
    print("Citations:", ", ".join(result.citations) or "(none)")


if __name__ == "__main__":
    main()
