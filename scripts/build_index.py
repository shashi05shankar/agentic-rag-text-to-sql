"""
Purpose:        Build the persistent Chroma policy index from the knowledge corpus.
Usage:
    python scripts/build_index.py                 # uses configured embeddings (Gemini)
    RAG_MULTI_EMBEDDINGS__PROVIDER=fake python scripts/build_index.py   # offline smoke
Dependencies:   rag.chunking, rag.vectorstore, core.embeddings.

Note: the real (semantic) index requires GOOGLE_API_KEY for Gemini embeddings. The `fake`
provider builds a non-semantic index for plumbing checks only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rag_multi.core.config import PROJECT_ROOT, get_settings
from rag_multi.core.embeddings import EmbeddingsUnavailableError, build_embeddings
from rag_multi.core.logging import get_logger
from rag_multi.rag.chunking import DEFAULT_POLICY_DIR, load_policy_chunks
from rag_multi.rag.retriever import DEFAULT_INDEX_DIR
from rag_multi.rag.vectorstore import PolicyIndex

_LOG = get_logger("build_index")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Chroma policy index.")
    parser.add_argument("--policies", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--probe", type=str, default="why was I charged a foreign transaction fee?",
                        help="Optional query to sanity-check retrieval after building.")
    args = parser.parse_args()

    chunks = load_policy_chunks(args.policies)
    _LOG.info("Loaded %d policy chunks from %s", len(chunks), args.policies)
    if not chunks:
        _LOG.error("No policy chunks found — nothing to index.")
        return

    settings = get_settings()
    try:
        embeddings = build_embeddings(settings=settings)
    except EmbeddingsUnavailableError as exc:
        _LOG.warning("%s", exc)
        _LOG.warning("Set GOOGLE_API_KEY, or run with RAG_MULTI_EMBEDDINGS__PROVIDER=fake.")
        return

    index = PolicyIndex.open(persist_dir=args.out, embeddings=embeddings)
    added = index.add(chunks)
    _LOG.info("Indexed %d chunks (provider=%s) at %s",
              added, settings.embeddings.provider, args.out)

    if args.probe:
        hits = index.retrieve(args.probe, k=3)
        _LOG.info("Probe %r -> %d hits", args.probe, len(hits))
        for h in hits:
            _LOG.info("  %.3f  %s", h.score, h.citation())


if __name__ == "__main__":
    main()
