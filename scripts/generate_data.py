"""
Purpose:        CLI entry point to build the synthetic document dataset.
Usage:
    python scripts/generate_data.py --out data/synthetic --seed 42
    python scripts/generate_data.py --statements 5 --invoices 6 --receipts 8
    python scripts/generate_data.py --no-render        # ground-truth JSON only (fast)
Dependencies:   rag_multi.generation.pipeline.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.core.logging import get_logger
from rag_multi.generation.pipeline import generate_dataset

_LOG = get_logger("generate_data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic financial documents.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--statements", type=int, default=3)
    parser.add_argument("--invoices", type=int, default=4)
    parser.add_argument("--receipts", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--no-render", action="store_true",
                        help="Write ground-truth JSON only (skip PDF/PNG).")
    args = parser.parse_args()

    manifest = generate_dataset(
        args.out, seed=args.seed, statements=args.statements,
        invoices=args.invoices, receipts=args.receipts,
        render=not args.no_render, dpi=args.dpi,
    )
    by_type: dict[str, int] = {}
    for e in manifest.entries:
        by_type[e.doc_type.value] = by_type.get(e.doc_type.value, 0) + 1
    _LOG.info("Manifest: %s | breakdown=%s", args.out / "manifest.json", by_type)


if __name__ == "__main__":
    main()
