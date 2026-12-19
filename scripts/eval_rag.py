"""
Purpose:        Run the reproducible evaluation and keep every raw output.
Usage:
    python scripts/eval_rag.py --dry-run                 # offline plumbing check, no keys
    python scripts/eval_rag.py --stages extraction       # needs GOOGLE_API_KEY
    python scripts/eval_rag.py --stages extraction qa    # + GROQ_API_KEY
    python scripts/eval_rag.py                           # + Ragas: pip install -e ".[eval]"
    python scripts/eval_rag.py --run-dir <previous run>  # resume after a quota stop

A live run sends the evaluation documents to Google (images, embeddings) and Groq (text),
and uses API quota. Each run writes to its own directory; earlier reports are not touched.

Output files in the run directory:
    manifest.json    models, settings, file hashes; commit and versions per invocation
    extraction.jsonl raw extracted JSON + matched, missed and extra rows per document
    qa.jsonl         prompt, retrieved chunks, answer and check result per turn
    ragas.jsonl      score or failure reason per sample, variant and metric
    summary.json     aggregates, recomputed from the files above
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from rag_multi.core.config import PROJECT_ROOT, get_settings
from rag_multi.core.logging import get_logger
from rag_multi.evaluation import harness
from rag_multi.ingestion import extractor as extractor_module
from rag_multi.ingestion.schema import ExtractedDocument

_LOG = get_logger("eval_rag")
_STAGES = ("extraction", "qa", "ragas")
_PACKAGES = ("langchain-core", "langchain-google-genai", "langchain-groq", "google-genai",
             "groq", "langgraph", "chromadb", "pydantic", "pymupdf", "ragas")
# Settings that change results. A resumed run must match all of them.
_FROZEN = ("dry_run", "models", "judge_model", "relevancy_strictness", "dataset_sha256",
           "code_sha256", "with_summary", "suites")


# --------------------------------------------------------------------------- #
# Offline stand-ins (dry run only)
# --------------------------------------------------------------------------- #
class _EchoExtractor:
    """Returns ground truth. Proves the plumbing; its scores are meaningless."""

    def __init__(self, items: list[harness.Item]) -> None:
        self._queue = [i.canonical for i in items if i.png is not None]

    def invoke(self, _messages: Any) -> ExtractedDocument:
        doc = self._queue.pop(0)
        return ExtractedDocument(
            doc_type=doc.doc_type, primary_entity=doc.primary_entity,
            document_date=doc.document_date, total=doc.total, currency=doc.currency,
            lines=[{"description": l.description, "amount": l.amount} for l in doc.lines])


class _PlaceholderModel:
    def invoke(self, _messages: Any, **_: Any) -> Any:
        from langchain_core.messages import AIMessage

        return AIMessage(content="[DRY RUN] no model was called")


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode()
                      if path.is_relative_to(PROJECT_ROOT) else path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n")
                      if path.suffix in {".py", ".json", ".yaml"} else path.read_bytes())
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _build_manifest(args: argparse.Namespace, data: Path) -> dict[str, Any]:
    settings = get_settings()
    status = _git("status", "--porcelain")
    data_files = [p for p in data.rglob("*") if p.is_file()]
    code_files = list((PROJECT_ROOT / "src" / "rag_multi").rglob("*.py")) + [Path(__file__)]
    return {
        "dry_run": args.dry_run,
        "python": platform.python_version(),
        "packages": _versions(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "code_sha256": _sha256(code_files),
        "dataset_dir": str(data),
        "dataset_sha256": _sha256(data_files),
        "models": {"vision": settings.vision.model_dump(), "llm": settings.llm.model_dump(),
                   "embeddings": settings.embeddings.model_dump()},
        "judge_model": args.judge_model,
        "relevancy_strictness": args.relevancy_strictness,
        "with_summary": not args.no_summary,
        "suites": args.suites,
        "extraction_prompt": {"system": extractor_module._SYSTEM_PROMPT,
                              "user": extractor_module._USER_PROMPT},
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reproducible extraction + QA evaluation.")
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    p.add_argument("--run-dir", type=Path, default=None,
                   help="Existing run to resume, or a new directory.")
    p.add_argument("--stages", nargs="+", choices=_STAGES, default=list(_STAGES))
    p.add_argument("--suites", nargs="+", choices=("single", "followup"),
                   default=["single", "followup"])
    p.add_argument("--no-summary", action="store_true",
                   help="Leave the structured summary out of QA prompts.")
    p.add_argument("--judge-model", default="llama-3.1-8b-instant", help="Groq model id.")
    p.add_argument("--relevancy-strictness", type=int, default=1,
                   help="Questions Ragas generates per answer (Ragas' own default is 3). "
                        "Recorded in the manifest; scores differ between settings.")
    p.add_argument("--retry-delay", type=float, default=20.0)
    p.add_argument("--dry-run", action="store_true",
                   help="Offline stand-ins for all models. Skips Ragas.")
    return p.parse_args(argv)


def _preflight(stages: list[str]) -> list[str]:
    """Report every missing requirement before any quota is spent."""
    from rag_multi.core.embeddings import embeddings_available
    from rag_multi.core.llm import chat_model_available
    from rag_multi.core.vision import vision_available

    problems = []
    if ("extraction" in stages) and not vision_available():
        problems.append("GOOGLE_API_KEY is required for extraction.")
    if "qa" in stages:
        if not embeddings_available():
            problems.append("GOOGLE_API_KEY is required for embeddings.")
        if get_settings().embeddings.provider == "fake":
            problems.append("embeddings.provider=fake is only valid with --dry-run.")
        if not chat_model_available():
            problems.append("GROQ_API_KEY is required for QA.")
    if "ragas" in stages:
        try:
            import ragas  # noqa: F401
        except ImportError:
            problems.append('Ragas is not installed: pip install -e ".[eval]" '
                            "(or leave 'ragas' out of --stages).")
        if not (chat_model_available() and embeddings_available()):
            problems.append("Both API keys are required for Ragas.")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    stages = [s for s in args.stages if not (args.dry_run and s == "ragas")]
    data = args.data.resolve()
    items = harness.load_items(data)
    if not items:
        _LOG.error("No documents in %s", data)
        return 2

    if not args.dry_run:
        problems = _preflight(stages)
        if problems:
            for problem in problems:
                _LOG.error(problem)
            return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.run_dir or (PROJECT_ROOT / "data" / "reports" / "runs"
                               / (stamp + ("_dryrun" if args.dry_run else "")))
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = _build_manifest(args, data)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text("utf-8"))
        changed = [k for k in _FROZEN if previous.get(k) != manifest[k]]
        if changed:
            _LOG.error("Cannot resume %s: these changed since it started: %s. "
                       "Start a new run so results are not mixed.", run_dir, ", ".join(changed))
            return 2
    else:
        previous = {**manifest, "started_utc": stamp, "invocations": []}
    # Logged per invocation: a resume may add a stage after installing a package
    # (for example Ragas), and the versions actually used must be on record.
    previous["invocations"].append({
        "utc": stamp, "stages": stages,
        **{k: manifest[k] for k in ("python", "packages", "git_commit", "git_dirty")},
    })
    manifest_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")

    extraction_path = run_dir / "extraction.jsonl"
    qa_path = run_dir / "qa.jsonl"
    ragas_path = run_dir / "ragas.jsonl"
    retry = {"base_delay": args.retry_delay}
    builders = {"single": harness.build_questions, "followup": harness.build_followups}
    cases = [case for suite in args.suites for case in builders[suite](items)]
    exit_code = 0

    try:
        if "extraction" in stages:
            if args.dry_run:
                done = harness.latest_by_id(harness.read_jsonl(extraction_path))
                extractor: Any = _EchoExtractor([i for i in items if i.doc_id not in done])
            else:
                extractor = extractor_module.build_extractor()
            harness.run_extraction(items, extractor, extraction_path, retry=retry)

        if "qa" in stages:
            extractions = {
                key: ExtractedDocument.model_validate(r["extracted"])
                for key, r in harness.latest_by_id(harness.read_jsonl(extraction_path)).items()
                if "extracted" in r
            }
            if not args.no_summary and len(extractions) < len(items):
                _LOG.error("QA needs a successful extraction for all %d documents (have %d). "
                           "Run the extraction stage in this run dir, or use --no-summary.",
                           len(items), len(extractions))
                return _finish(run_dir, manifest, items, cases, 1)
            if args.dry_run:
                from rag_multi.core.embeddings import DeterministicFakeEmbeddings

                embeddings: Any = DeterministicFakeEmbeddings()
                model: Any = _PlaceholderModel()
            else:
                from rag_multi.core.embeddings import build_embeddings
                from rag_multi.core.llm import build_chat_model

                embeddings = build_embeddings()
                model = build_chat_model()   # one instance, so its rate limiter is shared
            corpus, documents = harness.index_documents(
                items, embeddings, extractions=None if args.no_summary else extractions,
                retry=retry)
            harness.run_qa(cases, corpus, documents, model, qa_path, retry=retry)

        if "ragas" in stages:
            from rag_multi.core.embeddings import build_embeddings
            from rag_multi.core.llm import build_chat_model

            scorer = harness.build_ragas_scorer(
                build_chat_model(model=args.judge_model), build_embeddings(),
                strictness=args.relevancy_strictness)
            harness.run_ragas(harness.read_jsonl(qa_path), scorer, ragas_path, retry=retry)
    except harness.DailyQuotaExhausted as exc:
        _LOG.error("Quota exhausted: %s", exc)
        _LOG.error("Resume later with: --run-dir \"%s\" (same other options)", run_dir)
        exit_code = 3

    return _finish(run_dir, manifest, items, cases, exit_code)


def _finish(run_dir: Path, manifest: dict[str, Any], items: list[harness.Item],
            cases: list[dict[str, Any]], exit_code: int) -> int:
    """Write the summary from what is on disk, including after a partial run."""
    summary: dict[str, Any] = {"dry_run": manifest["dry_run"]}
    if manifest["dry_run"]:
        summary["warning"] = "DRY RUN: stand-in models. None of these numbers is a result."
    extraction = harness.read_jsonl(run_dir / "extraction.jsonl")
    if extraction:
        summary["extraction"] = harness.summarize_extraction(items, extraction)
    qa = harness.read_jsonl(run_dir / "qa.jsonl")
    if qa:
        summary["qa"] = harness.summarize_qa(cases, qa)
    ragas = harness.read_jsonl(run_dir / "ragas.jsonl")
    if ragas:
        planned = sum(len(c["turns"]) for c in cases if c["suite"] == "single")
        summary["ragas"] = harness.summarize_ragas(planned, ragas)
    incomplete = (
        summary.get("extraction", {}).get("failed_or_missing")
        or any(s["n_failed_or_missing"] for s in summary.get("qa", {}).values())
        or any(m["n_unscored"] for v in summary.get("ragas", {}).values() for m in v.values())
    )
    summary["complete"] = exit_code == 0 and not incomplete
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    _LOG.info("Run directory: %s", run_dir)
    return exit_code or (1 if incomplete else 0)


if __name__ == "__main__":
    sys.exit(main())
