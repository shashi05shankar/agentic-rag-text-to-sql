"""
Purpose:        Reproducible end-to-end evaluation that keeps every raw output.
Responsibilities:
    - Extraction: one-to-one line matching with precision, recall and F1, listing every
      missed and extra row.
    - QA: a fixed question set built from ground truth, answered by the same
      `DocumentQAAgent` + `CorpusIndex` the API uses, recording prompts and chunks.
    - Optional Ragas scoring, one sample at a time, recording the reason for each failure.
    - Append-only JSONL records so an interrupted (quota-limited) run can resume.
Dependencies:   ingestion, agents.document_qa, rag.corpus_index. Models are injected.
                `ragas` is imported only by `build_ragas_scorer`.

Metric names are deliberately explicit: `amount` matching ignores descriptions, and
`contains_expected` is a string check, not a judgement that an answer is fully correct.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable
from uuid import uuid4

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from rag_multi.agents.document_qa import DocumentQAAgent
from rag_multi.core.resilience import is_daily_quota_error, is_rate_limit_error
from rag_multi.documents.ingest import ingest_file
from rag_multi.generation.models import (
    CreditCardStatement,
    Document,
    Invoice,
    Manifest,
    Receipt,
    load_document,
)
from rag_multi.ingestion.extractor import extract_from_image
from rag_multi.ingestion.schema import CanonicalDocument, ExtractedDocument, to_canonical
from rag_multi.rag.corpus_index import CorpusIndex

MATCH_MODES = ("amount", "amount_description")
RAGAS_METRICS = ("faithfulness", "answer_relevancy")
# `as_seen`: the unmodified answer, judged against everything the model was shown.
# `legacy`:  page citations stripped, judged against bare chunks (the method described
#            in the note of the earlier saved report).
RAGAS_VARIANTS = ("as_seen", "legacy")

_SECRET_RE = re.compile(r"(AIza[0-9A-Za-z_\-]{10,}|gsk_[0-9A-Za-z]{10,}|lsv2_[0-9A-Za-z_]{10,})")
_KEY_PARAM_RE = re.compile(r"((?:api[_-]?key|key|token)=)[^&\s'\"]+", re.IGNORECASE)


class DailyQuotaExhausted(RuntimeError):
    """A provider's daily quota is gone: stop now and resume the run later."""


# --------------------------------------------------------------------------- #
# Records on disk
# --------------------------------------------------------------------------- #
def redact(text: str) -> str:
    return _KEY_PARAM_RE.sub(r"\1[REDACTED]", _SECRET_RE.sub("[REDACTED]", text))


def describe_error(exc: BaseException) -> str:
    return redact(f"{type(exc).__name__}: {exc}")[:1000]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str, allow_nan=False) + "\n")


def latest_by_id(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Later records win, so a retried item supersedes its earlier failure."""
    return {r["id"]: r for r in records}


def call_with_retry(fn: Callable[[], Any], *, attempts: int = 3, base_delay: float = 20.0,
                    sleep: Callable[[float], None] = time.sleep) -> Any:
    """Retry rate-limit errors with exponential backoff.

    The daily-quota classifier is broad (it matches any `resource_exhausted`), so a
    matching error is also retried and only treated as exhaustion if it persists.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            transient = is_rate_limit_error(exc) or is_daily_quota_error(exc)
            if not transient:
                raise
            if attempt == attempts:
                if is_daily_quota_error(exc):
                    raise DailyQuotaExhausted(describe_error(exc)) from exc
                raise
            sleep(base_delay * 2 ** (attempt - 1))
    raise ValueError("attempts must be >= 1")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class Item:
    """One evaluation document: typed ground truth plus its rendered files."""

    def __init__(self, truth: Document, pdf: Path | None, png: Path | None) -> None:
        self.truth = truth
        self.canonical: CanonicalDocument = to_canonical(truth)
        self.pdf = pdf
        self.png = png

    @property
    def doc_id(self) -> str:
        return self.truth.doc_id


def load_items(data_dir: Path) -> list[Item]:
    manifest = Manifest.model_validate_json((data_dir / "manifest.json").read_text("utf-8"))
    return [
        Item(
            load_document(json.loads((data_dir / e.ground_truth).read_text("utf-8"))),
            data_dir / e.pdf if e.pdf else None,
            data_dir / e.png if e.png else None,
        )
        for e in manifest.entries
    ]


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def _norm_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _line_key(description: str, amount: Any, mode: str) -> tuple[str, str]:
    cents = str(Decimal(str(amount)).quantize(Decimal("0.01")))
    return (cents, _norm_text(description) if mode == "amount_description" else "")


def match_lines(expected: list[Any], predicted: list[Any], mode: str) -> dict[str, Any]:
    """One-to-one multiset matching: each true row can be claimed by one predicted row."""
    if mode not in MATCH_MODES:
        raise ValueError(f"unknown match mode: {mode!r}")
    remaining = Counter(_line_key(l.description, l.amount, mode) for l in expected)
    extra: list[dict[str, str]] = []
    tp = 0
    for line in predicted:
        key = _line_key(line.description, line.amount, mode)
        if remaining[key] > 0:
            remaining[key] -= 1
            tp += 1
        else:
            extra.append({"description": line.description, "amount": str(line.amount)})
    missed: list[dict[str, str]] = []
    unclaimed = Counter(remaining)
    for line in expected:
        key = _line_key(line.description, line.amount, mode)
        if unclaimed[key] > 0:
            unclaimed[key] -= 1
            missed.append({"description": line.description, "amount": str(line.amount)})
    return {"tp": tp, "fp": len(extra), "fn": len(missed), "extra": extra, "missed": missed}


def prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Precision, recall, F1. `None` means undefined (nothing to divide by)."""
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1}


def score_extraction(expected: CanonicalDocument, got: ExtractedDocument) -> dict[str, Any]:
    result: dict[str, Any] = {
        "fields": {
            "primary_entity": _norm_text(got.primary_entity) == _norm_text(expected.primary_entity),
            "document_date": got.document_date == expected.document_date,
            "total": got.total is not None and Decimal(str(got.total)) == expected.total,
            "doc_type": got.doc_type == expected.doc_type,
            "currency": got.currency.upper() == expected.currency.upper(),
        },
        "n_expected_lines": len(expected.lines),
        "n_extracted_lines": len(got.lines),
    }
    for mode in MATCH_MODES:
        match = match_lines(expected.lines, got.lines, mode)
        result[mode] = {**match, **prf(match["tp"], match["fp"], match["fn"])}
    return result


def run_extraction(items: list[Item], extractor: Any, out: Path, *,
                   retry: dict[str, Any] | None = None) -> None:
    done = {k for k, r in latest_by_id(read_jsonl(out)).items() if not r.get("error")}
    for item in items:
        if item.doc_id in done:
            continue
        record: dict[str, Any] = {"id": item.doc_id, "error": None}
        started = time.perf_counter()
        try:
            if item.png is None:
                raise FileNotFoundError("no rendered PNG for this document")
            got = call_with_retry(
                lambda: extract_from_image(item.png, extractor=extractor), **(retry or {}))
            record["extracted"] = got.model_dump(mode="json")
            record["score"] = score_extraction(item.canonical, got)
        except DailyQuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
            record["error"] = describe_error(exc)
        record["latency_s"] = round(time.perf_counter() - started, 3)
        append_jsonl(out, record)


def summarize_extraction(items: list[Item], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate over ALL requested documents. A failed document counts as all rows
    missed, so an API failure can never raise the headline score."""
    by_id = latest_by_id(records)
    failed = [i.doc_id for i in items if "score" not in by_id.get(i.doc_id, {})]
    summary: dict[str, Any] = {
        "n_documents": len(items),
        "n_scored": len(items) - len(failed),
        "failed_or_missing": failed,
        "n_ground_truth_lines": sum(len(i.canonical.lines) for i in items),
    }
    for mode in MATCH_MODES:
        totals = Counter()
        per_doc: dict[str, list[float]] = {"precision": [], "recall": [], "f1": []}
        for item in items:
            record = by_id.get(item.doc_id, {})
            if "score" in record:
                match = record["score"][mode]
            else:
                match = {"tp": 0, "fp": 0, "fn": len(item.canonical.lines)}
            totals.update({k: match[k] for k in ("tp", "fp", "fn")})
            for name, value in prf(match["tp"], match["fp"], match["fn"]).items():
                per_doc[name].append(value if value is not None else 0.0)
        summary[mode] = {
            "tp": totals["tp"], "fp": totals["fp"], "fn": totals["fn"],
            "micro": prf(totals["tp"], totals["fp"], totals["fn"]),
            "macro": {k: statistics.fmean(v) if v else None for k, v in per_doc.items()},
        }
    scored = [by_id[i.doc_id]["score"] for i in items if i.doc_id not in failed]
    summary["field_accuracy"] = {
        name: sum(s["fields"][name] for s in scored) / len(items)
        for name in (scored[0]["fields"] if scored else ())
    }
    return summary


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def _money(value: Decimal) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def _field_questions(doc: Document) -> list[tuple[str, str, Any]]:
    """(field, question, expected value). Wording and order follow the earlier saved set."""
    if isinstance(doc, Invoice):
        return [
            ("invoice_number", "What is the invoice number?", doc.invoice_number),
            ("vendor", "Who is the vendor?", doc.vendor),
            ("total", "What is the total amount?", doc.total),
            ("tax", "What is the tax amount?", doc.tax),
            ("subtotal", "What is the subtotal?", doc.subtotal),
            ("due_date", "What is the due date?", doc.due_date),
            ("bill_to", "Who is the invoice billed to?", doc.bill_to),
        ]
    if isinstance(doc, Receipt):
        return [
            ("receipt_number", "What is the receipt number?", doc.receipt_number),
            ("vendor", "What is the merchant or vendor name?", doc.vendor),
            ("total", "What is the total amount?", doc.total),
            ("tax", "What is the tax amount?", doc.tax),
            ("payment_method", "What payment method was used?", doc.payment_method),
            ("subtotal", "What is the subtotal?", doc.subtotal),
        ]
    if isinstance(doc, CreditCardStatement):
        return [
            ("new_balance", "What is the new balance?", doc.new_balance),
            ("minimum_payment", "What is the minimum payment due?", doc.minimum_payment),
            ("previous_balance", "What is the previous balance?", doc.previous_balance),
            ("payment_due_date", "What is the payment due date?", doc.payment_due_date),
            ("statement_date", "What is the statement date?", doc.statement_date),
            ("fees", "What are the total fees charged?", doc.fees),
            ("issuer", "Who is the card issuer?", doc.issuer),
        ]
    raise TypeError(f"no questions for {type(doc)!r}")


def build_questions(items: list[Item]) -> list[dict[str, Any]]:
    """Single-turn field lookups, one fresh conversation each."""
    return [
        {"id": f"{item.doc_id}:{name}", "doc_id": item.doc_id, "suite": "single",
         "turns": [{"question": question, "expected": expected}]}
        for item in items
        for name, question, expected in _field_questions(item.truth)
    ]


def build_followups(items: list[Item]) -> list[dict[str, Any]]:
    """Two-turn conversations whose second question depends on the first.

    On one- or two-chunk documents this exercises answer generation with history, NOT
    history-aware retrieval, because retrieval returns the whole document.
    """
    out = []
    for item in items:
        doc = item.truth
        if isinstance(doc, CreditCardStatement):
            turns = [("Who is the card issuer?", doc.issuer),
                     ("What new balance does it report?", doc.new_balance)]
        else:
            turns = [("Who is the vendor?", doc.vendor),
                     ("How much did they charge in total?", doc.total)]
        out.append({"id": f"{item.doc_id}:followup", "doc_id": item.doc_id, "suite": "followup",
                    "turns": [{"question": q, "expected": e} for q, e in turns]})
    return out


def contains_expected(answer: str, expected: Any) -> bool:
    """True if the answer states the expected value (whole-token match)."""
    haystack = " ".join(answer.replace(",", "").replace('"', "").lower().split())
    if isinstance(expected, Decimal):
        needles = [f"{abs(expected):.2f}"]
    elif isinstance(expected, date):
        month = expected.strftime("%B").lower()
        needles = [expected.isoformat(), f"{month} {expected.day} {expected.year}",
                   f"{expected.day} {month} {expected.year}"]
    else:
        needles = [str(expected).replace(",", "").lower()]
    return any(
        re.search(rf"(?<![0-9a-z]){re.escape(n)}(?![0-9a-z]|\.\d)", haystack) for n in needles)


# --------------------------------------------------------------------------- #
# QA run
# --------------------------------------------------------------------------- #
class _RecordingModel:
    def __init__(self, model: Any) -> None:
        self.model = model
        self.last_messages: list[Any] = []

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        self.last_messages = list(messages)
        return self.model.invoke(messages, **kwargs)


class _RecordingView:
    def __init__(self, view: Any) -> None:
        self.view = view
        self.last_hits: list[Any] = []

    def retrieve(self, query: str, k: int = 6) -> list[Any]:
        self.last_hits = self.view.retrieve(query, k=k)
        return self.last_hits


def index_documents(items: list[Item], embeddings: Any, *,
                    extractions: dict[str, ExtractedDocument] | None = None,
                    retry: dict[str, Any] | None = None) -> tuple[CorpusIndex, dict[str, Any]]:
    """Ingest every PDF into ONE collection, so the doc_id filter has real competitors.

    `extractions` supplies the structured summary the API would put in the prompt,
    reusing the extraction stage's output instead of calling the model twice.
    """
    corpus = CorpusIndex.open(embeddings=embeddings, collection_name=f"eval_{uuid4().hex}")
    documents: dict[str, Any] = {}
    for item in items:
        if item.pdf is None:
            raise FileNotFoundError(f"no PDF for {item.doc_id}")
        document, chunks = ingest_file(path=item.pdf, filename=item.pdf.name)
        document.structured = (extractions or {}).get(item.doc_id)
        call_with_retry(lambda: corpus.add(chunks), **(retry or {}))
        documents[item.doc_id] = document
    return corpus, documents


def run_qa(cases: list[dict[str, Any]], corpus: CorpusIndex, documents: dict[str, Any],
           model: Any, out: Path, *, retry: dict[str, Any] | None = None) -> None:
    done = {k for k, r in latest_by_id(read_jsonl(out)).items() if not r.get("error")}
    for case in cases:
        # A conversation is repeated from turn 1 unless every turn succeeded.
        ids = [f"{case['id']}#{n}" for n in range(1, len(case["turns"]) + 1)]
        if all(i in done for i in ids):
            continue
        document = documents[case["doc_id"]]
        view = _RecordingView(corpus.view(document.doc_id))
        recorder = _RecordingModel(model)
        agent = DocumentQAAgent(recorder, view, document)
        history: list[Any] = []   # messages from this conversation's successful turns
        for number, (record_id, turn) in enumerate(zip(ids, case["turns"]), start=1):
            record: dict[str, Any] = {
                "id": record_id, "suite": case["suite"], "doc_id": case["doc_id"],
                "turn": number, "question": turn["question"],
                "expected": str(turn["expected"]), "error": None,
            }

            def ask() -> Any:
                # A fresh checkpointer per attempt would erase history, and reusing a
                # thread after a failure would duplicate the question. So replay the
                # earlier turns' state into a new thread for every attempt.
                agent.checkpointer = MemorySaver()
                thread = uuid4().hex
                if history:
                    graph = agent._build_graph([], checkpointer=agent.checkpointer)
                    graph.update_state({"configurable": {"thread_id": thread}},
                                       {"messages": history}, as_node="generate")
                answer = agent.answer(turn["question"], thread_id=thread)
                graph = agent._build_graph([], checkpointer=agent.checkpointer)
                state = graph.get_state({"configurable": {"thread_id": thread}}).values
                return answer, state["messages"]

            try:
                answer, history = call_with_retry(ask, **(retry or {}))
            except DailyQuotaExhausted:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
                record["error"] = describe_error(exc)
                append_jsonl(out, record)
                break
            record.update(
                answer=answer.answer,
                contains_expected=contains_expected(answer.answer, turn["expected"]),
                confidence=answer.confidence,
                latency_s=answer.processing_time_s,
                chunks=[h.model_dump() for h in view.last_hits],
                document_chunk_count=document.chunk_count,
                prompt=[{"role": m.type, "content": str(m.content)}
                        for m in recorder.last_messages],
                system_context=next((str(m.content) for m in recorder.last_messages
                                     if isinstance(m, SystemMessage)), ""),
            )
            append_jsonl(out, record)


def summarize_qa(cases: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = latest_by_id(records)
    summary: dict[str, Any] = {}
    for suite in sorted({c["suite"] for c in cases}):
        ids = [f"{c['id']}#{n}" for c in cases if c["suite"] == suite
               for n in range(1, len(c["turns"]) + 1)]
        answered = [by_id[i] for i in ids if i in by_id and not by_id[i].get("error")]
        correct = sum(r["contains_expected"] for r in answered)
        latencies = [r["latency_s"] for r in answered]
        summary[suite] = {
            "n_planned": len(ids),
            "n_answered": len(answered),
            "n_failed_or_missing": len(ids) - len(answered),
            "n_contains_expected": correct,
            "rate_over_planned": correct / len(ids) if ids else None,
            "whole_document_retrieved": sum(
                len(r["chunks"]) == r["document_chunk_count"] for r in answered),
            "median_latency_s": statistics.median(latencies) if latencies else None,
        }
    return summary


# --------------------------------------------------------------------------- #
# Ragas
# --------------------------------------------------------------------------- #
_CITATION_RE = re.compile(r"\s*\(\s*(?:see\s+)?(?:page|p\.)\s*\d+[^)]*\)", re.IGNORECASE)


def strip_page_citations(answer: str) -> str:
    """Remove parenthesised page citations only; other wording is left untouched."""
    return _CITATION_RE.sub("", answer).strip()


def ragas_inputs(record: dict[str, Any], variant: str) -> dict[str, Any]:
    if variant == "as_seen":
        # The whole system message: instructions, structured summary, tagged passages.
        return {"user_input": record["question"], "response": record["answer"],
                "retrieved_contexts": [record["system_context"]]}
    if variant == "legacy":
        return {"user_input": record["question"],
                "response": strip_page_citations(record["answer"]),
                "retrieved_contexts": [c["text"] for c in record["chunks"]]}
    raise ValueError(f"unknown Ragas variant: {variant!r}")


def build_ragas_scorer(llm: Any, embeddings: Any, *,
                       strictness: int) -> Callable[[str, dict[str, Any]], float]:
    """Return `score(metric_name, inputs) -> float` backed by the installed Ragas."""
    import asyncio

    from ragas import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    judge = LangchainLLMWrapper(llm)
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": ResponseRelevancy(
            llm=judge, embeddings=LangchainEmbeddingsWrapper(embeddings),
            strictness=strictness),
    }
    loop = asyncio.new_event_loop()

    def score(name: str, inputs: dict[str, Any]) -> float:
        return float(loop.run_until_complete(
            metrics[name].single_turn_ascore(SingleTurnSample(**inputs))))

    return score


def run_ragas(qa_records: list[dict[str, Any]], score: Callable[[str, dict[str, Any]], float],
              out: Path, *, variants: Iterable[str] = RAGAS_VARIANTS,
              retry: dict[str, Any] | None = None) -> None:
    """Score single-turn answers only: a follow-up judged without history is meaningless."""
    done = {k for k, r in latest_by_id(read_jsonl(out)).items() if r.get("value") is not None}
    for record in latest_by_id(qa_records).values():
        if record.get("error") or record["suite"] != "single":
            continue
        for variant in variants:
            inputs = ragas_inputs(record, variant)
            for metric in RAGAS_METRICS:
                key = f"{record['id']}|{variant}|{metric}"
                if key in done:
                    continue
                row: dict[str, Any] = {
                    "id": key, "qa_id": record["id"], "variant": variant, "metric": metric,
                    "value": None, "error": None, "judged_inputs": inputs,
                }
                try:
                    value = call_with_retry(lambda: score(metric, inputs), **(retry or {}))
                    if math.isnan(value):
                        row["error"] = "metric returned NaN (no reason supplied by Ragas)"
                    else:
                        row["value"] = value
                except DailyQuotaExhausted:
                    raise
                except Exception as exc:  # noqa: BLE001 - the reason is the point
                    row["error"] = describe_error(exc)
                append_jsonl(out, row)


def summarize_ragas(n_planned: int, records: list[dict[str, Any]],
                    variants: Iterable[str] = RAGAS_VARIANTS) -> dict[str, Any]:
    rows = latest_by_id(records).values()
    summary: dict[str, Any] = {}
    for variant in variants:
        summary[variant] = {}
        for metric in RAGAS_METRICS:
            values = [r["value"] for r in rows
                      if r["variant"] == variant and r["metric"] == metric
                      and r["value"] is not None]
            summary[variant][metric] = {
                "n_planned": n_planned,
                "n_valid": len(values),
                "n_unscored": n_planned - len(values),
                "mean_of_valid": statistics.fmean(values) if values else None,
                # A bound, not an estimate: what the mean would be if every gap were 0.
                "lower_bound_unscored_as_zero": sum(values) / n_planned if n_planned else None,
            }
    return summary
