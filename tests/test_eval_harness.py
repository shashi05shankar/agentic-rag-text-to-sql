"""Reproducible evaluation harness: scoring, questions, records, resume (offline)."""
from __future__ import annotations

import importlib.util
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.core.embeddings import DeterministicFakeEmbeddings
from rag_multi.evaluation import harness
from rag_multi.generation.pipeline import generate_dataset


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate_dataset(out, seed=42)
    return out


@pytest.fixture(scope="module")
def items(data_dir):
    return harness.load_items(data_dir)


def _lines(*pairs):
    return [SimpleNamespace(description=d, amount=Decimal(a)) for d, a in pairs]


def test_extra_rows_lower_precision_but_not_recall() -> None:
    truth = _lines(("Seat", "21.42"), ("Overage", "16.65"))
    got = _lines(("Seat", "21.42"), ("Overage", "16.65"), ("Subtotal", "38.07"), ("Tax", "3.33"))

    match = harness.match_lines(truth, got, "amount")

    assert harness.prf(match["tp"], match["fp"], match["fn"]) == {
        "precision": 0.5, "recall": 1.0, "f1": pytest.approx(2 / 3)}
    assert [r["description"] for r in match["extra"]] == ["Subtotal", "Tax"]


def test_wrong_description_passes_amount_mode_only() -> None:
    truth, got = _lines(("Seat", "21.42")), _lines(("Banana", "21.42"))

    assert harness.match_lines(truth, got, "amount")["tp"] == 1
    strict = harness.match_lines(truth, got, "amount_description")
    assert (strict["tp"], strict["fp"], strict["fn"]) == (0, 1, 1)


def test_matching_is_one_to_one_and_sign_aware() -> None:
    truth = _lines(("A", "5.00"), ("A", "5.00"))
    assert harness.match_lines(truth, _lines(("A", "5")), "amount")["fn"] == 1
    assert harness.match_lines(truth, _lines(("A", "-5.00")), "amount")["tp"] == 0


def test_failed_document_counts_as_missed(items) -> None:
    summary = harness.summarize_extraction(items, [{"id": items[0].doc_id, "error": "boom"}])

    assert summary["n_scored"] == 0
    assert summary["amount"]["micro"]["recall"] == 0.0
    assert len(summary["failed_or_missing"]) == len(items) == 12


def test_question_set_matches_earlier_sample_counts(items) -> None:
    cases = harness.build_questions(items)

    assert len(cases) == 79
    assert len({c["turns"][0]["question"] for c in cases}) == 17


@pytest.mark.parametrize(("answer", "expected", "result"), [
    ("The total is $41.40 (page 1).", Decimal("41.40"), True),
    ("The total is $141.40.", Decimal("41.40"), False),
    ("New balance: $1,019.02", Decimal("1019.02"), True),
    ("Due on March 30, 2025.", date(2025, 3, 30), True),
    ("Due on 2025-03-31.", date(2025, 3, 30), False),
    ("It is INV-00421.", "INV-0042", False),
    ('The vendor is "NimbusCloud".', "NimbusCloud", True),
])
def test_contains_expected(answer, expected, result) -> None:
    assert harness.contains_expected(answer, expected) is result


class _Model:
    def __init__(self, fail_on: set[int] = frozenset()) -> None:
        self.calls: list[list] = []
        self.fail_on = fail_on

    def invoke(self, messages, **_):
        self.calls.append(list(messages))
        if len(self.calls) in self.fail_on:
            raise RuntimeError("429 rate limit")
        return AIMessage(content=f"answer {len(self.calls)}")


def _index(items):
    return harness.index_documents(items, DeterministicFakeEmbeddings())


def test_qa_records_prompt_chunks_and_filter(items, tmp_path) -> None:
    corpus, documents = _index(items)
    case = harness.build_questions(items)[0]

    harness.run_qa([case], corpus, documents, _Model(), tmp_path / "qa.jsonl")
    (record,) = harness.read_jsonl(tmp_path / "qa.jsonl")

    assert record["prompt"][-1]["content"] == case["turns"][0]["question"]
    assert "Retrieved passages" in record["system_context"]
    wanted = documents[case["doc_id"]].doc_id
    assert record["chunks"] and {c["doc_id"] for c in record["chunks"]} == {wanted}


def test_retried_followup_keeps_history_without_duplicates(items, tmp_path) -> None:
    corpus, documents = _index(items)
    case = harness.build_followups(items)[0]
    model = _Model(fail_on={2})   # the second turn is rate limited once

    harness.run_qa([case], corpus, documents, model, tmp_path / "qa.jsonl",
                   retry={"sleep": lambda _s: None})

    contents = [m.content for m in model.calls[-1][1:]]
    assert contents == [case["turns"][0]["question"], "answer 1", case["turns"][1]["question"]]
    assert [r["turn"] for r in harness.read_jsonl(tmp_path / "qa.jsonl")] == [1, 2]


def test_resume_skips_successes_and_retries_failures(items, tmp_path) -> None:
    corpus, documents = _index(items)
    cases = harness.build_questions(items)[:2]
    out = tmp_path / "qa.jsonl"

    class _Broken(_Model):
        def invoke(self, messages, **_):
            if len(self.calls) == 1:
                self.calls.append(list(messages))
                raise ValueError("bad response")
            return super().invoke(messages)

    harness.run_qa(cases, corpus, documents, _Broken(), out)
    again = _Model()
    harness.run_qa(cases, corpus, documents, again, out)

    assert len(again.calls) == 1
    summary = harness.summarize_qa(cases, harness.read_jsonl(out))["single"]
    assert (summary["n_answered"], summary["n_failed_or_missing"]) == (2, 0)


def test_persistent_quota_error_stops_the_run() -> None:
    def fail():
        raise RuntimeError("429 RESOURCE_EXHAUSTED requests per day")

    with pytest.raises(harness.DailyQuotaExhausted):
        harness.call_with_retry(fail, sleep=lambda _s: None)


def test_errors_are_redacted() -> None:
    fake = "gsk_" + "a1" * 15
    text = harness.describe_error(RuntimeError(f"bad {fake} url?key=SECRETVALUE&x=1"))

    assert fake not in text and "SECRETVALUE" not in text


def _qa_record(i: int) -> dict:
    return {"id": f"q{i}", "suite": "single", "error": None, "question": "Total?",
            "answer": "It is $5 (page 1).", "system_context": "SYSTEM [page 1] $5",
            "chunks": [{"text": "$5"}]}


def test_ragas_keeps_failure_reasons_and_reports_bounds(tmp_path) -> None:
    def score(metric, inputs):
        if metric == "answer_relevancy":
            raise ValueError("judge returned invalid JSON")
        return 1.0 if "(page 1)" in inputs["response"] else 0.5

    out = tmp_path / "ragas.jsonl"
    harness.run_ragas([_qa_record(0)], score, out)
    rows = harness.read_jsonl(out)
    summary = harness.summarize_ragas(2, rows)

    assert any("invalid JSON" in (r["error"] or "") for r in rows)
    assert summary["as_seen"]["faithfulness"]["mean_of_valid"] == 1.0
    assert summary["legacy"]["faithfulness"]["mean_of_valid"] == 0.5
    assert summary["as_seen"]["faithfulness"]["lower_bound_unscored_as_zero"] == 0.5
    assert summary["as_seen"]["answer_relevancy"]["mean_of_valid"] is None


def test_nan_score_is_stored_as_valid_json(tmp_path) -> None:
    out = tmp_path / "ragas.jsonl"
    harness.run_ragas([_qa_record(0)], lambda *_: float("nan"), out)

    assert "NaN," not in out.read_text("utf-8")
    assert all(json.loads(line)["value"] is None for line in out.read_text("utf-8").splitlines())


def _cli():
    spec = importlib.util.spec_from_file_location("eval_rag", PROJECT_ROOT / "scripts" / "eval_rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_dry_run_end_to_end_and_resume_guard(data_dir, tmp_path) -> None:
    cli, run = _cli(), tmp_path / "run"
    argv = ["--dry-run", "--data", str(data_dir), "--run-dir", str(run)]

    assert cli.main(argv) == 0
    summary = json.loads((run / "summary.json").read_text("utf-8"))
    assert summary["dry_run"] and "warning" in summary and summary["complete"]
    assert summary["qa"]["single"]["n_answered"] == 79
    assert summary["qa"]["followup"]["n_answered"] == 24

    assert cli.main(argv) == 0                      # nothing left to do
    assert len(harness.read_jsonl(run / "qa.jsonl")) == 103
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    assert len(manifest["invocations"]) == 2
    assert "ragas" in manifest["invocations"][-1]["packages"]
    assert cli.main([*argv, "--no-summary"]) == 2   # settings changed: refuse to mix


def test_cli_live_without_keys_fails_before_creating_a_run(data_dir, tmp_path) -> None:
    run = tmp_path / "run"

    assert _cli().main(["--data", str(data_dir), "--run-dir", str(run)]) == 2
    assert not run.exists()
