"""The evaluation harness: scoring, aggregation, reports and threshold checks."""
import json
from types import SimpleNamespace

import pytest

import main
from evals import evaluate as ev
from evals.stub_model import StubGeminiClient, classify_message, extract_message

CASES = ev.load_benchmark()
BY_MESSAGE = {case["message"]: case for case in CASES}
HIGH_CASES = sum(1 for case in CASES if case["expected"]["urgency"] == "High")


class ScriptedClient:
    """Fake Gemini client whose answer is decided by a function of the customer message."""

    def __init__(self, responder):
        self._responder = responder
        self.models = self

    def generate_content(self, *, model, contents, config):
        answer = self._responder(extract_message(contents))
        if isinstance(answer, BaseException):
            raise answer
        return SimpleNamespace(text=answer)


def answer_for(case, **overrides):
    """JSON for the right answer to a case, with optional deliberate mistakes."""
    expected = case["expected"]
    ticket = {
        "customer_name": expected["customer_name"] or "Unknown",
        "category": expected["category"],
        "urgency": expected["urgency"],
        "summary": "Short summary of the customer message",
        "suggested_reply": "Hello, thank you for contacting us about " + " and ".join(case.get("reply_any_of", [])),
    }
    ticket.update(overrides)
    return json.dumps(ticket)


def perfect(message):
    return answer_for(BY_MESSAGE[message])


def test_a_perfect_model_scores_one_on_every_metric():
    report = ev.evaluate(CASES, main, client=ScriptedClient(perfect))
    metrics = report["metrics"]
    assert metrics["cases"] == len(CASES)
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["contract_valid_rate"] == 1.0
    assert metrics["storage_consistency_rate"] == 1.0
    assert metrics["category_accuracy"] == 1.0
    assert metrics["urgency_accuracy"] == 1.0
    assert metrics["name_accuracy"] == 1.0
    assert metrics["summary_within_limit_rate"] == 1.0
    assert metrics["reply_topic_hit_rate"] == 1.0
    assert metrics["escalation"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "tp": HIGH_CASES,
        "fp": 0,
        "fn": 0,
        "tn": len(CASES) - HIGH_CASES,
    }
    assert report["failures"] == []


def test_messages_the_model_cannot_handle_are_reported_as_failures():
    broken = CASES[0]["message"]

    def responder(message):
        return "not json" if message == broken else perfect(message)

    report = ev.evaluate(CASES, main, client=ScriptedClient(responder))
    metrics = report["metrics"]
    assert metrics["scored"] == len(CASES) - 1
    assert metrics["json_valid_rate"] == round((len(CASES) - 1) / len(CASES), 4)
    assert metrics["category_accuracy"] == 1.0
    assert [failure["id"] for failure in report["failures"]] == [CASES[0]["id"]]
    assert "no structured output" in report["failures"][0]["reasons"][0]
    failed = report["cases"][0]
    assert failed["predicted"] is None
    assert failed["error"]


def test_wrong_labels_reduce_accuracy_by_the_expected_amount():
    wrong = {case["message"] for case in CASES[:3]}

    def responder(message):
        case = BY_MESSAGE[message]
        if message in wrong:
            other = "General" if case["expected"]["category"] != "General" else "Billing"
            return answer_for(case, category=other)
        return answer_for(case)

    report = ev.evaluate(CASES, main, client=ScriptedClient(responder))
    assert report["metrics"]["category_accuracy"] == round((len(CASES) - 3) / len(CASES), 4)
    assert report["metrics"]["urgency_accuracy"] == 1.0
    assert [failure["id"] for failure in report["failures"]] == [case["id"] for case in CASES[:3]]


def test_escalation_metrics_follow_the_routing_decisions():
    always_high = ev.evaluate(
        CASES, main, client=ScriptedClient(lambda message: answer_for(BY_MESSAGE[message], urgency="High"))
    )["metrics"]["escalation"]
    assert always_high["tp"] == HIGH_CASES
    assert always_high["fp"] == len(CASES) - HIGH_CASES
    assert always_high["fn"] == 0
    assert always_high["recall"] == 1.0
    assert always_high["precision"] == round(HIGH_CASES / len(CASES), 4)

    never_high = ev.evaluate(
        CASES, main, client=ScriptedClient(lambda message: answer_for(BY_MESSAGE[message], urgency="Low"))
    )["metrics"]["escalation"]
    assert never_high["tp"] == 0
    assert never_high["fn"] == HIGH_CASES
    assert never_high["fp"] == 0
    assert never_high["precision"] == 0.0
    assert never_high["recall"] == 0.0
    assert never_high["f1"] == 0.0


def test_contract_violations_are_listed():
    def responder(message):
        return answer_for(
            BY_MESSAGE[message],
            category="Payments",
            summary=" ".join(["word"] * 20),
            suggested_reply="",
        )

    report = ev.evaluate(CASES, main, client=ScriptedClient(responder))
    violations = report["cases"][0]["violations"]
    assert any("category outside the allowed set" in problem for problem in violations)
    assert any("summary is 20 words" in problem for problem in violations)
    assert any("suggested_reply is empty" in problem for problem in violations)
    assert report["metrics"]["contract_valid_rate"] == 0.0


def test_thresholds_flag_a_weak_model():
    report = ev.evaluate(
        CASES,
        main,
        client=ScriptedClient(lambda message: answer_for(BY_MESSAGE[message], category="General", urgency="Low")),
    )
    metrics = report["metrics"]
    checks = ev.check_thresholds({**metrics, "escalation_f1": metrics["escalation"]["f1"]}, ev.DEFAULT_THRESHOLDS)
    failed = {check["metric"] for check in checks if not check["passed"]}
    assert failed == {"category_accuracy", "urgency_accuracy", "escalation_f1"}


def test_reports_are_written_as_json_and_markdown(tmp_path):
    report = ev.evaluate(CASES[:5], main, client=ScriptedClient(perfect))
    metrics = report["metrics"]
    report["thresholds"] = ev.check_thresholds(
        {**metrics, "escalation_f1": metrics["escalation"]["f1"]}, ev.DEFAULT_THRESHOLDS
    )
    json_path, markdown_path = ev.write_reports(report, tmp_path)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["metrics"]["cases"] == 5
    assert loaded["metadata"]["mode"] == "offline"

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Evaluation report" in markdown
    assert "## Thresholds" in markdown
    assert "| bill-001 |" in markdown


def test_evaluation_runs_in_a_throwaway_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ev.evaluate(CASES[:3], main, client=StubGeminiClient())
    assert not (tmp_path / "tickets.db").exists()


def test_storage_defaults_count_as_consistent(workdir, monkeypatch):
    monkeypatch.setattr(main, "client", ScriptedClient(lambda message: json.dumps({"customer_name": "Ada"})))
    outcome = ev.run_case(main, CASES[0])
    assert outcome["ticket"] == {"customer_name": "Ada"}
    assert outcome["escalated"] is False
    assert outcome["stored_ok"] is True


def test_a_model_reply_that_is_not_an_object_counts_as_no_output(workdir, monkeypatch):
    monkeypatch.setattr(main, "client", ScriptedClient(lambda message: '[["category", "Billing"]]'))
    outcome = ev.run_case(main, CASES[0])
    assert outcome["ticket"] is None
    assert outcome["error"]
    assert outcome["stored_ok"] is False


def test_validate_ticket_accepts_a_well_formed_ticket(ticket):
    assert ev.validate_ticket(ticket) == []


def test_validate_ticket_reports_missing_keys_and_wrong_types():
    problems = ev.validate_ticket({"customer_name": 7, "category": "Billing", "urgency": "High", "summary": ""})
    assert "missing key: suggested_reply" in problems
    assert "customer_name is not a string" in problems
    assert "summary is empty" in problems


def test_validate_ticket_rejects_a_non_object():
    assert ev.validate_ticket(["not", "a", "dict"]) == ["result is not a JSON object"]


def test_name_matching_ignores_titles_case_and_missing_surnames():
    assert ev.name_matches("Oluwaseun Adeyemi-Balogun", "Dr. Oluwaseun Adeyemi-Balogun")
    assert ev.name_matches("Chinedu Okafor", "chinedu")
    assert not ev.name_matches("Chinedu Okafor", "Chinedu Eze")
    assert not ev.name_matches("Chinedu", "Unknown")
    assert not ev.name_matches("Chinedu", None)


def test_stub_model_answers_every_benchmark_message_within_the_contract():
    for case in CASES:
        assert ev.validate_ticket(classify_message(case["message"])) == [], case["id"]


def test_stub_client_plugs_into_analyze_message(monkeypatch, workdir):
    monkeypatch.setattr(main, "client", StubGeminiClient())
    result = main.analyze_message("Hi, I'm Ada. My invoice is wrong.")
    assert result["customer_name"] == "Ada"
    assert result["category"] == "Billing"


def test_cli_offline_run_writes_reports_and_exits_zero(tmp_path, capsys):
    assert ev.main(["--output", str(tmp_path), "--limit", "5"]) == 0
    assert "Category accuracy" in capsys.readouterr().out
    assert (tmp_path / "eval_report.json").exists()
    assert (tmp_path / "eval_report.md").exists()


def test_cli_strict_mode_fails_a_model_that_misses_thresholds(tmp_path, monkeypatch, capsys):
    class WeakClient(StubGeminiClient):
        @staticmethod
        def classify(message):
            return {**classify_message(message), "category": "General", "urgency": "Low"}

    monkeypatch.setattr("evals.stub_model.StubGeminiClient", WeakClient)
    assert ev.main(["--output", str(tmp_path), "--limit", "10", "--strict"]) == 1
    assert "Below threshold" in capsys.readouterr().out


def test_cli_rejects_a_malformed_benchmark(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "message": "hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected"):
        ev.main(["--benchmark", str(bad)])
