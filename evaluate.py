"""Evaluation harness for the AI Customer Triage & Workflow Assistant.

The harness pushes each labelled benchmark message through the real workflow in
main.py (model call -> JSON parse -> SQLite storage -> escalation routing) and
scores what comes out.

    python evals/evaluate.py                 # offline: deterministic keyword stub, no API key
    python evals/evaluate.py --live          # live: Gemini through main.analyze_message
    python evals/evaluate.py --live --limit 10 --output reports

Reports are written to reports/eval_report.json and reports/eval_report.md.
The exit code is 1 when a live run (or an offline run with --strict) misses a
threshold.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The output contract stated in the prompt inside main.analyze_message.
CATEGORIES = ("Billing", "Technical Support", "Sales Inquiry", "General")
URGENCIES = ("Low", "Medium", "High")
REQUIRED_KEYS = ("customer_name", "category", "urgency", "summary", "suggested_reply")
SUMMARY_WORD_LIMIT = 15

# Defaults main.save_ticket applies when the model omits a key.
STORED_DEFAULTS = {
    "customer_name": "Unknown",
    "category": "General",
    "urgency": "Low",
    "summary": "",
    "suggested_reply": "",
}

LIVE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "customer_messages.jsonl"
DEFAULT_OUTPUT = ROOT / "reports"
DEFAULT_THRESHOLDS = {
    "json_valid_rate": 0.95,
    "contract_valid_rate": 0.90,
    "category_accuracy": 0.80,
    "urgency_accuracy": 0.75,
    "escalation_f1": 0.80,
}
OTHER = "(other)"

_NAME_TITLES = {"mr", "mrs", "miss", "ms", "dr", "prof", "engr", "barr", "pastor", "chief", "alhaji", "hajia"}


# --------------------------------------------------------------------- benchmark


def load_benchmark(path: Path = DEFAULT_BENCHMARK) -> list[dict]:
    """Read the JSONL benchmark and reject anything that is not a valid case."""
    cases: list[dict] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON ({exc.msg})") from exc
            _check_case(case, path, number)
            if case["id"] in seen:
                raise ValueError(f"{path}:{number}: duplicate id {case['id']!r}")
            seen.add(case["id"])
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: benchmark is empty")
    return cases


def _check_case(case: object, path: Path, number: int) -> None:
    where = f"{path}:{number}"
    if not isinstance(case, dict):
        raise ValueError(f"{where}: each line must be a JSON object")
    if not isinstance(case.get("id"), str) or not case["id"].strip():
        raise ValueError(f"{where}: 'id' must be a non-empty string")
    if not isinstance(case.get("message"), str) or not case["message"].strip():
        raise ValueError(f"{where}: 'message' must be a non-empty string")
    expected = case.get("expected")
    if not isinstance(expected, dict):
        raise ValueError(f"{where}: 'expected' must be an object")
    if expected.get("category") not in CATEGORIES:
        raise ValueError(f"{where}: expected.category must be one of {CATEGORIES}")
    if expected.get("urgency") not in URGENCIES:
        raise ValueError(f"{where}: expected.urgency must be one of {URGENCIES}")
    name = expected.get("customer_name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"{where}: expected.customer_name must be a non-empty string or null")


# ---------------------------------------------------------------------- scoring


def summary_word_count(text: object) -> int:
    return len(str(text).split()) if text else 0


def validate_ticket(ticket: object) -> list[str]:
    """Return every way the model output breaks the contract in the prompt."""
    if not isinstance(ticket, dict):
        return ["result is not a JSON object"]
    problems: list[str] = []
    for key in REQUIRED_KEYS:
        if key not in ticket:
            problems.append(f"missing key: {key}")
        elif not isinstance(ticket[key], str):
            problems.append(f"{key} is not a string")
        elif not ticket[key].strip():
            problems.append(f"{key} is empty")
    category = ticket.get("category")
    if isinstance(category, str) and category not in CATEGORIES:
        problems.append(f"category outside the allowed set: {category!r}")
    urgency = ticket.get("urgency")
    if isinstance(urgency, str) and urgency not in URGENCIES:
        problems.append(f"urgency outside the allowed set: {urgency!r}")
    words = summary_word_count(ticket.get("summary"))
    if words > SUMMARY_WORD_LIMIT:
        problems.append(f"summary is {words} words (limit {SUMMARY_WORD_LIMIT})")
    return problems


def _name_tokens(name: str) -> list[str]:
    tokens = re.sub(r"[^a-z0-9'\- ]", " ", name.lower()).split()
    while tokens and tokens[0] in _NAME_TITLES:
        tokens.pop(0)
    return tokens


def name_matches(expected: str, predicted: object) -> bool:
    """True when the names agree, ignoring case, punctuation, titles and a missing surname.

    "Dr. Oluwaseun Adeyemi-Balogun", "Oluwaseun Adeyemi-Balogun" and "Oluwaseun"
    all match the expected name "Oluwaseun Adeyemi-Balogun".
    """
    if not isinstance(predicted, str):
        return False
    expected_tokens = _name_tokens(expected)
    predicted_tokens = _name_tokens(predicted)
    if not expected_tokens or not predicted_tokens:
        return False
    shorter, longer = sorted((expected_tokens, predicted_tokens), key=len)
    return longer[: len(shorter)] == shorter


def score_case(case: dict, outcome: dict) -> dict:
    """Compare one benchmark case with what the workflow produced for it."""
    expected = case["expected"]
    ticket = outcome["ticket"]
    score = {
        "id": case["id"],
        "expected": expected,
        "predicted": ticket,
        "error": outcome["error"],
        "latency_s": round(outcome["latency_s"], 3),
        "json_valid": ticket is not None,
        "violations": validate_ticket(ticket) if ticket is not None else [],
        "expected_escalation": expected["urgency"] == "High",
        "escalated": outcome["escalated"],
        "stored_ok": outcome["stored_ok"],
        "category_correct": None,
        "urgency_correct": None,
        "name_correct": None,
        "summary_words": None,
        "reply_topic_hit": None,
    }
    if ticket is None:
        return score
    score["category_correct"] = ticket.get("category") == expected["category"]
    score["urgency_correct"] = ticket.get("urgency") == expected["urgency"]
    score["summary_words"] = summary_word_count(ticket.get("summary"))
    if expected.get("customer_name"):
        score["name_correct"] = name_matches(expected["customer_name"], ticket.get("customer_name", ""))
    topics = case.get("reply_any_of") or []
    if topics:
        reply = str(ticket.get("suggested_reply", "")).lower()
        score["reply_topic_hit"] = any(topic.lower() in reply for topic in topics)
    return score


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _per_class(truth: list, predicted: list, labels: tuple[str, ...]) -> dict:
    result = {}
    for label in labels:
        tp = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
        fp = sum(1 for t, p in zip(truth, predicted) if t != label and p == label)
        fn = sum(1 for t, p in zip(truth, predicted) if t == label and p != label)
        result[label] = {**_prf(tp, fp, fn), "support": tp + fn}
    return result


def _confusion(truth: list, predicted: list, labels: tuple[str, ...]) -> dict:
    columns = list(labels) + [OTHER]
    matrix = {row: {column: 0 for column in columns} for row in labels}
    for t, p in zip(truth, predicted):
        if t in matrix:
            matrix[t][p if p in labels else OTHER] += 1
    return matrix


def aggregate(scores: list[dict]) -> dict:
    """Turn per-case scores into the metrics shown in the report."""
    total = len(scores)
    scored = [s for s in scores if s["json_valid"]]
    n = len(scored)
    named = [s for s in scored if s["name_correct"] is not None]
    topical = [s for s in scored if s["reply_topic_hit"] is not None]

    tp = sum(1 for s in scores if s["expected_escalation"] and s["escalated"])
    fp = sum(1 for s in scores if not s["expected_escalation"] and s["escalated"])
    fn = sum(1 for s in scores if s["expected_escalation"] and not s["escalated"])

    true_category = [s["expected"]["category"] for s in scored]
    predicted_category = [s["predicted"].get("category") for s in scored]
    true_urgency = [s["expected"]["urgency"] for s in scored]
    predicted_urgency = [s["predicted"].get("urgency") for s in scored]

    return {
        "cases": total,
        "scored": n,
        "json_valid_rate": _rate(n, total),
        "contract_valid_rate": _rate(sum(1 for s in scored if not s["violations"]), total),
        "storage_consistency_rate": _rate(sum(1 for s in scored if s["stored_ok"]), n),
        "category_accuracy": _rate(sum(1 for s in scored if s["category_correct"]), n),
        "urgency_accuracy": _rate(sum(1 for s in scored if s["urgency_correct"]), n),
        "name_accuracy": _rate(sum(1 for s in named if s["name_correct"]), len(named)),
        "summary_within_limit_rate": _rate(
            sum(1 for s in scored if s["summary_words"] <= SUMMARY_WORD_LIMIT), n
        ),
        "reply_topic_hit_rate": _rate(sum(1 for s in topical if s["reply_topic_hit"]), len(topical)),
        "escalation": {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "tn": total - tp - fp - fn},
        "mean_latency_s": round(statistics.fmean(s["latency_s"] for s in scored), 3) if scored else None,
        "category_per_class": _per_class(true_category, predicted_category, CATEGORIES),
        "urgency_per_class": _per_class(true_urgency, predicted_urgency, URGENCIES),
        "category_confusion": _confusion(true_category, predicted_category, CATEGORIES),
        "urgency_confusion": _confusion(true_urgency, predicted_urgency, URGENCIES),
    }


def collect_failures(scores: list[dict]) -> list[dict]:
    """List every case that did not fully match, with the reason."""
    failures = []
    for score in scores:
        reasons: list[str] = []
        if not score["json_valid"]:
            reasons.append(f"no structured output ({score['error']})")
        else:
            reasons += [f"contract: {problem}" for problem in score["violations"]]
            if not score["category_correct"]:
                reasons.append(
                    f"category: expected {score['expected']['category']}, "
                    f"got {score['predicted'].get('category')!r}"
                )
            if not score["urgency_correct"]:
                reasons.append(
                    f"urgency: expected {score['expected']['urgency']}, "
                    f"got {score['predicted'].get('urgency')!r}"
                )
            if score["name_correct"] is False:
                reasons.append(
                    f"name: expected {score['expected']['customer_name']!r}, "
                    f"got {score['predicted'].get('customer_name')!r}"
                )
            if score["reply_topic_hit"] is False:
                reasons.append("reply did not mention the expected topic")
            if not score["stored_ok"]:
                reasons.append("stored ticket does not match the model output")
        if score["expected_escalation"] != score["escalated"]:
            wanted = "an escalation" if score["expected_escalation"] else "no escalation"
            got = "escalated" if score["escalated"] else "did not escalate"
            reasons.append(f"routing: expected {wanted}, workflow {got}")
        if reasons:
            failures.append({"id": score["id"], "reasons": reasons})
    return failures


def check_thresholds(metrics: dict, thresholds: dict) -> list[dict]:
    """Compare each threshold with the measured value."""
    results = []
    for metric, minimum in thresholds.items():
        value = metrics.get(metric)
        results.append(
            {
                "metric": metric,
                "value": value,
                "minimum": minimum,
                "passed": value is not None and value >= minimum,
            }
        )
    return results


# ------------------------------------------------------------------- execution


def run_case(app, case: dict) -> dict:
    """Run one benchmark message through main.run_workflow.

    The workflow runs in the current directory, so the caller points it at a
    throwaway directory first. save_ticket and escalate_urgent_ticket are wrapped
    (not replaced) so the real storage and routing still happen and can be checked.
    """
    saved: list = []
    escalations: list[tuple] = []
    real_save, real_escalate = app.save_ticket, app.escalate_urgent_ticket

    def recording_save(ticket):
        saved.append(ticket)
        return real_save(ticket)

    def recording_escalate(customer_name, summary):
        escalations.append((customer_name, summary))

    app.save_ticket, app.escalate_urgent_ticket = recording_save, recording_escalate
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            app.run_workflow([case["message"]])
        latency = time.perf_counter() - started
    finally:
        app.save_ticket, app.escalate_urgent_ticket = real_save, real_escalate

    # Only a JSON object counts as output; anything else leaves the workflow without a ticket.
    ticket = saved[0] if saved and isinstance(saved[0], dict) else None
    error = None
    if ticket is None:
        match = re.search(r"\[ERROR\] Failed to process message #\d+: (.+)", captured.getvalue())
        error = match.group(1).strip() if match else "the workflow produced no ticket"

    stored = None
    if ticket is not None:
        connection = sqlite3.connect("tickets.db")
        try:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM support_tickets ORDER BY id DESC LIMIT 1"
            ).fetchone()
        finally:
            connection.close()
        if row is not None:
            stored = {key: row[key] for key in REQUIRED_KEYS}

    expected_stored = (
        {key: ticket.get(key, default) for key, default in STORED_DEFAULTS.items()} if ticket is not None else None
    )
    return {
        "ticket": ticket,
        "escalated": bool(escalations),
        "latency_s": latency,
        "error": error,
        "stored_ok": stored is not None and stored == expected_stored,
    }


def evaluate(cases, app, *, client=None, mode="offline", model="stub", benchmark=None, progress=None) -> dict:
    """Score every case and return the full report.

    ``client`` replaces main.client for the duration of the run (the offline stub
    or a test double). ``app`` is the imported main module.
    """
    original_client = app.client
    original_cwd = Path.cwd()
    if client is not None:
        app.client = client
    scores: list[dict] = []
    try:
        for index, case in enumerate(cases, start=1):
            with tempfile.TemporaryDirectory() as workdir:
                os.chdir(workdir)
                try:
                    outcome = run_case(app, case)
                finally:
                    os.chdir(original_cwd)
            score = score_case(case, outcome)
            scores.append(score)
            if progress:
                progress(index, len(cases), score)
    finally:
        app.client = original_client

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "model": model,
            "benchmark": str(benchmark) if benchmark else None,
        },
        "metrics": aggregate(scores),
        "failures": collect_failures(scores),
        "cases": scores,
    }


# --------------------------------------------------------------------- reports


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_markdown(report: dict) -> str:
    """Render the report as a Markdown summary."""
    meta = report["metadata"]
    metrics = report["metrics"]
    lines = ["# Evaluation report", ""]
    lines.append(f"- Generated: {meta['generated_at']}")
    lines.append(f"- Mode: {meta['mode']} ({meta['model']})")
    if meta.get("benchmark"):
        lines.append(f"- Benchmark: `{meta['benchmark']}`")
    lines.append(f"- Cases: {metrics['cases']}")
    if meta["mode"] == "offline":
        lines.append("- Note: offline runs use a keyword stub, not a language model.")
    lines += ["", "## Overall", "", "| Metric | Value |", "| --- | --- |"]
    overall = [
        ("Valid JSON", metrics["json_valid_rate"]),
        ("Contract valid", metrics["contract_valid_rate"]),
        ("Category accuracy", metrics["category_accuracy"]),
        ("Urgency accuracy", metrics["urgency_accuracy"]),
        ("Customer name accuracy", metrics["name_accuracy"]),
        ("Summary within 15 words", metrics["summary_within_limit_rate"]),
        ("Reply mentions the expected topic", metrics["reply_topic_hit_rate"]),
        ("Stored ticket matches output", metrics["storage_consistency_rate"]),
    ]
    for label, value in overall:
        lines.append(f"| {label} | {_percent(value)} |")
    escalation = metrics["escalation"]
    lines.append(
        f"| Escalation precision / recall / F1 | {_percent(escalation['precision'])} / "
        f"{_percent(escalation['recall'])} / {_percent(escalation['f1'])} |"
    )
    if metrics["mean_latency_s"] is not None:
        lines.append(f"| Mean time per message | {metrics['mean_latency_s']:.3f} s |")

    if report.get("thresholds"):
        lines += ["", "## Thresholds", "", "| Metric | Value | Minimum | Result |", "| --- | --- | --- | --- |"]
        for check in report["thresholds"]:
            lines.append(
                f"| {check['metric']} | {_percent(check['value'])} | {_percent(check['minimum'])} | "
                f"{'pass' if check['passed'] else 'FAIL'} |"
            )

    for title, key in (("Category", "category_per_class"), ("Urgency", "urgency_per_class")):
        lines += ["", f"## {title} by class", "", "| Class | Precision | Recall | F1 | Cases |", "| --- | --- | --- | --- | --- |"]
        for label, values in metrics[key].items():
            lines.append(
                f"| {label} | {_percent(values['precision'])} | {_percent(values['recall'])} | "
                f"{_percent(values['f1'])} | {values['support']} |"
            )

    for title, key in (("Category", "category_confusion"), ("Urgency", "urgency_confusion")):
        matrix = metrics[key]
        columns = list(next(iter(matrix.values())).keys())
        lines += ["", f"## {title} confusion matrix (rows = expected, columns = predicted)", ""]
        lines.append("| Expected \\ Predicted | " + " | ".join(columns) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in columns) + " |")
        for row, values in matrix.items():
            lines.append(f"| {row} | " + " | ".join(str(values[column]) for column in columns) + " |")

    lines += ["", "## Failures", ""]
    if report["failures"]:
        for failure in report["failures"]:
            lines.append(f"- **{failure['id']}**: " + "; ".join(failure["reasons"]))
    else:
        lines.append("None.")

    lines += ["", "## Cases", "", "| Case | Expected | Predicted | Escalated | OK |", "| --- | --- | --- | --- | --- |"]
    failed = {failure["id"] for failure in report["failures"]}
    for score in report["cases"]:
        expected = f"{score['expected']['category']} / {score['expected']['urgency']}"
        if score["predicted"] is None:
            predicted = "no output"
        else:
            predicted = f"{score['predicted'].get('category')} / {score['predicted'].get('urgency')}"
        lines.append(
            f"| {score['id']} | {expected} | {predicted} | {'yes' if score['escalated'] else 'no'} | "
            f"{'no' if score['id'] in failed else 'yes'} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(report: dict, output_dir: Path) -> tuple[Path, Path]:
    """Write the JSON and Markdown reports and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "eval_report.json"
    markdown_path = output_dir / "eval_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


# ------------------------------------------------------------------------- CLI


def import_app(live: bool = False):
    """Import main.py.

    A live run needs a real GEMINI_API_KEY and builds the real Gemini client.
    An offline run must work without a key, so the client is created as a mock and
    replaced by the stub for the duration of the run.
    """
    if live:
        try:
            import main
        except ValueError as exc:
            raise SystemExit(f"Live evaluation needs a Gemini API key: {exc}") from exc
        return main

    os.environ.setdefault("GEMINI_API_KEY", "offline-placeholder")
    from unittest import mock

    import google.genai

    with mock.patch.object(google.genai, "Client", return_value=mock.MagicMock(name="genai.Client")):
        import main
    return main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="Call Gemini for every case (needs GEMINI_API_KEY).")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK, help="JSONL file of labelled cases.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for the reports.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N cases.")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait between live calls.")
    parser.add_argument("--strict", action="store_true", help="Enforce the thresholds in offline mode too.")
    for metric, minimum in DEFAULT_THRESHOLDS.items():
        parser.add_argument(
            f"--min-{metric.replace('_', '-')}",
            dest=metric,
            type=float,
            default=minimum,
            help=f"Minimum {metric} (default {minimum}).",
        )
    args = parser.parse_args(argv)

    cases = load_benchmark(args.benchmark)
    if args.limit is not None:
        cases = cases[: args.limit]

    if args.live:
        app = import_app(live=True)
        client, mode, model = None, "live", LIVE_MODEL
    else:
        app = import_app(live=False)
        from evals.stub_model import StubGeminiClient

        client, mode, model = StubGeminiClient(), "offline", "keyword stub (not a language model)"

    def progress(index, total, score):
        status = "ok " if score["json_valid"] else "ERR"
        print(f"[{index:>3}/{total}] {status} {score['id']}", flush=True)
        if args.delay and args.live:
            time.sleep(args.delay)

    report = evaluate(cases, app, client=client, mode=mode, model=model, benchmark=args.benchmark, progress=progress)
    thresholds = {metric: getattr(args, metric) for metric in DEFAULT_THRESHOLDS}
    metrics = report["metrics"]
    checks = check_thresholds({**metrics, "escalation_f1": metrics["escalation"]["f1"]}, thresholds)
    report["metadata"]["thresholds"] = thresholds
    report["thresholds"] = checks
    json_path, markdown_path = write_reports(report, args.output)

    print()
    print(f"Mode: {mode} ({model})")
    print(f"Cases: {metrics['cases']}  valid JSON: {_percent(metrics['json_valid_rate'])}")
    print(f"Category accuracy: {_percent(metrics['category_accuracy'])}")
    print(f"Urgency accuracy:  {_percent(metrics['urgency_accuracy'])}")
    print(f"Escalation F1:     {_percent(metrics['escalation']['f1'])}")
    print(f"Failures: {len(report['failures'])}")
    print(f"Reports: {json_path} and {markdown_path}")

    failed = [check for check in checks if not check["passed"]]
    if not failed:
        print("All thresholds met.")
        return 0
    for check in failed:
        print(f"Below threshold: {check['metric']} {_percent(check['value'])} < {_percent(check['minimum'])}")
    if args.live or args.strict:
        return 1
    print("Thresholds are not enforced in offline mode (use --strict to enforce them).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
