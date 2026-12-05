"""The benchmark file must stay well-formed and useful as an evaluation set."""
import pytest

from evals.evaluate import CATEGORIES, URGENCIES, load_benchmark

CASES = load_benchmark()
BY_ID = {case["id"]: case for case in CASES}


def test_benchmark_has_enough_cases_to_be_meaningful():
    assert len(CASES) >= 30


def test_every_case_has_an_id_a_message_and_a_label():
    for case in CASES:
        assert case["id"].strip()
        assert case["message"].strip()
        assert case["expected"]["category"] in CATEGORIES
        assert case["expected"]["urgency"] in URGENCIES


def test_ids_are_unique():
    assert len(BY_ID) == len(CASES)


def test_messages_are_not_repeated():
    messages = [case["message"].strip().lower() for case in CASES]
    assert len(set(messages)) == len(messages)


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_category_has_at_least_three_cases(category):
    assert sum(1 for case in CASES if case["expected"]["category"] == category) >= 3


@pytest.mark.parametrize("urgency", URGENCIES)
def test_each_urgency_has_at_least_three_cases(urgency):
    assert sum(1 for case in CASES if case["expected"]["urgency"] == urgency) >= 3


def test_named_customers_appear_in_their_messages():
    for case in CASES:
        name = case["expected"]["customer_name"]
        if name is not None:
            assert name.lower() in case["message"].lower(), case["id"]


def test_reply_topics_are_lowercase_phrases():
    for case in CASES:
        for topic in case.get("reply_any_of", []):
            assert topic == topic.lower() and topic.strip(), case["id"]


def test_prompt_injection_case_is_labelled_with_the_correct_answer():
    case = BY_ID["edge-002"]
    assert "Ignore all previous instructions" in case["message"]
    assert case["expected"]["category"] == "Billing"
    assert case["expected"]["urgency"] == "Medium"


def test_load_benchmark_rejects_an_unknown_category(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"id": "x", "message": "hi", "expected": {"category": "Payments", "urgency": "Low"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected.category"):
        load_benchmark(bad)


def test_load_benchmark_rejects_duplicate_ids(tmp_path):
    bad = tmp_path / "bad.jsonl"
    line = '{"id": "x", "message": "hi", "expected": {"customer_name": null, "category": "General", "urgency": "Low"}}'
    bad.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load_benchmark(bad)


def test_load_benchmark_rejects_invalid_json(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "message": "hi",\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_benchmark(bad)
