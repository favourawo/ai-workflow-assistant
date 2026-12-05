"""The prompt, the model call and the JSON parsing in main.analyze_message."""
import json
import re
import sqlite3

import pytest

import main
from evals.evaluate import CATEGORIES, REQUIRED_KEYS, SUMMARY_WORD_LIMIT, URGENCIES


def prompt_of(client):
    return client.models.calls[0]["contents"]


def test_prompt_contains_the_customer_message(gemini, ticket_json):
    client = gemini(ticket_json())
    message = "Hi, I'm Ada. My invoice for March is wrong."
    main.analyze_message(message)
    assert message in prompt_of(client)


def test_prompt_lists_the_allowed_categories(gemini, ticket_json):
    client = gemini(ticket_json())
    main.analyze_message("Hello")
    listed = re.search(r"category must be one of:\s*(.+)", prompt_of(client)).group(1)
    assert [item.strip() for item in listed.split(",")] == list(CATEGORIES)


def test_prompt_lists_the_allowed_urgencies(gemini, ticket_json):
    client = gemini(ticket_json())
    main.analyze_message("Hello")
    listed = re.search(r"urgency must be one of:\s*(.+)", prompt_of(client)).group(1)
    assert [item.strip() for item in listed.split(",")] == list(URGENCIES)


def test_prompt_requests_exactly_the_keys_the_database_stores(gemini, ticket_json, workdir):
    client = gemini(ticket_json())
    main.analyze_message("Hello")
    listed = re.search(r"these exact keys:\s*(.+)", prompt_of(client)).group(1)
    keys = re.findall(r'"(\w+)"', listed)

    main.init_db()
    connection = sqlite3.connect(workdir / "tickets.db")
    try:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(support_tickets)")]
    finally:
        connection.close()

    assert keys == list(REQUIRED_KEYS)
    assert set(keys) == set(columns) - {"id", "created_at"}


def test_prompt_states_the_summary_length_and_json_only_rules(gemini, ticket_json):
    client = gemini(ticket_json())
    main.analyze_message("Hello")
    prompt = prompt_of(client)
    assert f"under {SUMMARY_WORD_LIMIT} words" in prompt
    assert "Return ONLY valid JSON" in prompt


def test_model_is_called_with_low_temperature_and_json_mode(gemini, ticket_json):
    client = gemini(ticket_json())
    main.analyze_message("Hello")
    call = client.models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].temperature == 0.2
    assert call["config"].response_mime_type == "application/json"


def test_analyze_message_returns_the_parsed_json(gemini, ticket_json, ticket):
    gemini(ticket_json())
    assert main.analyze_message("Hello") == ticket


def test_analyze_message_makes_one_call_per_message(gemini, ticket_json):
    client = gemini(ticket_json())
    main.analyze_message("first")
    main.analyze_message("second")
    assert len(client.models.calls) == 2


def test_analyze_message_rejects_a_reply_that_is_not_json(gemini):
    gemini("I'm sorry, I can't help with that.")
    with pytest.raises(json.JSONDecodeError):
        main.analyze_message("Hello")


def test_analyze_message_propagates_api_errors(gemini):
    gemini(RuntimeError("Gemini API unavailable"))
    with pytest.raises(RuntimeError, match="Gemini API unavailable"):
        main.analyze_message("Hello")


def test_a_message_with_quotes_and_braces_is_passed_through_unchanged(gemini, ticket_json):
    client = gemini(ticket_json())
    message = 'Hi, I\'m Ife. The page shows {"status": "failed"} and ends with """'
    main.analyze_message(message)
    assert message in prompt_of(client)
