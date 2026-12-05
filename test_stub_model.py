"""The offline stub: a small, deterministic keyword baseline."""
import pytest

import main
from evals.stub_model import classify_message, extract_message


def test_message_is_read_back_from_a_real_prompt(gemini, ticket_json):
    client = gemini(ticket_json())
    message = 'Hi, I\'m Ife. The page shows {"status": "failed"}.'
    main.analyze_message(message)
    assert extract_message(client.models.calls[0]["contents"]) == message


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Hi, I'm Ada. My invoice is wrong.", "Ada"),
        ("Hello, my name is Chinedu Okafor and I need help.", "Chinedu Okafor"),
        ("Good day, this is Tunde. Please send a receipt.", "Tunde"),
        ("I am Dr. Oluwaseun Adeyemi-Balogun and I need a receipt.", "Oluwaseun Adeyemi-Balogun"),
        ("I AM TIRED OF THIS. FIX IT NOW!", "Unknown"),
        ("How long does delivery take?", "Unknown"),
    ],
)
def test_names_are_read_from_the_usual_openings(message, expected):
    assert classify_message(message)["customer_name"] == expected


def test_a_name_does_not_run_into_the_next_sentence():
    assert classify_message("Hi, I'm Chinedu. My payment failed.")["customer_name"] == "Chinedu"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("I was charged twice for my subscription.", "Billing"),
        ("The app crashes when I upload a file.", "Technical Support"),
        ("Do you offer bulk discounts?", "Sales Inquiry"),
        ("What time do you close?", "General"),
        ("I was charged twice and the app crashed.", "General"),  # one keyword each: a tie falls back to General
    ],
)
def test_categories_come_from_keywords(message, expected):
    assert classify_message(message)["category"] == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Please fix this urgently.", "High"),
        ("The app crashes when I upload a file.", "Medium"),
        ("What are your opening hours?", "Low"),
    ],
)
def test_urgency_is_high_only_with_an_explicit_cue(message, expected):
    assert classify_message(message)["urgency"] == expected


def test_all_caps_messages_are_classified_like_lowercase_ones():
    assert classify_message("MY MONEY IS STUCK. FIX IT NOW!")["category"] == "Billing"
    assert classify_message("MY MONEY IS STUCK. FIX IT NOW!")["urgency"] == "High"


def test_summary_stays_within_the_word_limit():
    message = " ".join(f"word{index}" for index in range(40))
    assert len(classify_message(message)["summary"].split()) <= 15


def test_reply_echoes_the_topic_when_it_can():
    assert "refund" in classify_message("I would like a refund please.")["suggested_reply"]
