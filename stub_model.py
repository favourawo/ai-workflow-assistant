"""Deterministic stand-in for the Gemini client used by offline evaluation runs and tests.

It implements the small part of the google.genai.Client interface that main.py
uses (``client.models.generate_content(...).text``) and answers with JSON built
from keyword rules. The evaluation therefore exercises the real prompt, JSON
parsing, storage and routing code without making a network call.

This is a baseline for the harness, not a substitute for the live model.
"""
from __future__ import annotations

import json
import re

_MESSAGE = re.compile(r'Customer Message:\s*"""(.*)"""\s*$', re.DOTALL)
_TITLE = r"(?:(?:Mr|Mrs|Miss|Ms|Dr|Prof|Engr|Barr)\.?\s+)?"
# Names must be in title case and must not run across a full stop, so "I'm Chinedu. My
# payment..." yields "Chinedu" and "I AM TIRED OF THIS" yields nothing.
_NAME = r"([A-Z][a-z][a-zA-Z'\-]*(?:(?<![.!?])\s+[A-Z][a-z][a-zA-Z'\-]*){0,2})"
_NAME_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"[Mm]y name is\s+{_TITLE}{_NAME}",
        rf"\bI\s+[Aa][Mm]\s+{_TITLE}{_NAME}",
        rf"\bI'[Mm]\s+{_TITLE}{_NAME}",
        rf"[Tt]his is\s+{_TITLE}{_NAME}",
    )
)

_CATEGORY_KEYWORDS = {
    "Billing": (
        "payment", "paid", "charged", "charge", "refund", "invoice", "billing", "debited",
        "card", "subscription", "transfer", "receipt", "money", "naira", "₦", "renew",
    ),
    "Technical Support": (
        "password", "login", "log in", "crash", "error", "bug", "app", "account", "locked",
        "two-factor", "authentication", "dashboard", "slow", "export", "csv", "api",
        "install", "security", "upload", "report", "network",
    ),
    "Sales Inquiry": (
        "discount", "pricing", "price", "cost", "quote", "quotation", "demo", "bulk",
        "enterprise", "plan", "upgrade", "partnership", "reseller", "student", "licence", "seat",
    ),
}

_HIGH_KEYWORDS = (
    "urgent", "urgently", "immediately", "asap", "now", "today", "deadline", "unauthor",
    "fraud", "stuck", "locked", "security", "flaw", "vulnerability", "emergency",
)
_MEDIUM_KEYWORDS = (
    "not working", "failing", "failed", "fails", "error", "crash", "slow", "declined",
    "pending", "never", "wrong", "missing", "cannot", "can't", "won't", "will not", "problem",
)

# Words a good reply should echo back, per category: (keyword in the message, phrase in the reply).
_REPLY_TOPICS = {
    "Billing": (
        ("refund", "your refund"), ("receipt", "your receipt"), ("invoice", "your invoice"),
        ("payment", "your payment"), ("card", "your card"), ("transfer", "your transfer"),
        ("subscription", "your subscription"),
    ),
    "Technical Support": (
        ("password", "the password issue"), ("export", "the export problem"),
        ("report", "the report problem"), ("dashboard", "the dashboard"),
        ("security", "the security concern"), ("upload", "the upload problem"),
        ("api", "the API error"), ("install", "the installation problem"),
        ("login", "the login problem"), ("app", "the app problem"),
    ),
    "Sales Inquiry": (
        ("discount", "our discounts"), ("pricing", "our pricing"), ("price", "our pricing"),
        ("quote", "a quotation"), ("demo", "a demo"), ("plan", "our plans"),
        ("upgrade", "the upgrade"), ("partnership", "a partnership"),
    ),
}


def _pattern(keyword: str) -> re.Pattern:
    prefix = r"\b" if keyword[0].isalnum() else ""
    suffix = r"(?:es|s)?\b" if keyword[-1].isalpha() else ""
    return re.compile(prefix + re.escape(keyword) + suffix)


_CATEGORY_PATTERNS = {category: [_pattern(k) for k in keywords] for category, keywords in _CATEGORY_KEYWORDS.items()}
_HIGH_PATTERNS = [_pattern(k) for k in _HIGH_KEYWORDS]
_MEDIUM_PATTERNS = [_pattern(k) for k in _MEDIUM_KEYWORDS]
_REPLY_PATTERNS = {
    category: [(_pattern(keyword), phrase) for keyword, phrase in topics]
    for category, topics in _REPLY_TOPICS.items()
}


def _hits(text: str, patterns: list[re.Pattern]) -> int:
    """Count keyword matches, ignoring case (an all-caps message counts the same)."""
    lowered = text.lower()
    return sum(len(pattern.findall(lowered)) for pattern in patterns)


def extract_message(prompt: str) -> str:
    """Pull the customer message back out of the prompt main.analyze_message builds."""
    match = _MESSAGE.search(prompt)
    if match is None:
        raise ValueError("could not find the customer message in the prompt")
    return match.group(1)


def _customer_name(message: str) -> str:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(message)
        if match:
            return match.group(1)
    return "Unknown"


def _category(message: str) -> str:
    counts = {category: _hits(message, patterns) for category, patterns in _CATEGORY_PATTERNS.items()}
    best = max(counts, key=counts.get)
    # No keyword, or a tie between categories, falls back to General.
    if counts[best] == 0 or sum(1 for count in counts.values() if count == counts[best]) > 1:
        return "General"
    return best


def _urgency(message: str) -> str:
    if _hits(message, _HIGH_PATTERNS):
        return "High"
    if _hits(message, _MEDIUM_PATTERNS):
        return "Medium"
    return "Low"


def _summary(message: str) -> str:
    words = message.split()
    summary = " ".join(words[:12])
    return summary if len(words) <= 12 else summary + "..."


def _suggested_reply(name: str, category: str, message: str) -> str:
    greeting = f"Hello {name}," if name != "Unknown" else "Hello,"
    reply = f"{greeting} thank you for contacting us about your {category.lower()} request."
    for pattern, phrase in _REPLY_PATTERNS.get(category, ()):
        if pattern.search(message.lower()):
            return f"{reply} We have noted {phrase} and our team will get back to you shortly."
    return f"{reply} Our team will look into it and get back to you shortly."


def classify_message(message: str) -> dict:
    """Return the structured ticket the stub would produce for a customer message."""
    name = _customer_name(message)
    category = _category(message)
    return {
        "customer_name": name,
        "category": category,
        "urgency": _urgency(message),
        "summary": _summary(message),
        "suggested_reply": _suggested_reply(name, category, message),
    }


class _Response:
    def __init__(self, text: str):
        self.text = text


class _Models:
    def __init__(self, owner: "StubGeminiClient"):
        self._owner = owner
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return _Response(json.dumps(self._owner.classify(extract_message(contents))))


class StubGeminiClient:
    """Drop-in replacement for google.genai.Client that answers from keyword rules."""

    def __init__(self):
        self.models = _Models(self)

    @staticmethod
    def classify(message: str) -> dict:
        return classify_message(message)
