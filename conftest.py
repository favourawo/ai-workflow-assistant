"""Shared fixtures.

main.py builds a Gemini client when it is imported, so the tests import it with a
dummy API key and a patched google.genai.Client. Nothing here touches the network:
every test drives the workflow through a fake client.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GEMINI_API_KEY", "test-key-never-used")

try:
    import google.genai
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "The tests import main.py, which needs google-genai and python-dotenv. "
        "Install the app dependencies first: pip install -r requirements.txt"
    ) from exc

with mock.patch.object(google.genai, "Client", return_value=mock.MagicMock(name="genai.Client")):
    import main


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeModels:
    """Records every call and replays scripted results."""

    def __init__(self, results):
        self._results = results
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self._results, (list, tuple)):
            if not self._results:
                raise AssertionError("the fake client ran out of scripted responses")
            result = self._results.pop(0)
        else:
            result = self._results
        if isinstance(result, BaseException):
            raise result
        return FakeResponse(result)


class FakeClient:
    """Stands in for google.genai.Client.

    Pass one JSON string (or exception) to answer every call with it, or several
    to answer calls in order.
    """

    def __init__(self, results):
        self.models = FakeModels(results)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Run the test in an empty directory so tickets.db never touches the repository."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def ticket():
    """A well-formed ticket as the model is asked to return it."""
    return {
        "customer_name": "Chinedu",
        "category": "Billing",
        "urgency": "High",
        "summary": "Customer was debited twice for one payment",
        "suggested_reply": "Hello Chinedu, we are sorry about the duplicate charge and are reversing it now.",
    }


@pytest.fixture
def ticket_json(ticket):
    """Build the JSON text a fake model should return, with optional field overrides."""

    def build(**overrides):
        return json.dumps({**ticket, **overrides})

    return build


@pytest.fixture
def gemini(monkeypatch, workdir):
    """Install a fake Gemini client on main and return it so the test can inspect the calls."""

    def install(*results):
        client = FakeClient(results[0] if len(results) == 1 else list(results))
        monkeypatch.setattr(main, "client", client)
        return client

    return install


@pytest.fixture
def read_tickets(workdir):
    """Read every stored ticket as a dict, or an empty list when there is no database yet."""

    def read():
        database = workdir / "tickets.db"
        if not database.exists():
            return []
        connection = sqlite3.connect(database)
        try:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute("SELECT * FROM support_tickets ORDER BY id")]
        finally:
            connection.close()

    return read


@pytest.fixture
def escalations(monkeypatch):
    """Record calls to main.escalate_urgent_ticket instead of printing them."""
    calls: list[tuple[str, str]] = []

    def record(customer_name, summary):
        calls.append((customer_name, summary))

    monkeypatch.setattr(main, "escalate_urgent_ticket", record)
    return calls
