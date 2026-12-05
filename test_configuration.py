"""Import-time configuration: main.py refuses to start without a real API key."""
import importlib
from unittest import mock

import google.genai
import pytest

import main


def reload_main(monkeypatch, key):
    """Re-import main.py with a given GEMINI_API_KEY and without reading a .env file.

    Returns the patched google.genai.Client class so the test can inspect how it was called.
    """
    if key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    with mock.patch.object(google.genai, "Client", return_value=mock.MagicMock()) as client_class:
        importlib.reload(main)
    return client_class


@pytest.mark.parametrize("key", [None, "", "your_actual_api_key_here"])
def test_main_refuses_to_start_without_a_real_key(monkeypatch, key):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        reload_main(monkeypatch, key)
    reload_main(monkeypatch, "test-key-never-used")  # leave the module usable for the other tests


def test_main_hands_the_api_key_to_the_client(monkeypatch):
    client_class = reload_main(monkeypatch, "real-looking-key")
    assert client_class.call_args.kwargs == {"api_key": "real-looking-key"}
