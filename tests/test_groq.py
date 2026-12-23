"""Runs the real Groq SDK against a local stand-in server."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

pytest.importorskip("groq")
from endee_autotuner.answers import AnswerError, GroqModel


@pytest.fixture
def requests_seen(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """Answers every model except "busy", which is rate limited."""
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            message = {"role": "assistant", "content": "Yes [1]."}
            reply = json.dumps({"choices": [{"index": 0, "message": message}]}).encode()
            self.send_response(429 if body["model"] == "busy" else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}).start()
    monkeypatch.setenv("GROQ_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    yield seen
    server.shutdown()
    server.server_close()


def test_a_rate_limited_model_falls_back_to_the_next(requests_seen: list[dict[str, Any]]) -> None:
    assert GroqModel("key", ["busy", "openai/gpt-oss-20b"]).complete("s", "u") == "Yes [1]."
    assert [r["model"] for r in requests_seen] == ["busy", "openai/gpt-oss-20b"]
    assert "reasoning_effort" not in requests_seen[0]
    assert requests_seen[1]["reasoning_effort"] == "low"


def test_no_model_available_is_reported(requests_seen: list[dict[str, Any]]) -> None:
    with pytest.raises(AnswerError, match="busy: RateLimitError"):
        GroqModel("key", ["busy"]).complete("s", "u")
