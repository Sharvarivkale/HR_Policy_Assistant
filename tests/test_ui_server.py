"""Unit and integration tests for the HR Policy Assistant Web UI server (`assistant.server`)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from assistant.llm import REFUSAL_TEXT
from assistant.rag import RAGResponse, SourceReference
from assistant.server import create_server


def _mock_ask(question: str) -> RAGResponse:
    cleaned = question.lower()
    if "gym" in cleaned or "bus" in cleaned:
        return RAGResponse(
            answer=REFUSAL_TEXT,
            section=None,
            sources=[],
            status="insufficient_context",
            model="llama3.2",
            retrieved_count=0,
        )
    if "trigger_error" in cleaned:
        return RAGResponse(
            answer="LLM service error (unavailable): Ollama offline.",
            section=None,
            sources=[],
            status="service_error",
            error="Connection refused",
            error_type="unavailable",
            model="llama3.2",
            retrieved_count=1,
        )
    return RAGResponse(
        answer="You get 18 days of earned leave a year.",
        section="4.2 Earned leave",
        sources=[
            SourceReference(
                chapter="4. Kinds of leave",
                section="4.2 Earned leave",
                section_id="4.2",
                page_number=7,
                page_numbers=[7],
                filename="handbook.md",
                chunk_id="4.2_0",
                score=0.8421,
                rank=1,
            )
        ],
        status="answered",
        model="llama3.2",
        retrieved_count=1,
    )


def _mock_health() -> dict:
    return {
        "status": "ok",
        "handbook": {"filename": "handbook.md", "exists": True},
        "llm": {"model": "llama3.2", "base_url": "http://localhost:11434/v1", "available": True, "models": ["llama3.2:latest"]},
    }


@pytest.fixture()
def ui_server():
    server = create_server(host="127.0.0.1", port=0, ask_fn=_mock_ask, health_fn=_mock_health)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _request(url: str, method: str = "GET", json_body: dict | None = None) -> tuple[int, str, dict[str, str]]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = {"Content-Type": "application/json"} if json_body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8"), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8"), dict(exc.headers)


def test_static_frontend_assets_served(ui_server: str) -> None:
    status, html, headers = _request(f"{ui_server}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    assert "Tarangini Softworks" in html
    assert 'id="ask-form"' in html

    status_css, css, headers_css = _request(f"{ui_server}/styles.css")
    assert status_css == 200
    assert "text/css" in headers_css.get("Content-Type", "")
    assert ".qa-feed" in css

    status_js, js, headers_js = _request(f"{ui_server}/app.js")
    assert status_js == 200
    assert "javascript" in headers_js.get("Content-Type", "")
    assert "/api/ask" in js


def test_health_and_samples_endpoints(ui_server: str) -> None:
    status, body, _ = _request(f"{ui_server}/api/health")
    assert status == 200
    health = json.loads(body)
    assert health["status"] == "ok"
    assert health["llm"]["available"] is True

    status_s, body_s, _ = _request(f"{ui_server}/api/samples")
    assert status_s == 200
    samples_payload = json.loads(body_s)
    assert isinstance(samples_payload["samples"], list)


def test_ask_requires_query_when_missing(ui_server: str) -> None:
    status, body, _ = _request(f"{ui_server}/api/ask", method="POST", json_body={"question": "   "})
    assert status == 400
    payload = json.loads(body)
    assert payload["status"] == "empty_question"
    assert payload["section"] is None
    assert "enter" in payload["answer"].lower()


def test_ask_returns_grounded_answer_and_section(ui_server: str) -> None:
    status, body, _ = _request(
        f"{ui_server}/api/ask",
        method="POST",
        json_body={"question": "How many earned leaves do I get?"},
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "answered"
    assert payload["ask_hr"] is False
    assert payload["section"] == "4.2 Earned leave"
    assert "18 days" in payload["answer"]
    assert len(payload["sources"]) == 1
    assert payload["sources"][0]["page_number"] == 7


def test_ask_returns_please_ask_hr_when_not_in_handbook(ui_server: str) -> None:
    status, body, _ = _request(
        f"{ui_server}/api/ask",
        method="POST",
        json_body={"question": "Does the company pay for my gym?"},
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "insufficient_context"
    assert payload["ask_hr"] is True
    assert payload["section"] is None
    assert payload["answer"] == REFUSAL_TEXT


def test_ask_maps_service_error_to_503(ui_server: str) -> None:
    status, body, _ = _request(
        f"{ui_server}/api/ask",
        method="POST",
        json_body={"question": "trigger_error"},
    )
    assert status == 503
    payload = json.loads(body)
    assert payload["status"] == "service_error"
    assert payload["ask_hr"] is False


def test_path_traversal_blocked(ui_server: str) -> None:
    status, _, _ = _request(f"{ui_server}/../.env")
    assert status in (403, 404)
