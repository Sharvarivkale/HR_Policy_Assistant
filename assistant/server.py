"""Local HTTP server integrating the HR Policy Assistant RAG backend with the web UI.

Serves the static HTML/CSS/JS frontend from `frontend/` and exposes JSON endpoints:
- `GET /api/health`  : Handbook and LLM/Ollama availability metadata
- `GET /api/samples` : Sample handbook questions from `data/sample_qa.json`
- `POST /api/ask`    : Answers an employee query via `assistant.qa.answer_with_rag`
"""
from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from .llm import REFUSAL_TEXT, check_ollama_health, get_llm_config
from .qa import _get_retriever, answer_with_rag, handbook_path
from .rag import RAGResponse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FRONTEND_DIR = ROOT / "frontend"
DEFAULT_SAMPLES_PATH = ROOT / "data" / "sample_qa.json"
MAX_REQUEST_BYTES = 64 * 1024  # 64 KB cap for JSON query payloads


def _response_to_payload(response: RAGResponse | dict[str, Any]) -> dict[str, Any]:
    """Normalize `RAGResponse` or dict into the JSON schema expected by the web UI."""
    payload = response.to_dict() if hasattr(response, "to_dict") else dict(response)
    answer_text = str(payload.get("answer") or "").strip()
    section = payload.get("section")
    status = str(payload.get("status") or "answered")

    is_ask_hr = (
        status == "insufficient_context"
        or (section is None and answer_text.lower() == REFUSAL_TEXT.lower())
        or (section is None and "please ask hr" in answer_text.lower() and status != "service_error")
    )
    if is_ask_hr and status != "empty_question":
        status = "insufficient_context"
        answer_text = REFUSAL_TEXT
        section = None

    payload["answer"] = answer_text
    payload["section"] = section
    payload["status"] = status
    payload["ask_hr"] = is_ask_hr
    payload.setdefault("sources", [])
    return payload


def load_sample_questions(samples_path: Path | None = None) -> list[dict[str, Any]]:
    """Load sample questions from `data/sample_qa.json` if present."""
    path = samples_path or DEFAULT_SAMPLES_PATH
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("question"), str):
            cleaned.append(
                {
                    "question": item["question"],
                    "section": item.get("section"),
                    "answer": item.get("answer"),
                }
            )
    return cleaned


class HRUIRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for static frontend assets and HR assistant API routes."""

    server_version = "TaranginiHRAssistant/1.0"

    def __init__(
        self,
        *args: Any,
        frontend_dir: Path = DEFAULT_FRONTEND_DIR,
        samples_path: Path = DEFAULT_SAMPLES_PATH,
        ask_fn: Callable[[str], RAGResponse | dict[str, Any]] = answer_with_rag,
        health_fn: Callable[[], dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        self.frontend_dir = frontend_dir.resolve()
        self.samples_path = samples_path
        self.ask_fn = ask_fn
        self.health_fn = health_fn or self._default_health
        super().__init__(*args, **kwargs)

    @staticmethod
    def _default_health() -> dict[str, Any]:
        cfg = get_llm_config()
        ollama = check_ollama_health(base_url=cfg.base_url, timeout=2.5)
        hb_path = handbook_path()
        return {
            "status": "ok",
            "handbook": {
                "filename": hb_path.name,
                "exists": hb_path.is_file(),
            },
            "llm": {
                "model": cfg.model,
                "base_url": cfg.base_url,
                "available": bool(ollama.get("available")),
                "models": ollama.get("models", []),
                "error": ollama.get("error"),
            },
        }

    def log_message(self, format: str, *args: Any) -> None:
        """Keep server logs concise and avoid noisy tracebacks during tests."""
        return

    def _send_json(self, status_code: int, payload: dict[str, Any] | list[Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        resolved = file_path.resolve()
        if self.frontend_dir not in resolved.parents and resolved != self.frontend_dir:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied."})
            return
        if not resolved.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return

        content = resolved.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(resolved))
        if resolved.suffix == ".js":
            mime_type = "application/javascript"
        elif resolved.suffix == ".css":
            mime_type = "text/css"
        elif resolved.suffix == ".html":
            mime_type = "text/html"
        content_type = f"{mime_type or 'application/octet-stream'}; charset=utf-8"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path).path

        if parsed_path == "/api/health":
            self._send_json(HTTPStatus.OK, self.health_fn())
            return

        if parsed_path == "/api/samples":
            self._send_json(HTTPStatus.OK, {"samples": load_sample_questions(self.samples_path)})
            return

        if parsed_path in ("", "/"):
            self._send_file(self.frontend_dir / "index.html")
            return

        rel = unquote(parsed_path.lstrip("/"))
        if not rel or ".." in Path(rel).parts:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid path."})
            return
        self._send_file(self.frontend_dir / rel)

    def do_POST(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path != "/api/ask":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
            return

        content_length_raw = self.headers.get("Content-Length", "0")
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "status": "empty_question",
                    "error": "No query provided. Please enter your HR question.",
                    "answer": "Please enter a question so I can check the HR handbook for you.",
                    "section": None,
                    "sources": [],
                    "ask_hr": False,
                },
            )
            return

        if content_length > MAX_REQUEST_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body too large."})
            return

        raw_body = self.rfile.read(content_length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be valid JSON."})
            return

        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object."})
            return

        question = data.get("question")
        if not isinstance(question, str) or not " ".join(question.split()).strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "status": "empty_question",
                    "error": "No query provided. Please enter your HR question.",
                    "answer": "Please enter a question so I can check the HR handbook for you.",
                    "section": None,
                    "sources": [],
                    "ask_hr": False,
                },
            )
            return

        try:
            result = self.ask_fn(question)
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {
                    "status": "service_error",
                    "error": str(exc),
                    "error_type": "unexpected_error",
                    "answer": f"Unexpected server error: {exc}",
                    "section": None,
                    "sources": [],
                    "ask_hr": False,
                },
            )
            return

        payload = _response_to_payload(result)
        status_code = HTTPStatus.SERVICE_UNAVAILABLE if payload.get("status") == "service_error" else HTTPStatus.OK
        self._send_json(status_code, payload)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    frontend_dir: Path = DEFAULT_FRONTEND_DIR,
    samples_path: Path = DEFAULT_SAMPLES_PATH,
    ask_fn: Callable[[str], RAGResponse | dict[str, Any]] = answer_with_rag,
    health_fn: Callable[[], dict[str, Any]] | None = None,
) -> ThreadingHTTPServer:
    """Build a configured `ThreadingHTTPServer` for the HR Policy Assistant web UI."""
    handler_cls = partial(
        HRUIRequestHandler,
        frontend_dir=frontend_dir,
        samples_path=samples_path,
        ask_fn=ask_fn,
        health_fn=health_fn,
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    preload: bool = True,
) -> None:
    """Optionally pre-warm the handbook retriever index and run the HTTP server."""
    if preload:
        print(f"Loading HR handbook index from {handbook_path()} ...")
        _get_retriever()
        print("Handbook index ready.")

    server = create_server(host=host, port=port)
    url = f"http://{host}:{server.server_address[1]}"
    print(f"HR Policy Assistant UI running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HR Policy Assistant UI...")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the HR Policy Assistant Web UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--no-preload", action="store_true", help="Skip preloading the FAISS index on startup")
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port, preload=not args.no_preload)


if __name__ == "__main__":
    main()
