"""Convenience launcher for the Tarangini Softworks HR Policy Assistant Web UI."""
from __future__ import annotations

import argparse
import threading
import webbrowser

from assistant.qa import _get_retriever, handbook_path
from assistant.server import create_server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the HR Policy Assistant Web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser tab")
    parser.add_argument("--no-preload", action="store_true", help="Skip preloading the handbook index on startup")
    args = parser.parse_args(argv)

    if not args.no_preload:
        print(f"Loading HR handbook index from {handbook_path()} ...")
        _get_retriever()
        print("Handbook index ready.")

    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"HR Policy Assistant UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HR Policy Assistant UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
