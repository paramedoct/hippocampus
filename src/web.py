from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from pathlib import Path
from queue import Queue
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from time import monotonic
from typing import Protocol
from urllib.parse import parse_qs, urlsplit

from .chat import MAX_MESSAGE_BYTES
from .memory import MemoryStore
from .ollama import Ollama, OllamaError
from .trace import Trace

ASSETS = Path(__file__).with_name("web_ui")
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/response.js": ("response.js", "text/javascript"),
    "/vendor/markdown-it-15.0.3.min.js": (
        "vendor/markdown-it-15.0.3.min.js",
        "text/javascript",
    ),
    "/vendor/katex-0.19.1.min.js": ("vendor/katex-0.19.1.min.js", "text/javascript"),
}


class ChatRunner(Protocol):
    def __call__(
        self,
        args: argparse.Namespace,
        ollama: Ollama,
        *,
        console: Trace,
        read_input: Callable[[], str],
    ) -> None: ...


@lru_cache(maxsize=1)
def host_metrics(_sample_interval: int) -> dict[str, int | float | None]:
    metrics: dict[str, int | float | None] = {
        "ram_used_bytes": None,
        "ram_total_bytes": None,
        "cpu_temp_c": None,
    }
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(value.split()[0]) * 1024
        total, available = values["MemTotal"], values["MemAvailable"]
        metrics["ram_total_bytes"] = total
        metrics["ram_used_bytes"] = max(0, total - available)
    except (OSError, ValueError, KeyError, IndexError):
        pass
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "cpu-thermal":
                metrics["cpu_temp_c"] = int((zone / "temp").read_text()) / 1000
                break
        except (OSError, ValueError):
            continue
    return metrics


def recall_settings(payload: object) -> tuple[float, float]:
    if not isinstance(payload, dict):
        raise ValueError("Expected recall settings.")
    score, gap = payload.get("min_score"), payload.get("min_gap")
    if (
        not isinstance(score, (int, float))
        or not isinstance(gap, (int, float))
        or isinstance(score, bool)
        or isinstance(gap, bool)
        or not -1 <= score <= 1
        or not 0 <= gap <= 2
    ):
        raise ValueError("Use a score from -1 to 1 and a gap from 0 to 2.")
    return float(score), float(gap)


class WebSession:
    def __init__(
        self, args: argparse.Namespace, ollama: Ollama, run_chat: ChatRunner
    ) -> None:
        self.store = MemoryStore(args.db)
        self.lock = Lock()
        self.args = args
        self.settings_path = args.db.with_suffix(args.db.suffix + ".recall.json")
        self.settings = (getattr(args, "min_score", 0.55), getattr(args, "min_gap", 0.04))
        if self.settings_path.exists():
            self.settings = recall_settings(
                json.loads(self.settings_path.read_text(encoding="utf-8"))
            )
        args.min_score, args.min_gap = self.settings
        self.messages: Queue[str | None] = Queue()
        self.events: list[dict[str, object]] = []
        self.pending_at: float | None = None
        self.draft = ""
        self.error: str | None = None
        self.closed = False
        self.model = ollama.chat_model
        self.embedding_model = ollama.embedding_model
        self.trace = Trace(
            terminal=False, path=None, context=True, listener=self._record
        )
        ollama = replace(ollama, on_chat_chunk=self._receive_chunk)
        self.thread = Thread(
            target=self._run, args=(args, ollama, run_chat), daemon=True
        )

    def _run(
        self, args: argparse.Namespace, ollama: Ollama, run_chat: ChatRunner
    ) -> None:
        try:
            run_chat(args, ollama, console=self.trace, read_input=self._read_input)
        except (OllamaError, OSError, sqlite3.Error, ValueError) as error:
            with self.lock:
                self.error = str(error)
        finally:
            with self.lock:
                self.draft = ""
                self.closed = True
                self.pending_at = None

    def save_settings(self, settings: tuple[float, float]) -> None:
        with self.lock:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.settings_path.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                try:
                    json.dump({"min_score": settings[0], "min_gap": settings[1]}, file)
                    file.flush()
                    temporary.replace(self.settings_path)
                finally:
                    temporary.unlink(missing_ok=True)
            self.settings = settings

    def _read_input(self) -> str:
        message = self.messages.get()
        if message is None:
            raise EOFError
        with self.lock:
            self.args.min_score, self.args.min_gap = self.settings
        return message

    def _receive_chunk(self, text: str | None) -> None:
        with self.lock:
            self.draft = self.draft + text if text is not None else ""

    def _record(self, event: dict[str, object]) -> None:
        with self.lock:
            self.events.append(deepcopy(event))
            if event["event"] in ("turn.finished", "context.reset"):
                self.draft = ""
                self.pending_at = None

    def submit(self, message: str) -> bool:
        with self.lock:
            if self.pending_at is not None or self.closed:
                return False
            self.pending_at = monotonic()
            self.messages.put(message)
            return True

    def snapshot(self, after: int) -> dict[str, object]:
        with self.lock:
            return {
                "model": self.model,
                "embedding_model": self.embedding_model,
                "session": self.trace.session,
                "events": self.events[after:],
                "cursor": len(self.events),
                "busy_ms": round((monotonic() - self.pending_at) * 1000)
                if self.pending_at is not None
                else None,
                "draft": self.draft,
                "recall_settings": {
                    "min_score": self.settings[0], "min_gap": self.settings[1]
                },
                "error": self.error,
                "closed": self.closed,
            }

    def close(self) -> None:
        self.messages.put(None)
        self.thread.join(timeout=1)


class WebServer(ThreadingHTTPServer):
    def __init__(self, host: IPv4Address, port: int, session: WebSession) -> None:
        self.session = session
        self.bind_host = host
        super().__init__((str(host), port), WebHandler)


class WebHandler(BaseHTTPRequestHandler):
    server: WebServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _allowed(self) -> bool:
        host = self.headers.get("Host", "")
        address, _, port = host.rpartition(":")
        origin = self.headers.get("Origin")
        try:
            if address == "localhost" and self.server.bind_host.is_loopback:
                valid_host = True
            else:
                target = IPv4Address(address)
                valid_host = (
                    self.server.bind_host.is_unspecified
                    or target == self.server.bind_host
                )
        except ValueError:
            valid_host = False
        if (
            not valid_host
            or port != str(self.server.server_port)
            or (origin is not None and origin != f"http://{host}")
        ):
            self._json(403, {"error": "Use the inspector's IP address and port."})
            return False
        return True

    def _send(self, status: int, mime: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, object]) -> None:
        self._send(
            status, "application/json", json.dumps(payload, ensure_ascii=False).encode()
        )

    def do_GET(self) -> None:
        if not self._allowed():
            return
        url = urlsplit(self.path)
        if url.path in STATIC:
            name, mime = STATIC[url.path]
            self._send(200, mime, (ASSETS / name).read_bytes())
        elif url.path == "/api/state":
            try:
                after = max(0, int(parse_qs(url.query).get("after", ["0"])[0]))
            except ValueError:
                self._json(400, {"error": "Invalid event cursor."})
                return
            state = self.server.session.snapshot(after)
            state["host_metrics"] = host_metrics(int(monotonic() // 2))
            self._json(200, state)
        elif url.path == "/api/memories":
            store = self.server.session.store
            try:
                self._json(
                    200,
                    {
                        "records": store.memory_records(),
                    },
                )
            except sqlite3.Error:
                self._json(
                    503, {"error": "The memory database is temporarily unavailable."}
                )
        else:
            self._json(404, {"error": "Route not found."})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        if self.path not in ("/api/messages", "/api/conversation/new", "/api/recall/settings"):
            self._json(404, {"error": "Route not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send a JSON message."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_MESSAGE_BYTES * 8:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if self.path == "/api/recall/settings":
                try:
                    self.server.session.save_settings(recall_settings(payload))
                except ValueError as error:
                    self._json(400, {"error": str(error)})
                except OSError:
                    self._json(503, {"error": "Unable to save recall settings."})
                else:
                    self._json(200, {"saved": True})
                return
            message = (
                "/new"
                if self.path == "/api/conversation/new" and payload == {}
                else payload.get("message")
                if self.path == "/api/messages" and isinstance(payload, dict)
                else None
            )
            if (
                not isinstance(message, str)
                or not message.strip()
                or len(message.encode()) > MAX_MESSAGE_BYTES
            ):
                raise ValueError
        except (ValueError, UnicodeError):
            self._json(
                400,
                {"error": f"Enter a message of up to {MAX_MESSAGE_BYTES} UTF-8 bytes."},
            )
            return
        if message.strip() == "/quit":
            self._json(400, {"error": "Close the server from its terminal."})
        elif self.server.session.submit(message.strip()):
            self._json(202, {"accepted": True})
        else:
            self._json(409, {"error": "The chat is busy or has stopped."})


def serve(args: argparse.Namespace, ollama: Ollama, run_chat: ChatRunner) -> None:
    if not 0 <= args.port <= 65535:
        raise ValueError("Use a port from 0 to 65535")
    host = IPv4Address(args.host)
    session = WebSession(args, ollama, run_chat)
    with WebServer(host, args.port, session) as server:
        address = "<pi-ip>" if host.is_unspecified else str(host)
        print(
            f"Hippocampus inspector: http://{address}:{server.server_port}", flush=True
        )
        session.thread.start()
        try:
            server.serve_forever()
        finally:
            session.close()
