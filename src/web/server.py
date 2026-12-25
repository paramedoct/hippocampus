from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from conversation.context import MAX_MESSAGE_BYTES
from conversation.session import ConversationAction
from ollama_client import Ollama, OllamaError
from web.metrics import host_metrics
from web.profile import MAX_PROFILE_BYTES
from web.session import (
    MAX_SYSTEM_PROMPT_BYTES,
    WebSession,
    parse_system_prompt,
    recall_settings,
)

ASSETS = Path(__file__).with_name("static")
STATIC = {
    "/vendor/PretendardVariable.woff2": (
        "vendor/PretendardVariable.woff2",
        "font/woff2",
    ),
    "/": ("index.html", "text/html"),
    "/profile-cat.png": ("profile-cat.png", "image/png"),
    "/app.css": ("app.css", "text/css"),
    "/hud.js": ("hud.js", "text/javascript"),
    "/topics.js": ("topics.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
    "/response.js": ("response.js", "text/javascript"),
    "/vendor/markdown-it-15.0.3.min.js": (
        "vendor/markdown-it-15.0.3.min.js",
        "text/javascript",
    ),
    "/vendor/katex-0.19.1.min.js": ("vendor/katex-0.19.1.min.js", "text/javascript"),
}


def page(name: str) -> bytes:
    return (ASSETS / name).read_bytes().replace(
        b"      <!-- shared hud -->", (ASSETS / "hud.html").read_bytes()
    )


class BaseServer(ThreadingHTTPServer):
    def __init__(self, host: IPv4Address, port: int, handler: type[BaseHTTPRequestHandler]) -> None:
        self.bind_host = host
        super().__init__((str(host), port), handler)


class BaseHandler(BaseHTTPRequestHandler):
    server: BaseServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _allowed(self) -> bool:
        host = self.headers.get("Host", "")
        address, _, port = host.rpartition(":")
        origin = self.headers.get("Origin")
        try:
            if address == "localhost":
                valid_host = (
                    self.server.bind_host.is_loopback
                    or self.server.bind_host.is_unspecified
                )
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
            "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, object]) -> None:
        self._send(
            status, "application/json", json.dumps(payload, ensure_ascii=False).encode()
        )


class WebServer(BaseServer):
    def __init__(self, host: IPv4Address, port: int, session: WebSession) -> None:
        self.session = session
        super().__init__(host, port, WebHandler)


class WebHandler(BaseHandler):
    server: WebServer

    def do_GET(self) -> None:
        if not self._allowed():
            return
        url = urlsplit(self.path)
        if url.path in STATIC:
            name, mime = STATIC[url.path]
            self._send(200, mime, page(name) if url.path == "/" else (ASSETS / name).read_bytes())
        elif url.path == "/api/profile":
            self._json(200, dict(self.server.session.profile.current))
        elif url.path == "/api/state":
            try:
                after = max(0, int(parse_qs(url.query).get("after", ["0"])[0]))
            except ValueError:
                self._json(400, {"error": "Invalid event cursor."})
                return
            client_id = parse_qs(url.query).get("client_id", [""])[0]
            if len(client_id) <= 128:
                self.server.session.touch_client(client_id)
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

    def _memory_id(self) -> int | None:
        prefix = "/api/memories/"
        path = urlsplit(self.path).path
        value = path.removeprefix(prefix)
        if (
            path.startswith(prefix)
            and 0 < len(value) <= 19
            and value.isascii()
            and value.isdigit()
            and 0 < int(value) < 2**63
        ):
            return int(value)
        self._json(404, {"error": "Memory not found."})
        return None

    def do_PATCH(self) -> None:
        if not self._allowed():
            return
        memory_id = self._memory_id()
        if memory_id is None:
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send a JSON message."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256 * 1024:
                raise ValueError("Invalid edit size.")
            payload = json.loads(self.rfile.read(length))
            text = payload.get("text") if isinstance(payload, dict) else None
            original = payload.get("original") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not isinstance(original, str):
                raise TypeError("Provide the original and updated memory text.")
            text.encode()
            original.encode()
            record = self.server.session.store.edit_memory(memory_id, text, original)
        except (ValueError, TypeError) as error:
            self._json(400, {"error": str(error)})
            return
        except sqlite3.Error:
            self._json(503, {"error": "Unable to edit the memory. Try again."})
            return
        if record == "missing":
            self._json(404, {"error": "Memory not found."})
        elif record == "conflict":
            self._json(
                409,
                {
                    "error": "This memory changed. Copy your edits, close, and reopen it to see the latest text."
                },
            )
        else:
            self._json(200, {"record": asdict(record)})

    def do_DELETE(self) -> None:
        if not self._allowed():
            return
        memory_id = self._memory_id()
        if memory_id is None:
            return
        try:
            removed = self.server.session.store.delete_memory(memory_id)
        except sqlite3.Error:
            self._json(503, {"error": "Unable to delete the memory. Try again."})
            return
        if removed:
            self._json(200, {"deleted": True})
        else:
            self._json(404, {"error": "Memory not found."})

    def _save_profile(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > MAX_PROFILE_BYTES:
            self._json(413, {"error": "Profile photo is too large."})
            return
        if length <= 0:
            self._json(400, {"error": "Expected a profile."})
            return
        try:
            changes = json.loads(self.rfile.read(length))
            profile = self.server.session.profile.save(changes)
        except (ValueError, RecursionError) as error:
            self._json(400, {"error": str(error)})
            return
        except OSError:
            self._json(503, {"error": "Unable to save the profile. Try again."})
            return
        self._json(200, {"display_name": profile["display_name"]})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        if self.path not in (
            "/api/profile",
            "/api/messages",
            "/api/conversation/new",
            "/api/presence",
            "/api/recall/settings",
            "/api/system-prompt",
            "/api/consolidation",
            "/api/recall/preview",
        ):
            self._json(404, {"error": "Route not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send a JSON message."})
            return
        if self.path == "/api/profile":
            self._save_profile()
            return
        if self.path == "/api/system-prompt":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_SYSTEM_PROMPT_BYTES * 6 + 64:
                    raise ValueError("System prompt request is too large or empty.")
                prompt = parse_system_prompt(json.loads(self.rfile.read(length)))
            except ValueError:
                self._json(
                    400,
                    {
                        "error": f"Enter a system prompt of up to {MAX_SYSTEM_PROMPT_BYTES} UTF-8 bytes."
                    },
                )
                return
            try:
                self.server.session.save_system_prompt(prompt)
            except OSError:
                self._json(503, {"error": "Unable to save the system prompt."})
            else:
                self._json(200, {"system_prompt": prompt})
            return
        if self.path == "/api/presence":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 512:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                client_id = (
                    payload.get("client_id") if isinstance(payload, dict) else None
                )
                connected = (
                    payload.get("connected", True)
                    if isinstance(payload, dict)
                    else None
                )
                if (
                    not isinstance(client_id, str)
                    or not client_id
                    or len(client_id) > 128
                    or type(connected) is not bool
                ):
                    raise ValueError
            except (ValueError, UnicodeError, json.JSONDecodeError):
                self._json(400, {"error": "Invalid browser presence."})
                return
            if connected:
                self.server.session.touch_client(client_id)
            else:
                self.server.session.release_client(client_id)
            self._json(200, {"accepted": True})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_MESSAGE_BYTES * 8:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if self.path == "/api/recall/preview":
                query = payload.get("query") if isinstance(payload, dict) else None
                if (
                    not isinstance(query, str)
                    or len(query.encode()) > MAX_MESSAGE_BYTES
                ):
                    self._json(400, {"error": "Invalid preview query."})
                    return
                try:
                    candidates = self.server.session.preview_recall(query)
                except (OllamaError, sqlite3.Error):
                    self._json(
                        503, {"error": "Memory search is temporarily unavailable."}
                    )
                    return
                self._json(200, {"candidates": candidates})
                return
            if self.path == "/api/consolidation":
                action = payload.get("action") if isinstance(payload, dict) else None
                key = payload.get("id") if isinstance(payload, dict) else None
                session = self.server.session
                turns = payload.get("turns") if isinstance(payload, dict) else None
                if action == "run" and key is None and turns is None:
                    key = session.store.prepare_consolidation()
                    if key is None:
                        self._json(404, {"error": "No current chat to run."})
                        return
                elif (
                    action in ("run", "discard")
                    and type(key) is int
                    and 0 < key < 2**63
                    and type(turns) is int
                    and turns > 0
                ):
                    if not session.store.prepare_consolidation(
                        key, turns, discard=action == "discard"
                    ):
                        self._json(
                            409, {"error": "Current chat changed. Check the queue and try again."}
                        )
                        return
                elif (
                    action in ("run", "discard", "retry")
                    and turns is None
                    and type(key) is int
                    and 0 < key < 2**63
                ):
                    if not session.store.control_consolidation(key, action):
                        self._json(404, {"error": "Queue item no longer exists."})
                        return
                else:
                    self._json(400, {"error": "Invalid consolidation action."})
                    return
                if action == "discard":
                    session.trace.emit(
                        "memory.extraction_discarded",
                        scope="background",
                        turn_id=key,
                    )
                else:
                    session.request_consolidation(key)
                self._json(202, {"accepted": True})
                return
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
            message: str | ConversationAction
            if self.path == "/api/conversation/new":
                if payload != {}:
                    raise ValueError
                message = ConversationAction.RESET
            else:
                text = payload.get("message") if isinstance(payload, dict) else None
                if (
                    not isinstance(text, str)
                    or not text.strip()
                    or len(text.encode()) > MAX_MESSAGE_BYTES
                ):
                    raise ValueError
                message = text.strip()
        except sqlite3.Error:
            self._json(
                503, {"error": "The memory database is temporarily unavailable."}
            )
            return
        except (ValueError, UnicodeError):
            self._json(
                400,
                {"error": f"Enter a message of up to {MAX_MESSAGE_BYTES} UTF-8 bytes."},
            )
            return
        if self.server.session.submit(message):
            self._json(202, {"accepted": True})
        else:
            self._json(409, {"error": "The chat is busy or has stopped."})


def serve(
    host: str,
    port: int,
    database: Path,
    ollama: Ollama,
    *,
    settings: tuple[float, float],
) -> None:
    if not 0 <= port <= 65535:
        raise ValueError("Use a port from 0 to 65535")
    bind_address = IPv4Address(host)
    session = WebSession(database, ollama, settings=settings)
    session.start_presence_monitor()
    with WebServer(bind_address, port, session) as server:
        address = "<pi-ip>" if bind_address.is_unspecified else str(bind_address)
        print(
            f"Hippocampus inspector: http://{address}:{server.server_port}", flush=True
        )
        session.thread.start()
        try:
            server.serve_forever()
        finally:
            session.close()
