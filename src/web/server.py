from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from pathlib import Path

ASSETS = Path(__file__).with_name("static")
STATIC = {
    "/vendor/PretendardVariable.woff2": (
        "vendor/PretendardVariable.woff2",
        "font/woff2",
    ),
    "/": ("topics.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/hud.js": ("hud.js", "text/javascript"),
    "/topics.js": ("topics.js", "text/javascript"),
}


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
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, object]) -> None:
        self._send(
            status, "application/json", json.dumps(payload, ensure_ascii=False).encode()
        )
