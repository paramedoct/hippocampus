"""Local journal dashboard and background topic processing."""

from __future__ import annotations

import json
import logging
import sqlite3
from ipaddress import IPv4Address
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import config
from memory.topics import BATCH_SIZE, IGNORED_SOURCES, Topics
from ollama_client import Ollama, OllamaError
from web.metrics import host_metrics
from web.profile import MAX_PROFILE_BYTES, ProfileStore
from web.server import ASSETS, STATIC, BaseHandler, BaseServer, page
from web.session import WebSession, recall_settings

logger = logging.getLogger(__name__)


class Monitor:
    def __init__(self, path: Path, client: Ollama, minimum: float) -> None:
        self.store = Topics(path, client.embedding_model)
        self.store.prune_sources(IGNORED_SOURCES)
        self.store.sanitize_summaries()
        self.client = client
        self.settings = path.with_suffix(".settings.json")
        if self.settings.exists():
            minimum = recall_settings(json.loads(self.settings.read_text()))[0]
        self.minimum = minimum
        self.error = ""
        self.stop = Event()
        self.phase = "starting"
        self.phase_started = monotonic()
        self.last_response_ms: float | None = None
        self.last_embedding_ms: float | None = None

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_started = monotonic()

    def process(self) -> None:
        while not self.stop.is_set():
            try:
                self._set_phase("embedding")
                started = monotonic()
                count = self.store.assign(self.client, self.minimum)
                self.last_embedding_ms = round((monotonic() - started) * 1000, 1)
                self.error = ""
                if count < BATCH_SIZE:
                    self._set_phase("compacting")
                    started = monotonic()
                    summarized = self.store.summarize(self.client)
                    self.last_response_ms = round((monotonic() - started) * 1000, 1)
                    if not summarized:
                        self._set_phase("idle")
                        self.stop.wait(2)
            except (OllamaError, OSError, ValueError, sqlite3.Error) as error:
                self.error = type(error).__name__
                self._set_phase("error")
                logger.warning("Topic processing paused: %s", self.error)
                self.stop.wait(15)

    def snapshot(self) -> dict[str, object]:
        with self.store.connect() as db:
            checked = db.execute("SELECT checked FROM progress").fetchone()[0]
            topics = db.execute(
                """SELECT id,summary,count,updated,
                   EXISTS(SELECT 1 FROM entries WHERE topic=t.id AND id>t.summarized) AS pending
                   FROM topics t ORDER BY updated DESC,id DESC"""
            ).fetchall()
            pending = db.execute(
                "SELECT count(*) FROM entries WHERE topic IS NULL"
            ).fetchone()[0]
        return {
            "topics": [dict(row) for row in topics],
            "pending": pending,
            "checked": checked,
            "error": self.error
            or ("Collector delayed" if checked and time() - checked > 120 else ""),
            "min_score": self.minimum,
            "model": self.client.chat_model,
            "embedding_model": self.client.embedding_model,
            "host_metrics": host_metrics(int(monotonic() // 2)),
            "processing": {
                "phase": self.phase,
                "elapsed_ms": round((monotonic() - self.phase_started) * 1000, 1),
                "last_response_ms": self.last_response_ms,
                "last_embedding_ms": self.last_embedding_ms,
            },
        }


class TopicServer(BaseServer):
    def __init__(self, address: IPv4Address, port: int, monitor: Monitor) -> None:
        self.profile = ProfileStore(monitor.store.path.with_name(config.MEMORY_DB.name))
        self.monitor = monitor
        super().__init__(address, port, TopicHandler)


class TopicHandler(BaseHandler):
    server: TopicServer

    def do_GET(self) -> None:
        if not self._allowed():
            return
        path = urlsplit(self.path).path
        if path == "/":
            self._send(200, "text/html", page("topics.html"))
        elif path in (
            "/app.css",
            "/hud.js",
            "/topics.js",
            "/vendor/PretendardVariable.woff2",
        ):
            name, mime = STATIC[path]
            self._send(200, mime, (ASSETS / name).read_bytes())
        elif path == "/api/profile":
            self._json(200, dict(self.server.profile.current))
        elif path == "/api/topics":
            self._json(200, self.server.monitor.snapshot())
        else:
            self._json(404, {"error": "Unknown route"})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        if self.path == "/api/profile":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_PROFILE_BYTES:
                self._json(413, {"error": "Profile request is too large."})
                return
            try:
                profile = self.server.profile.save(
                    json.loads(self.rfile.read(length))
                )
            except (ValueError, RecursionError) as error:
                self._json(400, {"error": str(error)})
            except OSError:
                self._json(503, {"error": "Unable to save the profile."})
            else:
                self._json(200, {"display_name": profile["display_name"]})
            return
        if self.path != "/api/recall/settings":
            self._json(404, {"error": "Unknown route"})
            return
        monitor = self.server.monitor
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= 256
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError
            score = recall_settings(json.loads(self.rfile.read(length)))[0]
            WebSession._write_settings(monitor.settings, {"min_score": score})
            monitor.minimum = score
        except ValueError:
            self._json(400, {"error": "Invalid minimum similarity"})
        except OSError:
            self._json(503, {"error": "Unable to save threshold"})
        else:
            self._json(200, {"min_score": score})


def serve_topics(host: str, port: int, path: Path, client: Ollama, minimum: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(path, client, minimum)
    with TopicServer(IPv4Address(host), port, monitor) as server:
        worker = Thread(target=monitor.process, daemon=True, name="journal-topics")
        worker.start()
        try:
            server.serve_forever()
        finally:
            monitor.stop.set()
            worker.join(timeout=2)
