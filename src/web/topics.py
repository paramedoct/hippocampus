"""Local journal dashboard and background topic processing."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from ipaddress import IPv4Address
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time
from urllib.parse import parse_qs, urlsplit

import config
from memory.journal import pending_count, read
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
        self.store.migrate_legacy(client, self.minimum)
        self.store.merge_similar_topics(self.minimum)
        self.error = ""
        self.stop = Event()
        self.phase = "starting"
        self.phase_started = monotonic()
        self.last_response_ms: float | None = None
        self.last_embedding_ms: float | None = None
        self.backlog_entries = 0
        self.current_batch = 0
        self.current_topic_id: int | None = None
        self.current_topic_entries = 0

    def _set_progress(self, phase: str, topic_id: int, input_count: int) -> None:
        self._set_phase(phase)
        self.current_topic_id = topic_id
        self.current_topic_entries = input_count

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_started = monotonic()

    def process(self) -> None:
        while not self.stop.is_set():
            try:
                cursor = self.store.cursor()
                entries = read(cursor)
                self.backlog_entries = (
                    pending_count(cursor) if len(entries) == BATCH_SIZE else len(entries)
                )
                if not entries:
                    self.store.mark_checked()
                    self._set_phase("idle")
                    self.current_batch = 0
                    self.stop.wait(2)
                    continue
                self.current_batch = len(entries)
                self._set_phase("embedding")
                started = monotonic()
                self.store.process_entries(
                    self.client,
                    entries,
                    self.minimum,
                    on_phase=self._set_phase,
                    on_progress=self._set_progress,
                )
                elapsed = round((monotonic() - started) * 1000, 1)
                self.last_embedding_ms = elapsed
                self.last_response_ms = elapsed
                self.error = ""
                self.backlog_entries = max(0, self.backlog_entries - len(entries))
                self.current_batch = 0
                self.current_topic_id = None
                self.current_topic_entries = 0
                self._set_phase("idle")
            except (OllamaError, OSError, ValueError, sqlite3.Error) as error:
                self.error = type(error).__name__
                self._set_phase("error")
                logger.warning("Topic processing paused: %s", self.error)
                self.stop.wait(15)

    def snapshot(self) -> dict[str, object]:
        insights = self.store.insights()
        with self.store.connect() as db:
            checked = db.execute("SELECT checked FROM progress").fetchone()[0]
        return {
            "topics": insights["topics"],
            "compactions": insights["compactions"],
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
                "batch_entries": self.current_batch,
                "topic_id": self.current_topic_id,
                "topic_entries": self.current_topic_entries,
                "backlog_entries": self.backlog_entries,
                "consolidation_remaining": self.backlog_entries,
                "last_compaction": insights["compactions"][0]
                if insights["compactions"]
                else None,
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
        url = urlsplit(self.path)
        path = url.path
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
        elif match := re.fullmatch(r"/api/(topics|compactions)/([1-9][0-9]{0,18})/entries", path):
            scope, value = match.groups()
            try:
                params = parse_qs(url.query, keep_blank_values=True)
                before = int(params["before"][0]) if "before" in params else None
                if int(value) >= 2**63 or (before is not None and not 0 < before < 2**63):
                    raise ValueError
                result = self.server.monitor.store.entries_page(scope, int(value), before)
            except ValueError:
                self._json(400, {"error": "Invalid entry request."})
            except sqlite3.Error:
                self._json(503, {"error": "Journal temporarily unavailable."})
            else:
                if result is None:
                    self._json(404, {"error": "Journal record not found."})
                else:
                    self._json(200, result)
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
            monitor.store.merge_similar_topics(score)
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
