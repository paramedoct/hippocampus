from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from queue import Queue
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import monotonic

from config import MIN_GAP, MIN_SCORE
from conversation.context import DEFAULT_SYSTEM_PROMPT
from conversation.session import (
    ConsolidationRun,
    ConversationAction,
    ConversationRunner,
    TurnInput,
    run_conversation,
)
from events import Trace
from memory import MemoryStore
from ollama_client import Ollama, OllamaError
from web.profile import ProfileStore

MAX_SYSTEM_PROMPT_BYTES = 8000
BROWSER_LEASE_SECONDS = 30.0
PRESENCE_POLL_SECONDS = 5.0


def parse_system_prompt(payload: object) -> str:
    prompt = payload.get("system_prompt") if isinstance(payload, dict) else None
    if isinstance(prompt, str) and len(prompt.encode()) <= MAX_SYSTEM_PROMPT_BYTES:
        return prompt if prompt.strip() else ""
    raise ValueError(
        f"Enter a system prompt of up to {MAX_SYSTEM_PROMPT_BYTES} UTF-8 bytes."
    )


def recall_settings(payload: object) -> tuple[float, float]:
    if not isinstance(payload, dict):
        raise ValueError("Expected recall settings.")  # noqa: TRY004
    score, gap = payload.get("min_score"), payload.get("min_gap", MIN_GAP)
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
        self,
        database: Path,
        ollama: Ollama,
        *,
        settings: tuple[float, float] = (MIN_SCORE, MIN_GAP),
        run: ConversationRunner = run_conversation,
    ) -> None:
        self.store = MemoryStore(database)
        self.profile = ProfileStore(database)
        self.lock = Lock()
        self.settings_path = database.with_suffix(database.suffix + ".recall.json")
        self.settings = settings
        if self.settings_path.exists():
            self.settings = recall_settings(
                json.loads(self.settings_path.read_text(encoding="utf-8"))
            )
        self.prompt_path = database.with_suffix(database.suffix + ".prompt.json")
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        if self.prompt_path.exists():
            self.system_prompt = parse_system_prompt(
                json.loads(self.prompt_path.read_text(encoding="utf-8"))
            )
        self.messages: Queue[TurnInput | ConversationAction | ConsolidationRun | None] = Queue()
        self.events: list[dict[str, object]] = []
        self.consolidation_active: int | None = None
        self.requested_runs: set[int] = set()
        self.pending_at: float | None = None
        self.draft = ""
        self.error: str | None = None
        self.closed = False
        self.model = ollama.chat_model
        self.embedding_model = ollama.embedding_model
        self.preview_ollama = ollama
        self._clients: dict[str, float] = {}
        self._presence_stop = Event()
        self._presence_thread: Thread | None = None
        self.trace = Trace(context=True, listener=self._record)
        client = replace(ollama, trace=self.trace, on_chat_chunk=self._receive_chunk)
        self.thread = Thread(target=self._run, args=(client, run), daemon=True)

    def start_presence_monitor(self) -> None:
        if self._presence_thread is not None:
            return
        self._presence_thread = Thread(
            target=self._monitor_presence, name="browser-presence", daemon=True
        )
        self._presence_thread.start()

    def _monitor_presence(self) -> None:
        while not self._presence_stop.wait(PRESENCE_POLL_SECONDS):
            self.expire_clients()

    def touch_client(self, client_id: str, *, now: float | None = None) -> None:
        if not client_id:
            return
        with self.lock:
            self._clients[client_id] = monotonic() if now is None else now

    def release_client(self, client_id: str, *, now: float | None = None) -> bool:
        with self.lock:
            self._clients.pop(client_id, None)
        return self.expire_clients(now=now)

    def expire_clients(self, *, now: float | None = None) -> bool:
        current = monotonic() if now is None else now
        with self.lock:
            self._clients = {
                client_id: seen
                for client_id, seen in self._clients.items()
                if current - seen < BROWSER_LEASE_SECONDS
            }
        return False

    def _run(self, ollama: Ollama, run: ConversationRunner) -> None:
        try:
            run(self.store, ollama, self.messages.get, self.settings)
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
            self._write_settings(
                self.settings_path, {"min_score": settings[0], "min_gap": settings[1]}
            )
            self.settings = settings

    def preview_recall(self, query: str) -> list[dict[str, object]]:
        notes = self.store.notes()
        if not query.strip() or not notes:
            return []
        scores = self.store.score_passages(
            self.preview_ollama, query, [(note, note.text) for note in notes]
        )
        minimum = self.settings[0]
        ranked = sorted(
            zip(notes, scores, strict=True), key=lambda item: item[1], reverse=True
        )
        return [
            {
                "id": note.id,
                "text": note.text,
                "score": round(score, 4),
                "matched": score >= minimum,
            }
            for note, score in ranked[:5]
        ]

    def save_system_prompt(self, prompt: str) -> None:
        with self.lock:
            self._write_settings(self.prompt_path, {"system_prompt": prompt})
            self.system_prompt = prompt

    @staticmethod
    def _write_settings(path: Path, payload: dict[str, float] | dict[str, str]) -> None:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            try:
                json.dump(payload, file)
                file.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def _receive_chunk(self, text: str | None) -> None:
        with self.lock:
            self.draft = self.draft + text if text is not None else ""

    def _record(self, event: dict[str, object]) -> None:
        with self.lock:
            self.events.append(deepcopy(event))
            if event["event"] == "memory.extraction_started":
                turn_id = event.get("turn_id")
                self.consolidation_active = turn_id if type(turn_id) is int else None
            elif event["event"] in (
                "memory.extraction_finished",
                "memory.extraction_postponed",
                "memory.extraction_discarded",
            ):
                turn_id = event.get("turn_id")
                if type(turn_id) is int:
                    self.requested_runs.discard(turn_id)
                if turn_id == self.consolidation_active:
                    self.consolidation_active = None
            if event["event"] in ("turn.finished", "context.reset"):
                self.draft = ""
                self.pending_at = None

    def submit(self, message: str | ConversationAction) -> bool:
        with self.lock:
            if self.pending_at is not None or self.closed:
                return False
            self.pending_at = monotonic()
            request = (
                TurnInput(message, *self.settings, system_prompt=self.system_prompt)
                if isinstance(message, str)
                else message
            )
            self.messages.put(request)
            return True

    def request_consolidation(self, key: int) -> None:
        with self.lock:
            if key not in self.requested_runs:
                self.requested_runs.add(key)
                self.messages.put(ConsolidationRun(key))

    def snapshot(self, after: int) -> dict[str, object]:
        queue = self.store.consolidation_queue()
        with self.lock:
            for job in queue:
                if job["id"] == self.consolidation_active:
                    job["status"] = "processing"
                elif job["id"] in self.requested_runs:
                    job["status"] = "requested"
            return {
                "consolidation_queue": queue,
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
                    "min_score": self.settings[0],
                    "min_gap": self.settings[1],
                },
                "system_prompt": self.system_prompt,
                "error": self.error,
                "closed": self.closed,
            }

    def close(self) -> None:
        self._presence_stop.set()
        if self._presence_thread is not None:
            self._presence_thread.join(timeout=1)
        self.messages.put(None)
        self.thread.join(timeout=1)
