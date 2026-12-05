from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from queue import Queue
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from time import monotonic

from config import MIN_GAP, MIN_SCORE
from conversation.session import (
    ConversationAction,
    ConversationRunner,
    TurnInput,
    run_conversation,
)
from events import Trace
from memory import MemoryStore
from ollama_client import Ollama, OllamaError


def recall_settings(payload: object) -> tuple[float, float]:
    if not isinstance(payload, dict):
        raise ValueError("Expected recall settings.")  # noqa: TRY004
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
        self,
        database: Path,
        ollama: Ollama,
        *,
        settings: tuple[float, float] = (MIN_SCORE, MIN_GAP),
        run: ConversationRunner = run_conversation,
    ) -> None:
        self.store = MemoryStore(database)
        self.lock = Lock()
        self.settings_path = database.with_suffix(database.suffix + ".recall.json")
        self.settings = settings
        if self.settings_path.exists():
            self.settings = recall_settings(
                json.loads(self.settings_path.read_text(encoding="utf-8"))
            )
        self.messages: Queue[str | ConversationAction | None] = Queue()
        self.events: list[dict[str, object]] = []
        self.pending_at: float | None = None
        self.draft = ""
        self.error: str | None = None
        self.closed = False
        self.model = ollama.chat_model
        self.embedding_model = ollama.embedding_model
        self.trace = Trace(context=True, listener=self._record)
        client = replace(ollama, trace=self.trace, on_chat_chunk=self._receive_chunk)
        self.thread = Thread(target=self._run, args=(client, run), daemon=True)

    def _run(self, ollama: Ollama, run: ConversationRunner) -> None:
        try:
            run(self.store, ollama, self._read_input, self.settings)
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

    def _read_input(self) -> TurnInput | ConversationAction | None:
        message = self.messages.get()
        if not isinstance(message, str):
            return message
        with self.lock:
            return TurnInput(message, *self.settings)

    def _receive_chunk(self, text: str | None) -> None:
        with self.lock:
            self.draft = self.draft + text if text is not None else ""

    def _record(self, event: dict[str, object]) -> None:
        with self.lock:
            self.events.append(deepcopy(event))
            if event["event"] in ("turn.finished", "context.reset"):
                self.draft = ""
                self.pending_at = None

    def submit(self, message: str | ConversationAction) -> bool:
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
                    "min_score": self.settings[0],
                    "min_gap": self.settings[1],
                },
                "error": self.error,
                "closed": self.closed,
            }

    def close(self) -> None:
        self.messages.put(None)
        self.thread.join(timeout=1)
