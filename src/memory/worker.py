from __future__ import annotations

import sqlite3
from threading import Event, Thread

from memory.extraction import extract_memories
from memory.store import MemoryStore
from ollama_client import Ollama, OllamaError


class MemoryWorker:
    def __init__(self, store: MemoryStore, ollama: Ollama) -> None:
        self.store = store
        self.ollama = ollama
        self.idle = Event()
        self.closed = Event()
        self.wake = Event()
        Thread(target=self._run, name="memory-worker", daemon=True).start()

    def resume(self) -> None:
        self.idle.set()
        self.wake.set()

    def close(self) -> None:
        self.closed.set()
        self.resume()

    def _run(self) -> None:
        while not self.closed.is_set():
            self.wake.wait()
            self.wake.clear()
            if self.closed.wait(0.25) or not self.idle.is_set():
                continue
            try:
                earlier, turn = self.store.pending_turn()
                if turn is None:
                    continue
                self.ollama.debug("memory.extraction_started", turn_id=turn.id)
                snapshot = self.store.notes()
                edits = extract_memories(
                    self.ollama, turn, earlier, snapshot, self.store.zone
                )
                self.idle.wait()
                if self.closed.is_set():
                    return
                if self.store.finish_turns([turn], snapshot, edits):
                    self.ollama.debug(
                        "memory.extraction_finished",
                        turn_id=turn.id,
                        changes=len(edits),
                    )
                self.wake.set()
            except (OllamaError, OSError, sqlite3.Error) as error:
                self.ollama.debug(
                    "memory.extraction_postponed", error_type=type(error).__name__
                )
                if self.closed.wait(5):
                    return
                self.wake.set()
