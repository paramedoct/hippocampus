from __future__ import annotations

import sqlite3
from threading import Event, Thread

from memory.extraction import consolidate_conversation, extract_memories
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
            turn_id = None
            try:
                conversation, earlier = self.store.pending_conversation()
                if not conversation:
                    continue
                turns = [turn for turn, _ in conversation]
                turn_id = turns[0].id
                self.ollama.debug(
                    "memory.extraction_started",
                    turn_id=turn_id,
                    turns=len(turns),
                    legacy=earlier is not None,
                    detail={
                        "conversation": [
                            {
                                "id": turn.id,
                                "spoken_at": turn.spoken_at,
                                "user": turn.text,
                                "assistant": answer,
                            }
                            for turn, answer in conversation
                        ],
                        "earlier": [
                            {
                                "id": turn.id,
                                "spoken_at": turn.spoken_at,
                                "user": turn.text,
                            }
                            for turn in earlier or ()
                        ],
                    },
                )
                snapshot = self.store.notes()
                edits = (
                    consolidate_conversation(
                        self.ollama, conversation, snapshot, self.store.zone
                    )
                    if earlier is None
                    else extract_memories(
                        self.ollama, turns[0], earlier, snapshot, self.store.zone
                    )
                )
                self.idle.wait()
                if self.closed.is_set():
                    return
                if self.store.finish_turns(turns, snapshot, edits):
                    self.ollama.debug(
                        "memory.extraction_finished",
                        turn_id=turn_id,
                        turns=len(turns),
                        changes=len(edits),
                    )
                else:
                    self.ollama.debug(
                        "memory.extraction_postponed",
                        turn_id=turn_id,
                        error_type="Memory snapshot changed",
                    )
                self.wake.set()
            except (OllamaError, OSError, sqlite3.Error) as error:
                self.ollama.debug(
                    "memory.extraction_postponed",
                    turn_id=turn_id,
                    error_type=type(error).__name__,
                )
                if self.closed.wait(5):
                    return
                self.wake.set()
