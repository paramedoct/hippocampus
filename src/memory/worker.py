from __future__ import annotations

import sqlite3
from queue import Empty, SimpleQueue
from threading import Event, Thread

from memory.extraction import consolidate_conversation
from memory.store import MemoryStore
from ollama_client import Ollama, OllamaError


class MemoryWorker:
    def __init__(self, store: MemoryStore, ollama: Ollama) -> None:
        self._requests: SimpleQueue[int | None] = SimpleQueue()
        self._compacted: SimpleQueue[int] = SimpleQueue()
        self.store = store
        self.ollama = ollama
        self.idle = Event()
        self.closed = Event()
        self.idle.set()
        Thread(target=self._run, name="memory-worker", daemon=True).start()

    def take_compacted_turns(self) -> set[int]:
        completed: set[int] = set()
        while True:
            try:
                completed.add(self._compacted.get_nowait())
            except Empty:
                return completed

    def request(self, conversation_id: int) -> None:
        self._requests.put(conversation_id)

    def close(self) -> None:
        self.closed.set()
        self.idle.set()
        self._requests.put(None)

    def _run(self) -> None:
        while (turn_id := self._requests.get()) is not None:
            self.idle.wait()
            if self.closed.is_set():
                return
            try:
                conversation, earlier = self.store.pending_conversation(
                    conversation_id=turn_id
                )
                if not conversation:
                    continue
                turns = [turn for turn, _ in conversation]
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
                                "assistant_spoken_at": turn.assistant_spoken_at,
                                "recalled_context": turn.recalled_context,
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
                version = self.store.memory_version()
                edits = consolidate_conversation(self.ollama, conversation, self.store)
                self.idle.wait()
                if self.closed.is_set():
                    return
                saved: list[dict[str, object]] = []
                if self.store.finish_passages(turns, version, edits, saved=saved):
                    for turn in turns:
                        if turn.recalled_context:
                            self._compacted.put(turn.id)
                    self.ollama.debug(
                        "memory.extraction_finished",
                        turn_id=turn_id,
                        turns=len(turns),
                        changes=len(edits),
                        detail={"saved": saved},
                    )
                    continue
                reason = "Memory snapshot changed"
            except (OllamaError, OSError, sqlite3.Error) as error:
                reason = str(error)
            if self.closed.is_set():
                return
            try:
                held = self.store.hold_conversation(turn_id)
                if not held:
                    self.ollama.debug("memory.extraction_discarded", turn_id=turn_id)
                    continue
            except sqlite3.Error as error:
                held = False
                reason = str(error)
            self.ollama.debug(
                "memory.extraction_postponed",
                turn_id=turn_id,
                error_type=reason,
                attempts=1,
                held=held,
            )
