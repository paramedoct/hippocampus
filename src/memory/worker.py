from __future__ import annotations

import os
import sqlite3
from queue import Empty, SimpleQueue
from threading import Event, Thread

from memory.extraction import consolidate_conversation
from memory.store import MemoryStore
from ollama_client import Ollama, OllamaError


class MemoryWorker:
    def __init__(self, store: MemoryStore, ollama: Ollama) -> None:
        self.retry_limit = max(0, int(os.getenv("HIPPOCAMPUS_MEMORY_RETRIES", "2")))
        self.retry_requested = Event()
        self._compacted: SimpleQueue[int] = SimpleQueue()
        self.store = store
        self.ollama = ollama
        self.idle = Event()
        self.closed = Event()
        self.wake = Event()
        Thread(target=self._run, name="memory-worker", daemon=True).start()

    def take_compacted_turns(self) -> set[int]:
        completed: set[int] = set()
        while True:
            try:
                completed.add(self._compacted.get_nowait())
            except Empty:
                return completed

    def resume(self) -> None:
        self.idle.set()
        self.wake.set()

    def close(self) -> None:
        self.closed.set()
        self.resume()

    def _run(self) -> None:
        failures = 0
        previous_turn = None
        while not self.closed.is_set():
            self.wake.wait()
            self.wake.clear()
            if self.closed.wait(0.25) or not self.idle.is_set():
                continue
            if self.retry_requested.is_set():
                self.retry_requested.clear()
                failures = 0
                self.store.retry_consolidations()
            turn_id = None
            try:
                conversation, earlier = self.store.pending_conversation()
                if not conversation:
                    continue
                turns = [turn for turn, _ in conversation]
                turn_id = turns[0].id
                if turn_id != previous_turn:
                    failures = 0
                previous_turn = turn_id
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
                    failures = 0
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
                    self.wake.set()
                    continue
                reason = "Memory snapshot changed"
            except (OllamaError, OSError, sqlite3.Error) as error:
                reason = str(error)
            if turn_id is not None and not any(
                job["id"] == turn_id for job in self.store.consolidation_queue()
            ):
                self.ollama.debug("memory.extraction_discarded", turn_id=turn_id)
                failures = 0
                self.wake.set()
                continue
            failures += 1
            held = failures > self.retry_limit
            if held and turn_id is not None:
                self.store.hold_conversation(turn_id)
            self.ollama.debug(
                "memory.extraction_postponed",
                turn_id=turn_id,
                error_type=reason,
                attempts=failures,
                held=held,
            )
            if held and turn_id is not None:
                self.wake.set()
            elif not held and not self.closed.wait(5):
                self.wake.set()
