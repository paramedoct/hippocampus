from __future__ import annotations

import sqlite3
from threading import Event, Thread
from time import perf_counter

from memory import Memory, MemoryStore
from memory.episodes.classifier import EpisodeClassifier
from memory.episodes.consolidation import review_candidates
from memory.episodes.review import choose_episode
from memory.profile import consolidate_profile
from ollama_client import Ollama, OllamaError


class MemoryWorker:
    def __init__(
        self,
        store: MemoryStore,
        ollama: Ollama,
        *,
        classifier: EpisodeClassifier | None = None,
    ) -> None:
        self.store = store
        self.ollama = ollama
        self.classifier = classifier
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
                background_task = "profile"
                if self._consolidate_profile():
                    continue
                background_task = "episode"
                cursor, batch = self.store.pending_episode_batch(1, routed_only=True)
                if not self.idle.is_set():
                    continue
                if not batch:
                    anchor = self.store.pending_consolidation()
                    if anchor is not None:
                        self._consolidate(anchor)
                    continue
                started = perf_counter()
                self.ollama.debug(
                    "episode.started", batch_turn_ids=[turn.id for turn in batch]
                )
                proposal = choose_episode(
                    self.ollama,
                    batch,
                    store=self.store,
                    classifier=self.classifier,
                )
                source, excerpt, previous = (
                    proposal.source,
                    proposal.excerpt,
                    proposal.previous,
                )
                if not self._wait_for_idle():
                    return
                finished = self.store.finish_episode_batch(
                    self.ollama,
                    cursor,
                    batch[-1].id,
                    source,
                    excerpt,
                    previous,
                    summary=proposal.summary,
                    schedule=proposal.schedule,
                    consume_source=proposal.consume_source,
                )
                self.wake.set()
                if finished:
                    action = (
                        "skipped"
                        if source is None
                        else "reinforced"
                        if proposal.reason == "already_known"
                        else "updated"
                        if previous
                        else "saved"
                    )
                    elapsed = perf_counter() - started
                    self.ollama.debug(
                        "episode.finished",
                        action=action,
                        kind="episode",
                        reason=proposal.reason,
                        source_turn=source.id if source else batch[-1].id,
                        updated_memory=previous.id if previous else None,
                        elapsed_ms=round(elapsed * 1000, 1),
                        detail={"excerpt": excerpt, "summary": proposal.summary}
                        if source
                        else None,
                    )
            except (OllamaError, OSError, sqlite3.Error) as error:
                self.ollama.debug(
                    f"{background_task}.postponed", error_type=type(error).__name__
                )
                if self.closed.wait(5):
                    return
                self.wake.set()

    def _consolidate_profile(self) -> bool:
        cursor, recent, batch = self.store.pending_profile_batch()
        if not batch:
            return False
        if not self._wait_for_idle():
            return True
        existing = self.store.profile_memories()
        review = consolidate_profile(
            self.ollama,
            existing,
            recent,
            batch,
            self.store.memory_subjects(),
        )
        if not self._wait_for_idle():
            return True
        finished = self.store.finish_profile_batch(
            cursor,
            batch[-1],
            existing,
            review.changes,
            review.events,
            consumed_turn_ids=review.consumed_turn_ids,
        )
        self.wake.set()
        changes = sum(
            change.action == "remove"
            or change.new_subject is not None
            or change.memory not in existing
            for change in review.changes
        )
        if finished and changes:
            self.ollama.debug("profile.consolidated", changes=changes)
        return True

    def _consolidate(self, anchor: Memory) -> None:
        if not self._wait_for_idle():
            return
        reviews = review_candidates(
            self.ollama, self.store, anchor, ready=self._wait_for_idle
        )
        if not self._wait_for_idle():
            return
        finished = self.store.finish_consolidation(self.ollama, anchor, reviews)
        self.wake.set()
        if not finished or not reviews:
            return
        merged_peer = reviews[-1].peer.id if reviews[-1].summary is not None else None
        self.ollama.debug(
            "episode.consolidated",
            anchor_id=anchor.id,
            reviews=[
                {"memory_id": review.peer.id, "relationship": review.relationship}
                for review in reviews
            ],
            retained_id=min(anchor.id, merged_peer)
            if merged_peer is not None
            else None,
            absorbed_id=max(anchor.id, merged_peer)
            if merged_peer is not None
            else None,
        )

    def _wait_for_idle(self) -> bool:
        self.idle.wait()
        return not self.closed.is_set()
