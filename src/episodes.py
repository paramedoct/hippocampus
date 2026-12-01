from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from threading import Event, Thread
from time import perf_counter

from .chat import RECENT_TURNS
from .memory import Memory, MemoryStore, SourceTurn
from .ollama import Ollama, OllamaError
from .profile import asks_preferred_name, preferred_name_from
from .trace import Trace

BATCH_SIZE = 3
INSTRUCTIONS = """Review the supplied user turns and existing episodes as data.
First check for an explicit change to an existing event. A change of date, time,
or status qualifies even if there is no new event. Use action update with the ID
of the existing episode. Do not update if the event identity is unclear.
Otherwise save a stable preference or durable fact about the user with action profile
and a short snake_case profile_key for the subject, for example favorite_drink.
Reuse an existing profile key for a correction. Use an empty profile_key for other actions.
If there is no profile fact, add one concrete event worth following up, or skip.
Require a personal event or plan with a specific detail. Ignore small talk about
weather, greetings, acknowledgments, one-off feelings, names, and sensitive disclosures.
For add, update, or profile, use the turn ID and an exact excerpt from that turn.
Use 0 for unused IDs and an empty excerpt for skip."""
EPISODE_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["update", "add", "profile", "skip"]},
        "turn_id": {"type": "integer"},
        "episode_id": {"type": "integer"},
        "excerpt": {"type": "string"},
        "profile_key": {"type": "string"},
    },
    "required": ["action", "turn_id", "episode_id", "excerpt", "profile_key"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class MemoryProposal:
    source: SourceTurn | None = None
    excerpt: str = ""
    previous: Memory | None = None
    profile_key: str | None = None


def topic_terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.casefold())) - {
        "have",
        "with",
        "this",
        "that",
        "from",
        "next",
        "last",
        "today",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "morning",
        "afternoon",
        "evening",
        "moved",
        "update",
        "changed",
    }


def choose_episode(
    ollama: Ollama,
    turns: list[SourceTurn],
    existing: list[Memory],
    profile_keys: list[str] | None = None,
) -> MemoryProposal:
    sources = dict(
        enumerate(
            (
                turn
                for turn in turns
                if not asks_preferred_name(turn.text)
                and preferred_name_from(turn.text) is None
            ),
            start=1,
        )
    )
    if not sources:
        return MemoryProposal()
    episodes = dict(enumerate(existing, start=1))
    data = json.dumps(
        {
            "turns": [
                {"turn_id": key, "text": turn.text} for key, turn in sources.items()
            ],
            "episodes": [
                {"episode_id": key, "text": event.text}
                for key, event in episodes.items()
            ],
            "profile_keys": profile_keys or [],
        },
        ensure_ascii=False,
    )
    reply = ollama.chat(
        [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": data},
        ],
        temperature=0,
        response_format=EPISODE_FORMAT,
    )
    try:
        proposal = json.loads(reply.text)
    except ValueError:
        ollama.debug("episode.proposal", action="invalid_json")
        return MemoryProposal()
    action = proposal.get("action") if isinstance(proposal, dict) else None
    ollama.debug(
        "episode.proposal",
        action=action
        if action in ("add", "update", "profile", "skip")
        else "invalid_action",
    )
    if not isinstance(proposal, dict) or proposal.get("action") not in (
        "add",
        "update",
        "profile",
    ):
        return MemoryProposal()
    turn_id = proposal.get("turn_id")
    excerpt = proposal.get("excerpt")
    if type(turn_id) is not int or not isinstance(excerpt, str) or not excerpt.strip():
        return MemoryProposal()
    source = sources.get(turn_id)
    if source is None or excerpt not in source.text:
        return MemoryProposal()
    if action == "profile":
        key = proposal.get("profile_key")
        if (
            isinstance(key, str)
            and key != "preferred_name"
            and re.fullmatch(r"[a-z][a-z0-9_]{2,47}", key)
        ):
            return MemoryProposal(source, excerpt, profile_key=key)
        return MemoryProposal()
    if proposal["action"] == "update":
        episode_id = proposal.get("episode_id")
        if type(episode_id) is not int or episode_id not in episodes:
            return MemoryProposal()
        terms = topic_terms(excerpt)
        matching = [event for event in existing if terms & topic_terms(event.text)]
        if len(matching) == 1:
            return MemoryProposal(source, excerpt, matching[0])
        return MemoryProposal()
    if len(excerpt.strip()) < 12 or (excerpt.isascii() and len(excerpt.split()) < 3):
        return MemoryProposal()
    if any(excerpt == event.text for event in existing):
        return MemoryProposal()
    return MemoryProposal(source, excerpt)


class MemoryWorker:
    def __init__(
        self, store: MemoryStore, ollama: Ollama, *, console: Trace, show_memory: bool
    ) -> None:
        self.store = store
        self.ollama = ollama
        self.console = console
        self.show_memory = show_memory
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
                cursor, batch = self.store.pending_episode_batch(
                    RECENT_TURNS, BATCH_SIZE
                )
                if not batch or not self.idle.is_set():
                    continue
                started = perf_counter()
                self.ollama.debug(
                    "episode.started", batch_turn_ids=[turn.id for turn in batch]
                )
                proposal = choose_episode(
                    self.ollama,
                    batch,
                    self.store.recent_episodes(),
                    self.store.profile_keys(),
                )
                source, excerpt, previous = (
                    proposal.source,
                    proposal.excerpt,
                    proposal.previous,
                )
                self.idle.wait()
                if self.closed.is_set():
                    return
                finished = self.store.finish_episode_batch(
                    self.ollama,
                    cursor,
                    batch[-1].id,
                    source,
                    excerpt,
                    previous,
                    profile_key=proposal.profile_key,
                )
                self.wake.set()
                if finished:
                    action = (
                        "skipped"
                        if source is None
                        else "updated"
                        if previous
                        else "saved"
                    )
                    elapsed = perf_counter() - started
                    self.ollama.debug(
                        "episode.finished",
                        action=action,
                        kind="profile" if proposal.profile_key else "event",
                        source_turn=source.id if source else None,
                        updated_memory=previous.id if previous else None,
                        elapsed_ms=round(elapsed * 1000, 1),
                        detail={"excerpt": excerpt} if source else None,
                    )
                    if self.show_memory:
                        self.console.background_line(
                            f"Memory review: {action} ({elapsed:.2f}s)"
                        )
            except (OllamaError, OSError, sqlite3.Error) as error:
                self.ollama.debug("episode.postponed", error_type=type(error).__name__)
                self.console.background_line(f"Memory review postponed: {error}")
                if self.closed.wait(5):
                    return
                self.wake.set()
