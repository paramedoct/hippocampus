from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from memory import Memory, MemoryStore, SourceTurn
from memory.episodes.classifier import EpisodeClassifier, classify_episode
from memory.episodes.consolidation import valid_summary
from memory.temporal import EventTime, event_time_from_excerpt, memory_timezone
from ollama_client import Ollama


@dataclass(frozen=True)
class MemoryProposal:
    source: SourceTurn | None = None
    excerpt: str = ""
    previous: Memory | None = None
    reason: str | None = None
    summary: str | None = None
    schedule: EventTime | None = None
    consume_source: bool = False


def choose_episode(
    ollama: Ollama,
    turns: list[SourceTurn],
    existing: Sequence[Memory] = (),
    *,
    store: MemoryStore | None = None,
    classifier: EpisodeClassifier | None = None,
) -> MemoryProposal:
    if not turns:
        return MemoryProposal()
    sources = dict(enumerate(turns, start=1))
    if store is not None:
        matches = store.search(
            ollama,
            "\n".join(turn.text for turn in turns),
            episodes_only=True,
        )
        existing = [match.memory for match in matches[:5]]
    episodes = dict(enumerate(existing, start=1))
    zone = store.zone if store is not None else memory_timezone()
    decision = (
        classifier(sources, episodes, zone)
        if classifier is not None
        else classify_episode(ollama, sources, episodes, zone)
    )
    if decision is None or decision.action not in ("add", "update"):
        return MemoryProposal()
    source = sources.get(decision.turn_id) if decision.turn_id is not None else None
    summary = valid_summary(decision.summary)
    if source is None or summary is None:
        return MemoryProposal()
    previous = None
    if decision.action == "update":
        previous = (
            episodes.get(decision.episode_id)
            if decision.episode_id is not None
            else None
        )
        if previous is None:
            return MemoryProposal()
    prior = previous.schedule if previous else EventTime()
    timing = event_time_from_excerpt(summary, source.spoken_at, zone, prior)
    return MemoryProposal(
        source=source,
        excerpt=source.text,
        previous=previous,
        reason="already_known"
        if previous and previous.text == summary and previous.schedule == timing
        else None,
        summary=summary,
        schedule=timing,
        consume_source=decision.consume_source,
    )
