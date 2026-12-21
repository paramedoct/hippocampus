"""Consolidate one closed conversation against a snapshot of local memories."""

from collections.abc import Sequence
from dataclasses import replace

from memory.compaction import compact_dialogue, plan_merge
from memory.store import MemoryStore
from memory.temporal import event_time_from_excerpt
from memory.types import MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError


def consolidate_conversation(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], store: MemoryStore
) -> list[MemoryEdit]:
    def stage(name: str, **detail: object) -> None:
        ollama.debug(
            "memory.consolidation_stage",
            stage=name,
            status="complete" if detail else "running",
            detail=detail,
        )

    stage("summary")
    fresh = compact_dialogue(ollama, turns, store.zone)
    stage("summary", text=fresh)
    stage("candidates")
    try:
        candidates = store.search(ollama, fresh)[:3]
    except OllamaError:
        ollama.debug("memory.embedding_unavailable")
        candidates = []
    stage(
        "candidates",
        memories=[
            {"id": m.memory.id, "text": m.memory.text, "score": m.score}
            for m in candidates
        ],
    )
    stage("merge")
    last = turns[-1][0]
    edit = plan_merge(ollama, fresh, candidates, last.id)
    stage("merge", selected=list(edit.replaced_ids), action=edit.action, text=edit.text)
    return [
        replace(
            edit,
            schedule=event_time_from_excerpt(edit.text, last.spoken_at, store.zone),
        )
    ]
