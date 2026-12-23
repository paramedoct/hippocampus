"""Prepare an atomic passage plan for a closed conversation."""

from collections.abc import Sequence
from dataclasses import replace

from memory.compaction import compact_passages
from memory.revision import plan_passages
from memory.store import MemoryStore
from memory.temporal import event_time_from_excerpt
from memory.types import MemoryEdit, SourceTurn
from ollama_client import Ollama


def consolidate_conversation(
    ollama: Ollama,
    turns: Sequence[tuple[SourceTurn, str | None]],
    store: MemoryStore,
) -> list[MemoryEdit]:
    ollama.debug("memory.consolidation_stage", stage="summary", status="running")
    passages = compact_passages(ollama, turns, store.zone)
    ollama.debug(
        "memory.consolidation_stage",
        stage="summary",
        status="complete",
        detail={"text": "\n".join(passages)},
    )
    ollama.debug("memory.consolidation_stage", stage="revision", status="running")
    passages = store.filter_pending(turns[-1][0].id, passages)
    edits = plan_passages(ollama, store, passages, turns[-1][0].id)
    ollama.debug(
        "memory.consolidation_stage",
        stage="revision",
        status="complete",
        detail={"changes": len(edits)},
    )
    return [
        replace(
            edit,
            schedule=event_time_from_excerpt(
                edit.text, turns[-1][0].spoken_at, store.zone
            ),
        )
        for edit in edits
    ]
