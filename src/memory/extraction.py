"""Prepare an atomic passage plan for a closed conversation."""

from collections.abc import Sequence

from memory.compaction import compact_passages
from memory.store import MemoryStore
from memory.types import MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError


def consolidate_conversation(
    ollama: Ollama,
    turns: Sequence[tuple[SourceTurn, str | None]],
    store: MemoryStore,
) -> list[MemoryEdit]:
    if not turns:
        return []
    turn_id = turns[-1][0].id
    ollama.debug("memory.consolidation_stage", stage="summary", status="running")
    try:
        passages = compact_passages(ollama, turns, store.zone)
    except OllamaError as error:
        ollama.debug(
            "memory.consolidation_stage",
            stage="summary",
            status="error",
            detail={"error": str(error)},
        )
        raise
    edits = [
        MemoryEdit("add", turn_id, text=text)
        for text in store.filter_pending(turn_id, passages)
    ]
    ollama.debug(
        "memory.consolidation_stage",
        stage="summary",
        status="complete",
        detail={
            "text": "\n".join(passages),
            "changes": len(edits),
            "edits": [edit.describe() for edit in edits],
        },
    )
    return edits
