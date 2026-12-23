"""Prepare an atomic passage plan for a closed conversation."""

from collections.abc import Sequence

from memory.compaction import summarize
from memory.revision import plan_passages
from memory.store import MemoryStore
from memory.types import MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError


def consolidate_conversation(
    ollama: Ollama,
    turns: Sequence[tuple[SourceTurn, str | None]],
    store: MemoryStore,
) -> list[MemoryEdit]:
    ollama.debug("memory.consolidation_stage", stage="summary", status="running")
    passages, forget = summarize(ollama, turns, store.zone)
    ollama.debug(
        "memory.consolidation_stage",
        stage="summary",
        status="complete",
        detail={"text": "\n".join(passages)},
    )
    ollama.debug("memory.consolidation_stage", stage="revision", status="running")
    passages = store.filter_pending(turns[-1][0].id, passages)
    try:
        edits = plan_passages(ollama, store, passages, turns[-1][0].id, forget=forget)
    except OllamaError as error:
        ollama.debug(
            "memory.consolidation_stage",
            stage="revision",
            status="error",
            detail={"error": str(error)},
        )
        raise
    ollama.debug(
        "memory.consolidation_stage",
        stage="revision",
        status="complete",
        detail={"changes": len(edits), "edits": [edit.describe() for edit in edits]},
    )
    return edits
