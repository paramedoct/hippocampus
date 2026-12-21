"""Add a closed conversation's compressed text to the memory document."""

from collections.abc import Sequence

from memory.compaction import compact_dialogue
from memory.revision import revise_document
from memory.store import MemoryStore
from memory.types import Memory, MemoryEdit, SourceTurn
from ollama_client import Ollama


def consolidate_conversation(
    ollama: Ollama,
    turns: Sequence[tuple[SourceTurn, str | None]],
    store: MemoryStore,
    *,
    existing: Sequence[Memory] | None = None,
) -> list[MemoryEdit]:
    if existing is None:
        existing = store.notes()
    ollama.debug("memory.consolidation_stage", stage="summary", status="running")
    fresh = compact_dialogue(ollama, turns, store.zone)
    ollama.debug(
        "memory.consolidation_stage",
        stage="summary",
        status="complete",
        detail={"text": fresh},
    )

    ids = tuple(note.id for note in existing)
    document = "\n\n".join(note.text for note in existing)
    text = revise_document(ollama, fresh, document)
    turn_id = turns[-1][0].id
    edit = (
        MemoryEdit("replace", turn_id, ids[0], text, replaced_ids=ids)
        if ids
        else MemoryEdit("add", turn_id, text=text)
    )
    ollama.debug(
        "memory.consolidation_stage",
        stage="document",
        status="complete",
        detail={"id": ids[0] if ids else None},
    )
    return [edit]
