"""Append summaries without rewriting prior conversations."""

from collections.abc import Sequence
from memory.store import MemoryStore
from memory.types import MemoryEdit
from ollama_client import Ollama


def plan_passages(
    ollama: Ollama, store: MemoryStore, passages: Sequence[str], turn_id: int
) -> list[MemoryEdit]:
    seen = {note.text for note in store.notes()}
    return [
        MemoryEdit("add", turn_id, text=text)
        for text in dict.fromkeys(passages)
        if text not in seen
    ]
