from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from memory.temporal import EventTime
from ollama_client import Message

MAX_MEMORY_BYTES = 1000
USER_ENTITY = "User"


def entity_key(name: str) -> str:
    return " ".join(name.split()).casefold()


@dataclass(frozen=True)
class Memory:
    id: int
    speaker: str
    spoken_at: str
    text: str
    event_date: str | None = None
    event_time: str | None = None
    event_timezone: str | None = None
    entities: tuple[str, ...] = ()


@dataclass(frozen=True)
class Match:
    memory: Memory
    score: float
    reference: str | None = None


@dataclass(frozen=True)
class SourceTurn:
    id: int
    text: str
    spoken_at: str
    assistant_spoken_at: str | None = None
    assistant_used_memory: bool = False
    recalled_context: tuple[Message, ...] = ()


@dataclass(frozen=True)
class MemoryEdit:
    action: Literal["add", "replace", "remove"]
    turn_id: int
    memory_id: int = 0
    text: str = ""
    entities: tuple[str, ...] = ()
    schedule: EventTime = field(default_factory=EventTime)
    replaced_ids: tuple[int, ...] = ()
    split_off: tuple[str, ...] = ()

    def describe(self) -> dict[str, object]:
        return {
            "action": self.action,
            "id": self.memory_id or None,
            "text": self.text,
        }
