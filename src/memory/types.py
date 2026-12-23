from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from memory.temporal import EventTime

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
    removal_request: bool = False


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
    source_ids: tuple[int, ...] = field(default=(), compare=False)

    def describe(self) -> dict[str, object]:
        sources = self.source_ids or self.replaced_ids
        if not sources and self.memory_id:
            sources = (self.memory_id,)
        return {
            "action": self.action,
            "id": self.memory_id or None,
            "source_ids": list(sources),
            "text": self.text,
            "removed_ids": [self.memory_id]
            if self.action == "remove"
            else [key for key in self.replaced_ids if key != self.memory_id],
        }
