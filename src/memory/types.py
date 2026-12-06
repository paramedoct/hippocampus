from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from memory.temporal import EventTime

MAX_MEMORY_BYTES = 1000


@dataclass(frozen=True)
class Memory:
    id: int
    speaker: str
    spoken_at: str
    text: str
    event_date: str | None = None
    event_time: str | None = None
    event_timezone: str | None = None

    @property
    def schedule(self) -> EventTime:
        return EventTime(self.event_date, self.event_time, self.event_timezone)


@dataclass(frozen=True)
class Match:
    memory: Memory
    score: float
    reference: str | None = None
    subject_id: int | None = None


@dataclass(frozen=True)
class SourceTurn:
    id: int
    text: str
    spoken_at: str


EpisodeRelationship = Literal[
    "duplicate",
    "complementary",
    "correction",
    "related",
    "distinct",
    "conflicting",
    "uncertain",
]


@dataclass(frozen=True)
class EpisodeReview:
    peer: Memory
    relationship: EpisodeRelationship
    summary: str | None = None
    schedule: EventTime | None = None
