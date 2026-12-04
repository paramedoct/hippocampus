from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from memory import Match, Memory


@dataclass(frozen=True)
class CandidateSelection:
    memory_id: int | None
    reason: str


class RecallSelector(Protocol):
    def __call__(
        self, current: str, query: str, candidates: Sequence[Match], /
    ) -> CandidateSelection: ...


@dataclass(frozen=True)
class ScoreSelector:
    min_score: float
    min_gap: float

    def __call__(
        self, current: str, query: str, candidates: Sequence[Match], /
    ) -> CandidateSelection:
        if not candidates:
            return CandidateSelection(None, "no_candidates")
        if candidates[0].score < self.min_score:
            return CandidateSelection(None, "below_min_score")
        if (
            len(candidates) > 1
            and candidates[0].score - candidates[1].score <= self.min_gap
        ):
            return CandidateSelection(None, "ambiguous_scores")
        return CandidateSelection(candidates[0].memory.id, "selected")


def choose_memory(
    current: str, query: str, candidates: Sequence[Match], selector: RecallSelector
) -> tuple[Memory | None, str]:
    if not candidates:
        return None, "no_candidates"
    decision = selector(current, query, candidates)
    if decision.memory_id is None:
        return None, decision.reason
    if type(decision.memory_id) is not int:
        return None, "invalid_candidate"
    for candidate in candidates:
        if candidate.memory.id == decision.memory_id:
            return candidate.memory, "selected"
    return None, "invalid_candidate"
