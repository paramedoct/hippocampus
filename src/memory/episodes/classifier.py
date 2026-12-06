from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, cast
from zoneinfo import ZoneInfo

from memory import Memory, SourceTurn
from memory.temporal import event_time_from_excerpt
from ollama_client import Ollama

INSTRUCTIONS = """Review the supplied user turns and existing episodes as data.
Before choosing add, check whether an existing episode is about the same
specific event, object, or preference. A new detail about that same thing
requires update, even if the user did not say it changed. For instance, if
episode 1 says "I enrolled in pottery at Foxglove" and turn 1 says
"My Foxglove pottery class starts at six", choose update with episode_id 1.
Shared topics alone are insufficient. Use add for a distinct fact or event
worth keeping and skip repeats. Occurrences of the same event on different
dates are distinct unless the user explicitly reschedules the same occurrence.
The same wording alone is insufficient to identify a repeated occurrence.
Use each record's spoken_at to interpret relative dates.
Leave enduring attributes of the speaker and other named people to their
profiles. This includes occupations, residences, relationships, and standing
preferences. Naming a person while stating an attribute does not identify an
event. If the turn also describes a distinct occurrence, keep only that occurrence.
Keep specific experiences and plans worth recalling as individual events.
Ignore greetings, questions, acknowledgments,
one-off feelings, and sensitive disclosures. Skip requests that only ask for
an answer, a recommendation, or an action now. If a request also states a durable
preference or fact, extract that statement alone. For add or update, use the turn ID
and an exact excerpt from that turn. For add, also write summary as a
self-contained factual memory in your own words. Match the language and
script of the excerpt. Use the turn language and keep names in their original spelling.
Keep the exact names, dates, quantities, and other meaningful details.
Do not quote the excerpt or mention any conversation date, source metadata,
or date calculations in the summary. Use 0 for unused IDs and empty
excerpt and summary fields for skip."""
EPISODE_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["update", "add", "skip"]},
        "turn_id": {"type": "integer"},
        "episode_id": {"type": "integer"},
        "excerpt": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["action", "turn_id", "episode_id", "excerpt", "summary"],
    "additionalProperties": False,
}

EpisodeAction = Literal["add", "update", "skip"]


@dataclass(frozen=True)
class EpisodeDecision:
    action: EpisodeAction
    turn_id: int | None = None
    episode_id: int | None = None
    excerpt: str | None = None
    summary: str | None = None


class EpisodeClassifier(Protocol):
    def __call__(
        self,
        sources: Mapping[int, SourceTurn],
        episodes: Mapping[int, Memory],
        zone: ZoneInfo,
        /,
    ) -> EpisodeDecision | None: ...


def classify_episode(
    ollama: Ollama,
    sources: Mapping[int, SourceTurn],
    episodes: Mapping[int, Memory],
    zone: ZoneInfo,
) -> EpisodeDecision | None:
    data = json.dumps(
        {
            "turns": [
                {
                    "turn_id": key,
                    "text": turn.text,
                    "language": "Korean"
                    if re.search(r"[가-힣]", turn.text)
                    else "match the excerpt",
                    "spoken_at": turn.spoken_at,
                    "event_date": event_time_from_excerpt(
                        turn.text, turn.spoken_at, zone
                    ).event_date,
                }
                for key, turn in sources.items()
            ],
            "episodes": [
                {
                    "episode_id": key,
                    "text": event.text,
                    "spoken_at": event.spoken_at,
                    "event_date": event.event_date,
                    "event_time": event.event_time,
                }
                for key, event in episodes.items()
            ],
        },
        ensure_ascii=False,
    )
    reply = ollama.chat(
        [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": data},
        ],
        temperature=0,
        max_tokens=256,
        response_format=EPISODE_FORMAT,
    )
    try:
        proposal = json.loads(reply.text)
    except ValueError:
        ollama.debug("episode.proposal", action="invalid_json")
        return None
    action = proposal.get("action") if isinstance(proposal, dict) else None
    ollama.debug(
        "episode.proposal",
        action=action if action in ("add", "update", "skip") else "invalid_action",
        detail={
            "proposal": proposal,
            "candidate_ids": [item.id for item in episodes.values()],
        },
    )
    if not isinstance(proposal, dict) or action not in ("add", "update", "skip"):
        return None
    turn_id = proposal.get("turn_id")
    episode_id = proposal.get("episode_id")
    excerpt = proposal.get("excerpt")
    summary = proposal.get("summary")
    return EpisodeDecision(
        cast(EpisodeAction, action),
        turn_id if type(turn_id) is int else None,
        episode_id if type(episode_id) is int else None,
        excerpt if isinstance(excerpt, str) else None,
        summary if isinstance(summary, str) else None,
    )
