from __future__ import annotations

import json
from collections.abc import Sequence
from zoneinfo import ZoneInfo

from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_CONVERSATION_SUMMARY = """Recall what you learned from User in this conversation.
Write a brief memory note in your own words and in User's language. State each
fact as a complete sentence with named subjects so it makes sense on its own.
Use your replies to understand User's references. Build the note from what User
communicated, including facts, preferences, corrections, and requests to forget.
Resolve relative dates using spoken_at and the time zone. The timestamps are
context for interpreting dates.

Example conversation: User says John will visit. User says they will play
Elden Ring together. You ask about snacks. User says John already works in Korea.
Memory note: John plans to visit User. User plans to play Elden Ring with John
during the visit. John already works in Korea."""
_REWRITE_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def _compact_text(ollama: Ollama, prompt: str, payload: str) -> str:
    max_tokens = 2048
    reply = ollama.chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": payload},
        ],
        temperature=0,
        max_tokens=max_tokens,
        context_tokens=max(4096, len((prompt + payload).encode()) + max_tokens),
        response_format=_REWRITE_FORMAT,
    )
    if reply.done_reason == "length":
        raise OllamaError("Incomplete memory compaction")
    try:
        result = json.loads(reply.text)
        text = result.get("text") if isinstance(result, dict) else None
    except ValueError as error:
        raise OllamaError("Invalid memory compaction") from error
    if not isinstance(text, str):
        raise OllamaError("Invalid compacted memory text")
    return text.strip()


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    if not turns:
        return ""
    payload = json.dumps(
        {
            "time_zone": zone.key,
            "conversation": [
                {
                    "spoken_at": turn.spoken_at,
                    "user": turn.text,
                    "assistant": None if turn.assistant_used_memory else answer,
                }
                for turn, answer in turns
            ],
        },
        ensure_ascii=False,
    )
    return _compact_text(ollama, _CONVERSATION_SUMMARY, payload)


_ENTITY_GUIDANCE = """Identify who or what each fact is about. Use the name of
that person, organization, object, or project as the entity. Group facts about
the same subject in one memory and name the subject in the text so it stands
alone. Put roles, skills, activities, and plans in the text of their subject's
memory. For example, John's role and language skills belong together under
John. If User is planning a mod, record the plan under User. If the conversation
describes the mod itself, record facts about the mod under its own name."""

_CONVERSATION_EXTRACTION = f"""Write durable memories about what User communicated.
Use only facts, preferences, plans, corrections, and requests to forget from
User. Use assistant questions and suggestions only to understand context.
Express each memory in your own words as standalone prose in User's language.
Use empty text for an explicit request to forget an entire entity record.
Return an empty list if there is nothing to remember.

{_ENTITY_GUIDANCE}"""

_FORMAT: dict[str, object] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["entity", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["memories"],
    "additionalProperties": False,
}


def extract_memories(ollama: Ollama, summary: str) -> list[str]:
    if not summary:
        return []
    reply = ollama.chat(
        [
            {"role": "system", "content": _CONVERSATION_EXTRACTION},
            {"role": "user", "content": summary},
        ],
        temperature=0,
        max_tokens=2048,
        context_tokens=max(
            4096, len((_CONVERSATION_EXTRACTION + summary).encode()) + 2048
        ),
        response_format=_FORMAT,
    )
    if reply.done_reason == "length":
        raise OllamaError("Incomplete conversation consolidation")
    try:
        result = json.loads(reply.text)
        proposed = result.get("memories") if isinstance(result, dict) else None
    except ValueError as error:
        raise OllamaError("Invalid conversation consolidation") from error
    if not isinstance(proposed, list):
        raise OllamaError("Invalid memories")

    grouped: dict[str, list[str]] = {}
    for item in proposed:
        if not isinstance(item, dict):
            raise OllamaError("Invalid consolidated memory")
        name, text = item.get("entity"), item.get("text")
        if not isinstance(name, str) or not name.strip() or not isinstance(text, str):
            raise OllamaError("Invalid consolidated memory")
        key = " ".join(name.split()).casefold()
        facts = grouped.setdefault(key, [])
        if text.strip() and text.strip() not in facts:
            facts.append(text.strip())
    return [" ".join(facts) for facts in grouped.values() if facts]


def compact_passages(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> list[str]:
    summary = compact_dialogue(ollama, turns, zone)
    ollama.debug(
        "memory.consolidation_stage",
        stage="summary",
        status="complete",
        detail={"text": summary},
    )
    ollama.debug("memory.consolidation_stage", stage="entities", status="running")
    passages = extract_memories(ollama, summary)
    ollama.debug(
        "memory.consolidation_stage",
        stage="entities",
        status="complete",
        detail={"text": "\n".join(passages)},
    )
    return passages
