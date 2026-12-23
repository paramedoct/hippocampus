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


def compact_passages(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> list[str]:
    summary = compact_dialogue(ollama, turns, zone)
    return [line.strip() for line in summary.splitlines() if line.strip()]
