from __future__ import annotations

import json
from collections.abc import Sequence
from zoneinfo import ZoneInfo

from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = """반드시 한국어로만 작성한다. 사용자 본인의 경험은 ‘사용자는’으로 시작한다. 사용자가 말한 사실만 3인칭으로 요약하라. 관련된 내용은 한 문단으로 합쳐 한 번만 기록하라. 주어는 사용자 또는 실제 인물 이름이다. 기억할 내용이 없으면 빈 배열을 반환하라."""
_FORMAT = {
    "type": "object",
    "properties": {"기억": {"type": "array", "items": {"type": "string"}}},
    "required": ["기억"],
    "additionalProperties": False,
}


def summarize(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> tuple[list[str], list[str]]:
    facts = [pair for pair in turns if not pair[0].removal_request]
    requests = [turn.text for turn, _ in turns if turn.removal_request]
    return compact_passages(ollama, facts, zone), requests


def compact_passages(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> list[str]:
    if not turns:
        return []
    payload = "사용자의 이야기: " + " ".join(turn.text for turn, _ in turns)
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        response_format=_FORMAT,
        max_tokens=2048,
        context_tokens=max(4096, len((_PROMPT + payload).encode()) + 2048),
    )
    if reply.done_reason == "length":
        raise OllamaError("Incomplete summary")
    try:
        result = json.loads(reply.text)
    except ValueError as error:
        raise OllamaError("Invalid summary") from error
    items = result.get("기억") if isinstance(result, dict) else None
    if not isinstance(items, list) or not all(
        isinstance(x, str) and x.strip() for x in items
    ):
        raise OllamaError("Invalid passages")
    return [item.strip() for item in items]


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    return "\n".join(compact_passages(ollama, turns, zone))
