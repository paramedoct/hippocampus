from __future__ import annotations

import json
from collections.abc import Sequence
from zoneinfo import ZoneInfo

from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = """반드시 한국어로만 작성한다. 입력 대화에서 이후 대화에 유용한 사실, 결정, 경험, 질문과 답변을 memory로 정리한다.
출력은 memories 배열만 포함하는 JSON이어야 한다. 각 항목은 turn_ids, user_summary와 assistant_summary를 가진다.
입력에 있는 모든 turn id를 하나 이상의 항목에 반드시 포함한다. 관련된 여러 turn은 같은 항목의 turn_ids에 묶을 수 있다.
user_summary에는 사용자 발화의 핵심을 짧게 쓴다. assistant_summary에는 해당 답변의 핵심을 짧게 쓴다. assistant 답변이 있으면 assistant_summary를 생략하지 않는다.
질문과 답변은 같은 항목에 묶고, 답변의 추측이나 일반 설명은 새로운 사실로 바꾸지 않는다. 관련된 내용은 한 항목으로 합친다.
user_summary와 assistant_summary 안에는 대화 원문을 복사하지 않는다. ‘사용자:’ 또는 ‘assistant:’ 같은 역할 표시는 쓰지 않는다. 기억할 내용이 없으면 memories를 빈 배열로 반환한다."""
_FORMAT = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "turn_ids": {"type": "array", "items": {"type": "integer"}},
                    "user_summary": {"type": "string"},
                    "assistant_summary": {"type": "string"},
                },
                "required": ["turn_ids", "user_summary", "assistant_summary"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["memories"],
    "additionalProperties": False,
}


def _contains_role_label(text: str) -> bool:
    return "사용자:" in text or "assistant:" in text


def _format_memory(item: object) -> tuple[tuple[int, ...], str | None]:
    if not isinstance(item, dict) or set(item) != {
        "turn_ids",
        "user_summary",
        "assistant_summary",
    }:
        raise OllamaError("Invalid structured memory")
    turn_ids = item["turn_ids"]
    user = item["user_summary"]
    assistant = item["assistant_summary"]
    if (
        not isinstance(turn_ids, list)
        or not turn_ids
        or not all(type(turn_id) is int for turn_id in turn_ids)
        or len(set(turn_ids)) != len(turn_ids)
        or not isinstance(user, str)
        or not isinstance(assistant, str)
    ):
        raise OllamaError("Invalid structured memory")
    user = user.strip()
    assistant = assistant.strip()
    if not user and not assistant:
        return tuple(turn_ids), None
    if _contains_role_label(user) or _contains_role_label(assistant):
        raise OllamaError("Raw transcript memory")
    if user and assistant:
        return (
            tuple(turn_ids),
            f'사용자는 "{user}"라고 말했고, assistant는 "{assistant}"라고 답변했다.',
        )
    if user:
        return tuple(turn_ids), user
    return tuple(turn_ids), f"assistant는 {assistant}라고 답변했다."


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
    payload = json.dumps(
        {
            "turns": [
                {"id": turn.id, "user": turn.text, "assistant": answer or ""}
                for turn, answer in turns
            ]
        },
        ensure_ascii=False,
    )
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
    items = result.get("memories") if isinstance(result, dict) else None
    if not isinstance(items, list) or set(result) != set(_FORMAT["required"]):
        raise OllamaError("Invalid passages")
    input_ids = {turn.id for turn, _ in turns}
    covered_ids: set[int] = set()
    passages: list[str] = []
    for item in items:
        turn_ids, formatted = _format_memory(item)
        if set(turn_ids) - input_ids:
            raise OllamaError("Invalid structured memory coverage")
        covered_ids.update(turn_ids)
        if formatted:
            passages.append(formatted)
    if covered_ids != input_ids:
        raise OllamaError("Incomplete structured memory coverage")
    return passages


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    return "\n".join(compact_passages(ollama, turns, zone))
