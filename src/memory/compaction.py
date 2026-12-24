from __future__ import annotations

import json
from collections.abc import Sequence
from zoneinfo import ZoneInfo

from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = "과거 대화를 회상하는 기록자다. user = 사용자, assistant = 나. 지금 새로 답하거나 조언하지 않는다."
_SUMMARY_REQUEST = (
    "위 대화 전체를 한국어 한 문단으로 요약해 줘. "
    "“사용자는”으로 시작해 사용자가 직접 말한 내용과 질문을 먼저 적고, "
    "“나는”으로 내가 했던 답변을 과거형으로 적어. "
    "구체적인 수치와 정정을 살리고 조언과 실제 행동을 구분해. "
    "기억할 내용이 없으면 빈 문자열을 써."
)
_FORMAT = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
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
    payload = json.dumps(
        {
            "turns": [
                {"user": turn.text, "assistant": answer or ""} for turn, answer in turns
            ]
        },
        ensure_ascii=False,
    )
    request = f"{payload}\n\n{_SUMMARY_REQUEST}"
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": request}],
        temperature=0,
        response_format=_FORMAT,
        max_tokens=2048,
        context_tokens=max(4096, len((_PROMPT + request).encode()) + 2048),
    )
    if reply.done_reason == "length":
        raise OllamaError("Incomplete summary")
    try:
        result = json.loads(reply.text)
    except ValueError as error:
        raise OllamaError("Invalid summary") from error
    if not isinstance(result, dict) or set(result) != {"summary"}:
        raise OllamaError("Invalid passages")
    summary = result["summary"]
    if not isinstance(summary, str):
        raise OllamaError("Invalid passages")
    summary = summary.strip()
    return [summary] if summary else []


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    return "\n".join(compact_passages(ollama, turns, zone))
