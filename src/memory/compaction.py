from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import DATE_PATTERN, event_time_from_excerpt
from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = """발화자와 사건의 당사자를 구분해 제3자 관점의 한국어 기록으로 작성한다. 사용자가 자기 경험을 말하면 주어는 사용자, 다른 사람의 경험을 전하면 주어는 해당 인물이다. 각 기록 첫 문장에 당사자를 명시한다. 같은 경험의 상황, 감상, 계획은 하나의 문단에 통합한다. 독립된 주제만 분리한다. 도우미의 제안과 질문은 기록하지 않는다. 정보가 없으면 빈 배열이다. subject는 사용자 또는 인물의 이름이다. description은 subject를 주어로 명시한 완전한 문단이다. 재방문 계획도 방문 경험에 포함한다."""
_PERIOD = re.compile(
    r"(?<![가-힣])(지난|이번|다음)\s*(주|달)(?=$|[^가-힣]|[에은는이가지도부까의])"
)


def _dated(text: str, spoken_at: str, zone: ZoneInfo) -> str:
    today = (
        datetime.fromisoformat(spoken_at.replace("Z", "+00:00")).astimezone(zone).date()
    )

    def period(match: re.Match[str]) -> str:
        delta = {"지난": -1, "이번": 0, "다음": 1}[match[1]]
        if match[2] == "달":
            year, month = divmod(today.month - 1 + delta, 12)
            return f"{today.year + year}-{month + 1:02}"
        start = today + timedelta(days=7 * delta - today.weekday())
        return f"{start}~{start + timedelta(days=6)}"

    def day(match: re.Match[str]) -> str:
        if not match["relative"]:
            return match.group()
        return (
            event_time_from_excerpt(match.group(), spoken_at, zone).event_date
            or match.group()
        )

    return _PERIOD.sub(period, DATE_PATTERN.sub(day, text))


def _compact_context(ollama: Ollama, payload: str) -> list[str]:
    payload = "누가 무엇을 했는지 한 주제당 한 문단으로 요약하라.\n" + payload.rstrip()
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        response_format={
            "type": "object",
            "properties": {
                "passages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["subject", "description"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["passages"],
            "additionalProperties": False,
        },
        context_tokens=max(4096, len(payload.encode()) + 1536),
    )
    if not reply.text.strip() or reply.done_reason == "length":
        raise OllamaError("Incomplete memory response")
    try:
        result = json.loads(reply.text)
    except ValueError as error:
        raise OllamaError("Invalid memory summary") from error
    if not isinstance(result, dict) or set(result) != {"passages"}:
        raise OllamaError("Invalid memory summary")
    lines = result["passages"]
    if not isinstance(lines, list):
        raise OllamaError("Invalid passage array")
    passages = []
    for item in lines:
        if (
            not isinstance(item, dict)
            or set(item) != {"subject", "description"}
            or not all(isinstance(v, str) and v.strip() for v in item.values())
        ):
            raise OllamaError("Missing subject or description")
        passages.append(f"{item['subject'].strip()} — {item['description'].strip()}")
    return passages


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    return "\n".join(compact_passages(ollama, turns, zone))


def compact_passages(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> list[str]:
    chunks: list[str] = []
    current = ""
    for turn, answer in turns:
        for role, text, stamp in (
            ("사용자", turn.text, turn.spoken_at),
            (
                "도우미",
                None if turn.assistant_used_memory else answer,
                turn.assistant_spoken_at or turn.spoken_at,
            ),
        ):
            if not text:
                continue
            dated = _dated(text, stamp, zone)
            for pos in range(0, len(dated), 2000):
                part = f"{role}: {dated[pos : pos + 2000]}\n"
                if current and len((current + part).encode()) > 6000:
                    chunks.append(current)
                    current = ""
                current += part
    if current:
        chunks.append(current)
    passages: list[str] = []
    for chunk in chunks:
        passages.extend(_compact_context(ollama, chunk))
    return passages
