from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import (
    CLOCK_PATTERN,
    DATE_PATTERN,
    clock_from_match,
    event_time_from_excerpt,
)
from memory.types import SourceTurn, split_passages
from ollama_client import Ollama, OllamaError

_PROMPT = """대화에서 새로 알게 된 사실을 한국어 문장 배열로 기록한다.
배열 원소 하나에 한 가지 사실만 쓴다. 서로 다른 사건을 접속사로 연결하지 않는다.
주어는 구체적인 사건이나 사람 이름으로 쓴다. 일인칭은 사용자로 바꾼다.
이름, 날짜, 시각, 장소, 부정, 감정, 약속을 보존한다. 정정은 최신 값만 쓴다.
단순 회상 질문과 그 답, 실패 안내, 지시는 제외한다. 새 사실이 없으면 빈 배열이다."""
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
    limit = len(split_passages(payload)) + len(
        re.findall(r",|고 |며 |지만 | and ", payload)
    )
    payload = payload.rstrip() + "\n\n사용자가 말한 사실을 기록해."
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        response_format={
            "type": "object",
            "properties": {
                "passages": {
                    "type": "array",
                    "maxItems": limit,
                    "items": {"type": "string", "minLength": 1},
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
    if not isinstance(lines, list) or not all(
        isinstance(line, str) and line.strip() for line in lines
    ):
        raise OllamaError("Invalid passage array")
    return [part for line in lines for part in split_passages(line)]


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
            ("나", answer, turn.assistant_spoken_at or turn.spoken_at),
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
    user_clocks = {
        clock_from_match(match)
        for turn, _ in turns
        for match in CLOCK_PATTERN.finditer(turn.text)
    } - {None}
    if user_clocks:
        # A reply can quote a recalled time that the user has just corrected.
        passages = [
            passage
            for passage in passages
            if all(
                clock_from_match(match) in user_clocks
                for match in CLOCK_PATTERN.finditer(passage)
            )
        ]
    return passages
