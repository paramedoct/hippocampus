from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import DATE_PATTERN, event_time_from_excerpt
from memory.types import SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = "다음에 대화를 이어갈 수 있도록, 네가 나눈 대화에서 기억할 내용을 간결하게 정리해 둬."
_PERIOD = re.compile(
    r"(?<![가-힣])(지난|이번|다음)\s*(주|달)(?=$|[^가-힣]|[에은는이가지도부까의])"
)


def _dated(text: str, turn: SourceTurn, zone: ZoneInfo) -> str:
    today = (
        datetime.fromisoformat(turn.spoken_at.replace("Z", "+00:00"))
        .astimezone(zone)
        .date()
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
            event_time_from_excerpt(match.group(), turn.spoken_at, zone).event_date
            or match.group()
        )

    return _PERIOD.sub(period, DATE_PATTERN.sub(day, text))


def _compact_context(ollama: Ollama, payload: str) -> str:
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        context_tokens=max(4096, len(payload.encode()) + 1536),
    )
    if not reply.text.strip() or reply.done_reason == "length":
        raise OllamaError("Incomplete memory response")
    return reply.text


def compact_dialogue(
    ollama: Ollama, turns: Sequence[tuple[SourceTurn, str | None]], zone: ZoneInfo
) -> str:
    lines = []
    for turn, answer in turns:
        lines.append("상대: " + _dated(turn.text, turn, zone))
        if answer:
            lines.append("나: " + _dated(answer, turn, zone))
    chunks = []
    current = ""
    for line in lines:
        for pos in range(0, len(line), 2000):
            part = line[pos : pos + 2000]
            if current and len((current + part).encode()) > 6000:
                chunks.append(current)
                current = ""
            current += part + "\n"
    chunks.append(current)
    results = [_compact_context(ollama, chunk) for chunk in chunks]
    while len(results) > 1:
        results = [
            _compact_context(ollama, "\n".join(results[i : i + 2]))
            if i + 1 < len(results)
            else results[i]
            for i in range(0, len(results), 2)
        ]
    return results[0]
