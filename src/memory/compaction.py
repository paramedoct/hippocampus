from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import DATE_PATTERN, event_time_from_excerpt
from memory.types import Match, MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = "너는 지금 대화를 마치고 기억을 정리하고 있어."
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


def _compact_context(ollama: Ollama, payload: str) -> str:
    payload = (
        payload.rstrip("\n")
        + "\n\n다음에 대화를 이어가는 데 필요한 핵심만 남겨 원문보다 훨씬 짧게 압축해 줘."
        " 기억 본문은 일반 텍스트 문장으로 써. 원문에 서식이 있어도 뜻만 남겨."
        " 굵게 표시, 제목 기호, 목록 기호, 코드 블록 등 마크다운 문법은 쓰지 마."
    )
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
        lines.append("사용자: " + _dated(turn.text, turn.spoken_at, zone))
        if answer:
            lines.append(
                "나: "
                + _dated(answer, turn.assistant_spoken_at or turn.spoken_at, zone)
            )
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


def plan_merge(
    ollama: Ollama, fresh: str, candidates: Sequence[Match], turn_id: int
) -> MemoryEdit:
    independent = MemoryEdit("add", turn_id, text=fresh)
    if not candidates:
        return independent
    notes = {m.memory.id: m.memory.text for m in candidates}
    catalog = "\n".join(f"[{key}] {text}" for key, text in notes.items())
    tool: dict[str, object] = {
        "type": "function",
        "function": {
            "name": "merge",
            "description": "새 기억과 함께 압축할 기존 기억을 선택한다.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["ids"],
            },
        },
    }
    payload = f"기존 기억\n{catalog}\n\n새 기억\n{fresh}"
    reply = ollama.chat(
        [
            {
                "role": "system",
                "content": "같은 경험을 이어가는 기억이 있으면 merge를 호출해. 독립된 경험이면 그대로 둬.",
            },
            {"role": "user", "content": payload},
        ],
        temperature=0,
        tools=[tool],
        context_tokens=max(4096, len(payload.encode()) + 1024),
    )
    call = reply.tool_call
    if call is None:
        return independent
    ids = call.arguments.get("ids")
    if (
        call.name != "merge"
        or not isinstance(ids, list)
        or not all(type(i) is int and i in notes for i in ids)
    ):
        ollama.debug("memory.invalid_selection")
        return independent
    selected = tuple(dict.fromkeys(ids))
    if not selected:
        return independent
    old = "\n".join(notes[i] for i in selected)
    result = _compact_context(ollama, f"{old}\n{fresh}")
    return MemoryEdit("replace", turn_id, selected[0], result, replaced_ids=selected)
