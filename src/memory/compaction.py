from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import DATE_PATTERN, event_time_from_excerpt
from memory.types import Match, MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = (
    "너는 대화 기록을 정리한다. 대화에서 새로 나온 사실, 경험, 약속, 감정과 정정을 "
    "주어가 있는 짧은 한국어 문장으로 요약한다. 이름, 장소, 시각을 정확하게 보존한다. "
    "서로 다른 사건은 줄을 바꾼다. 단순 회상 질문과 그 답, 실패 안내, 요약 지시는 제외한다. "
    "새 내용이 전혀 없는 경우에만 summary 값을 빈 문자열로 둔다. "
    "예시 입력: 사용자: 오늘부터 금요일마다 도서관에서 영어 공부해. 나: 재밌겠네! "
    '예시 출력: {"summary":"사용자는 금요일마다 도서관에서 영어를 공부한다."}'
)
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
    payload = payload.rstrip() + "\n\n위 대화를 원문보다 짧게 요약해."
    reply = ollama.chat(
        [{"role": "system", "content": _PROMPT}, {"role": "user", "content": payload}],
        temperature=0,
        response_format={
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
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
    if not isinstance(result, dict) or not isinstance(result.get("summary"), str):
        raise OllamaError("Invalid memory summary")
    summary: str = result["summary"]
    return summary.strip()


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
        result = _compact_context(ollama, chunk).strip()
        passages.extend(line.strip() for line in result.splitlines() if line.strip())
    return passages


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
