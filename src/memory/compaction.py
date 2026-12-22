from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from memory.temporal import DATE_PATTERN, event_time_from_excerpt
from memory.types import Match, MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError

_PROMPT = (
    "너는 장기 기억을 기록한다. 이미 아는 내용을 묻고 대답만 한 대화는 답변 성공 여부와 관계없이 NO_MEMORY 만 출력한다. "
    "새로 생긴 경험과 정보만 기록한다. 같은 사실을 여러 사람이 언급해도 실제 주체를 밝혀 한 번만 쓴다. "
    "예시 1. 사용자가 내 고향이 어디였지? 묻고 내가 제주라고 답함 → NO_MEMORY\n"
    "예시 2. 사용자가 고향은 서울로 정정할게 하고 내가 동의함 → 사용자의 고향은 서울이다."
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
    payload = (
        payload.rstrip("\n")
        + "\n\n사용자와 내가 새로 나눈 경험, 감정, 약속과 사실을 원문보다 짧게 압축해."
        " 발화자와 시점을 구분하고 독립적으로 갱신할 내용마다 한 줄씩 써."
        " 질문과 단순 회상 답변, 기억 조회 실패, 요약 안내는 제외하되 새 정정은 남겨."
        " 발화자 라벨, 제목, 목록 기호, 설명 없이 본문만 써. 새 내용이 없으면 NO_MEMORY 만 출력해."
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
        if result != "NO_MEMORY" and "NO_MEMORY" in result.splitlines():
            raise OllamaError("Conflicting memory response")
        if result != "NO_MEMORY":
            passages.extend(
                line.strip() for line in result.splitlines() if line.strip()
            )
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
