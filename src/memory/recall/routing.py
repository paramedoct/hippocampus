from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

from conversation.context import HANGUL, build_messages
from ollama_client import Message, Ollama, Reply, ToolCall

EVIDENCE_FIELD = {
    "type": "string",
    "description": "Exact words from the latest user message that require recalling this information.",
}


def memory_tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_memories",
                "description": "Search the user's saved memories for a personal fact, preference, plan, or event missing from the current conversation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Specific person, event, or topic to look up.",
                        },
                        "evidence": EVIDENCE_FIELD,
                        "subject": {
                            "type": "string",
                            "description": "Exact saved subject name, or 'user' for the speaker, when asked for a complete overview of that subject. Omit for a specific event or a dated lookup.",
                        },
                        "when": {
                            "type": "string",
                            "description": "Optional date from the question: today, tomorrow, yesterday, 오늘, 내일, 어제, or YYYY-MM-DD.",
                        },
                        "date_basis": {
                            "type": "string",
                            "enum": ["event", "spoken"],
                            "description": "Defaults to event. Set spoken if the user is asking when they mentioned something.",
                        },
                    },
                    "required": ["query", "evidence"],
                },
            },
        }
    ]


@dataclass(frozen=True)
class RecallLookup:
    query: str
    evidence: str
    when: str | None = None
    date_basis: Literal["event", "spoken"] | None = None

    def tool_call(self) -> ToolCall:
        return ToolCall(
            "search_memories",
            {key: value for key, value in asdict(self).items() if value is not None},
        )


class RecallRouter(Protocol):
    def __call__(
        self, history: Sequence[Message], current: str, /
    ) -> RecallLookup | None: ...


def recall_messages(
    history: list[Message], current: str, today: date, zone: ZoneInfo
) -> list[Message]:
    messages = build_messages(history, current)
    memory_guidance = (
        "사용자가 자신이 정하거나 고르거나 겪은 일의 구체적인 내용을 묻고 "
        "현재 대화에 답이 없으면 첫 응답으로 search_memories 도구를 호출해. "
        "예를 들어 '내가 정한 만남 장소가 어디야?'에는 만남 장소를 검색해. "
        "답을 추측하거나 되묻기 전에 도구를 사용해. "
        "개인 기억과 상관없는 일반 지식 질문에는 도구 없이 바로 답해. "
        "현재 대화에 답이 있으면 바로 답해."
        if HANGUL.search(current)
        else "If the user asks about something they decided, chose, or experienced "
        "and the answer is missing from this conversation, call search_memories "
        "as your first response. For example, for 'Where did I decide to meet?', "
        "search for the meeting location. Use the tool before guessing or asking "
        "the user to repeat the information. Answer general knowledge questions "
        "directly without a tool call. Answer directly when the "
        "current conversation is sufficient."
    )
    temporal_guidance = (
        f"오늘은 {today.isoformat()} ({zone.key})이야. 날짜가 지정된 기억 검색은 "
        "when을 써. 사건 날짜가 기본이고, 말한 날짜는 date_basis를 spoken으로 써. "
        "저장된 기억은 현재 값만 제공해. 바뀌기 전 값은 대화에서 확인하고, "
        "대화에 값이 없으면 확인할 수 없다고 답해. "
        "검색 결과에 확정된 event_date 또는 event_time이 있으면 그 값을 사용해."
        if HANGUL.search(current)
        else f"Today is {today.isoformat()} ({zone.key}). For a dated recall, "
        "use when for the event date. For when it was mentioned, also set "
        "date_basis=spoken. Saved memories contain the current value. Answer questions "
        "about a superseded value from the conversation or say it is unavailable. "
        "Use the event_date and event_time "
        "from the tool result when available."
    )
    messages[0]["content"] = (
        f"{memory_guidance}\n{temporal_guidance}\n\n{messages[0]['content']}"
    )
    return messages


def route_with_tools(ollama: Ollama, messages: list[Message]) -> Reply:
    # Wait for the tool decision before showing any text from this request.
    initial = (
        replace(ollama, on_chat_chunk=None)
        if ollama.on_chat_chunk is not None
        else ollama
    )
    return initial.chat(
        messages,
        temperature=0,
        tools=memory_tools(),
    )
