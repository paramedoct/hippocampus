from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

from conversation.context import split_system_prompt
from ollama_client import Message, Ollama, Reply, ToolCall

_QUESTION_START = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:who|what|when|where|why|which|how)\b|"
    r"(?:do|did|does|can|could|would|will|have|has|is|are|was|were)\s+(?:i|you|we|he|she|they|it)\b|"
    r"(?:please\s+)?(?:tell|remind|show)\s+me\b)",
    re.IGNORECASE,
)
_KOREAN_REQUEST = re.compile(
    r"(?:알려\s*(?:줘|주세요)|말해\s*(?:줘|주세요)|기억나(?:요|니)?|기억해(?:요|니)|"
    r"인가요|나요|까요|니|습니까)[.!\s]*$"
)
_CONTEXT_UPDATE = re.compile(
    r"\b(?:the|our|my|that|this)\s+[^.!?\n]{1,80}?\s+"
    r"(?:(?:(?:has|had)\s+)?changed|(?:(?:has|had) been|is|was|were|are)\s+"
    r"(?:changed|moved|rescheduled|cancelled|canceled))\b"
    r"|(?:그때|저번에|전에|기존|원래|약속|일정)[^.!?\n]{0,40}"
    r"(?:바뀌|바꿨|바꿔|변경됐|변경했|변경되|취소됐|취소했)",
    re.IGNORECASE,
)


def references_updated_context(current: str) -> bool:
    return _CONTEXT_UPDATE.search(current) is not None


def allows_recall(current: str) -> bool:
    text = current.strip()
    return (
        "?" in text
        or "？" in text
        or _QUESTION_START.search(text) is not None
        or _KOREAN_REQUEST.search(text) is not None
        or references_updated_context(text)
    )


def memory_tools() -> list[dict[str, object]]:
    lookup_properties = {
        "query": {
            "type": "string",
            "description": "Specific person, event, or topic to look up.",
        },
        "entity": {
            "type": "string",
            "description": "Exact entity name when known, or User for the speaker.",
        },
        "when": {
            "type": "string",
            "description": "Optional date mentioned in the question. Use YYYY-MM-DD or the user's expression for today, tomorrow, or yesterday.",
        },
        "date_basis": {
            "type": "string",
            "enum": ["event", "spoken"],
            "description": "Defaults to event. Set spoken if the user is asking when they mentioned something.",
        },
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "search_memories",
                "description": "Search saved memories for requested details or existing plans and facts the user refers to when giving an update.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lookups": {
                            "type": "array",
                            "description": "For multiple requested details, supply one lookup per detail.",
                            "items": {
                                "type": "object",
                                "properties": lookup_properties,
                                "required": ["query"],
                            },
                        },
                    },
                    "required": ["lookups"],
                },
            },
        }
    ]


@dataclass(frozen=True)
class RecallLookup:
    query: str
    when: str | None = None
    date_basis: Literal["event", "spoken"] | None = None
    entity: str | None = None

    def tool_call(self) -> ToolCall:
        return ToolCall(
            "search_memories",
            {key: value for key, value in asdict(self).items() if value is not None},
        )


class RecallRouter(Protocol):
    def __call__(
        self, history: Sequence[Message], current: str, /
    ) -> RecallLookup | Sequence[RecallLookup] | None: ...


def recall_messages(
    dialogue: list[Message], today: date, zone: ZoneInfo
) -> list[Message]:
    memory_guidance = (
        "Call search_memories only when the user directly asks for a specific "
        "fact they previously shared, decided, or experienced and the answer is "
        "missing from this conversation, or when the user refers to a prior fact "
        "or plan they are updating and its context is missing. For an update, "
        "search for the existing fact or plan using the named person or topic. "
        "For 'John will visit Suwon. The promised place changed.', use "
        '{"lookups":[{"query":"John\'s planned visit and agreed meeting place",'
        '"entity":"John"}]}. '
        "Respond directly to greetings, casual "
        "conversation, newly shared information, and general questions. Use the "
        "current conversation first. In casual conversation, avoid bringing up "
        "memory or asking the user to supply earlier conversation details. "
        "Make one tool call with a lookups array containing one specific query "
        "per missing detail. Include an entity name when identified. Use User "
        "for the speaker. For example, to recall where I live and who is visiting, "
        'use {"lookups":[{"query":"where the user lives","entity":"User"},'
        '{"query":"planned visit to the user at home","entity":"User"}]}.'
    )
    temporal_guidance = (
        f"Today is {today.isoformat()} ({zone.key}). For a dated recall, "
        "use when for the event date. For when it was mentioned, also set "
        "date_basis=spoken. Saved memories contain the current value. Answer questions "
        "about a superseded value from the conversation or ask for that detail. "
        "Use the event_date and event_time "
        "from the tool result when available."
    )
    prompt, messages = split_system_prompt(dialogue)
    system = f"{memory_guidance}\n{temporal_guidance}"
    if prompt:
        system += f"\n\n{prompt}"
    return [{"role": "system", "content": system}, *messages]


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
