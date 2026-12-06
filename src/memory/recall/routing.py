from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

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


def allows_recall(current: str) -> bool:
    text = current.strip()
    return (
        "?" in text
        or "？" in text
        or _QUESTION_START.search(text) is not None
        or _KOREAN_REQUEST.search(text) is not None
    )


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
                            "description": "Exact name from the user question, even if it has no saved summary, or 'user' for the speaker, when asked for that subject's saved profile or a lasting detail about them. Omit for a specific event or a dated lookup.",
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
    dialogue: list[Message], today: date, zone: ZoneInfo
) -> list[Message]:
    memory_guidance = (
        "Call search_memories only when the user directly asks for a specific "
        "fact they previously shared, decided, or experienced and the answer is "
        "missing from this conversation. Respond directly to greetings, casual "
        "conversation, newly shared information, and general questions. Use the "
        "current conversation first. In casual conversation, avoid bringing up "
        "memory or asking the user to supply earlier conversation details. "
        "For saved profile information about a subject, set subject to its exact name "
        "or 'user' for the speaker. For an event, use a specific search query."
    )
    temporal_guidance = (
        f"Today is {today.isoformat()} ({zone.key}). For a dated recall, "
        "use when for the event date. For when it was mentioned, also set "
        "date_basis=spoken. Saved memories contain the current value. Answer questions "
        "about a superseded value from the conversation or ask for that detail. "
        "Use the event_date and event_time "
        "from the tool result when available."
    )
    return [
        {
            "role": "system",
            "content": f"{memory_guidance}\n{temporal_guidance}\n\n{dialogue[0]['content']}",
        },
        *dialogue[1:],
    ]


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
