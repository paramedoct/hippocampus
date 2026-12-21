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
            "description": "검색할 구체적인 인물, 사건 또는 주제입니다.",
        },
        "entity": {
            "type": "string",
            "description": "알고 있다면 대상의 정확한 이름을 쓰세요. 발화자는 User 값으로 표시하세요.",
        },
        "when": {
            "type": "string",
            "description": "질문에 나온 날짜가 있으면 YYYY-MM-DD 형식이나 오늘, 내일, 어제 등 사용자의 표현으로 적으세요.",
        },
        "date_basis": {
            "type": "string",
            "enum": ["event", "spoken"],
            "description": "기본값은 사건 날짜(event)입니다. 사용자가 언제 언급했는지 묻는 경우에는 발화 날짜(spoken)를 선택하세요.",
        },
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "search_memories",
                "description": "저장된 기억에서 사용자가 요청한 세부 정보나 변경하려는 기존 계획과 사실을 검색합니다.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lookups": {
                            "type": "array",
                            "description": "요청한 정보가 여러 개라면 항목별로 검색 조건을 하나씩 작성하세요.",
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
        "현재 대화를 먼저 확인하세요. 다음 두 경우에만 search_memories 도구를 호출하세요. "
        "사용자가 전에 말하거나 결정하거나 경험한 구체적인 사실을 직접 물었는데 대화에 답이 없는 경우, "
        "또는 기존 사실이나 계획의 변경을 알렸는데 앞선 맥락이 부족한 경우입니다. "
        "변경 사항이 있으면 언급된 사람이나 주제로 기존 사실이나 계획을 검색하세요. "
        "예를 들어 ‘민수가 수원에 온대. 약속 장소가 바뀌었어.’에는 다음 인자를 사용하세요. "
        '{"lookups":[{"query":"민수의 방문 계획과 약속 장소","entity":"민수"}]} '
        "인사, 잡담, 새 정보, 일반적인 질문에는 바로 답하세요. 잡담 중에 기억을 언급하거나 과거 대화를 다시 설명해 달라고 하지 마세요. "
        "부족한 정보마다 구체적인 한국어 검색어를 하나씩 작성해 lookups 배열에 담고 도구를 한 번만 호출하세요. "
        "대상을 알면 정확한 이름을 포함하고 발화자에게는 User 식별자를 사용하세요. "
        "예를 들어 ‘내가 어디 살고 누가 우리 집에 오기로 했지?’에는 다음 인자를 사용하세요. "
        '{"lookups":[{"query":"사용자의 거주지","entity":"User"},'
        '{"query":"사용자의 집을 방문할 사람","entity":"User"}]}'
    )
    temporal_guidance = (
        f"오늘 날짜는 {today.isoformat()} ({zone.key})입니다. "
        "날짜를 지정해 검색할 때는 when 필드에 사건 날짜를 넣으세요. 언급한 날짜가 기준이면 date_basis=spoken 설정도 추가하세요. "
        "저장된 기억에는 최신 값이 있습니다. 변경 전 값을 물으면 대화에서 찾아 답하거나 사용자에게 확인하세요. "
        "도구 결과에 event_date 및 event_time 값이 있으면 활용하세요."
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
