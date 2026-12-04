from __future__ import annotations

import re

from ollama_client import Message

MAX_MESSAGE_BYTES = 1000
RECENT_TURNS = 3
SESSION_HISTORY_BYTES = 10_000
SESSION_HISTORY_AFTER_TRIM_BYTES = 7_500
HANGUL = re.compile(r"[가-힣]")


def recent_history(history: list[Message]) -> list[Message]:
    recent = history[-2 * RECENT_TURNS :]
    while len(recent) > 2 and sum(len(m["content"].encode()) for m in recent) > 1500:
        recent = recent[2:]
    return recent


def trim_session_history(history: list[Message]) -> list[Message]:
    sizes = [len(message["content"].encode()) for message in history]
    total = sum(sizes)
    if total <= SESSION_HISTORY_BYTES:
        return history
    start = 0
    while total > SESSION_HISTORY_AFTER_TRIM_BYTES and start + 2 < len(history):
        total -= sizes[start] + sizes[start + 1]
        start += 2
    return history[start:]


def build_messages(history: list[Message], current: str) -> list[Message]:
    if len(current.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f"User message exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes")
    korean = HANGUL.search(current) is not None
    guidance = (
        "한국어로 자연스럽고 편하게 대화해. 보통 한두 문장으로 "
        "답하고, 목록이나 제목은 요청받았을 때만 써. 일상 이야기를 들으면 해결책이나 "
        "감정 분석부터 하지 말고, 먼저 그 말에 가볍고 구체적으로 반응해. 질문은 꼭 "
        "필요할 때만 하나 하고, 사용자가 말하지 않은 감정이나 경험은 지어내지 마."
        if korean
        else "Respond naturally and concisely in the user's language. "
        "Usually use one or two sentences; avoid lists unless requested. Do not turn casual "
        "remarks into advice or emotional analysis. First react to what the user shared. "
        "Ask a question only when it naturally helps the conversation, and do not invent "
        "the user's feelings or experiences."
    )
    return [
        {"role": "system", "content": guidance},
        *history,
        {"role": "user", "content": current},
    ]
