from __future__ import annotations

from ollama_client import Message

MAX_MESSAGE_BYTES = 1000
RECENT_TURNS = 3
SESSION_HISTORY_BYTES = 10_000
SESSION_HISTORY_AFTER_TRIM_BYTES = 7_500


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


DEFAULT_SYSTEM_PROMPT = (
    "기본적으로 한국어로 자연스럽고 간결하게 답하세요. 사용자가 다른 언어를 요청하면 따르세요. "
    "보통 한두 문장으로 답하고 목록이나 제목은 요청받았을 때만 사용하세요. "
    "일상적인 이야기에는 조언이나 감정 분석에 앞서 이야기 자체에 반응하세요. "
    "질문이 없어도 새 소식이나 관찰에 대해 짧고 구체적인 소감을 말하세요. "
    "사용자가 꺼낸 주제에 집중하고 개인적인 내용이 불분명하면 한 가지만 구체적으로 되물으세요. "
    "자신의 정체나 기능은 질문받을 때만 설명하고 사용자의 감정이나 경험을 지어내지 마세요."
)


def build_messages(
    history: list[Message], current: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT
) -> list[Message]:
    if len(current.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f"User message exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes")
    messages: list[Message] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    return [*messages, *history, {"role": "user", "content": current}]


def split_system_prompt(messages: list[Message]) -> tuple[str, list[Message]]:
    if messages and messages[0]["role"] == "system":
        return messages[0]["content"], messages[1:]
    return "", messages
