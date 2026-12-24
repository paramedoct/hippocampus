from __future__ import annotations

from ollama_client import Message

MAX_MESSAGE_BYTES = 1000
RECENT_TURNS = 3
SESSION_HISTORY_BYTES = 10_000
SESSION_HISTORY_AFTER_TRIM_BYTES = 7_500
RECALLED_MEMORY_PREFIX = "[recalled memory]\n"
ASSISTANT_ROLE_GUIDANCE = (
    "대화에서 role이 assistant인 발화는 네가 이전에 생성한 답변이다. "
    "그 발화를 회고할 때는 네가 한 답변이라고 1인칭으로 인식하라."
)


def recent_history(history: list[Message]) -> list[Message]:
    recent = history[-2 * RECENT_TURNS :]
    while len(recent) > 2 and sum(len(m["content"].encode()) for m in recent) > 1500:
        recent = recent[2:]
    return recent


def trim_session_history(history: list[Message]) -> list[Message]:
    persistent = [message for message in history if message["role"] == "system"]
    dialogue = [message for message in history if message["role"] != "system"]
    sizes = [len(message["content"].encode()) for message in dialogue]
    total = sum(sizes)
    if total <= SESSION_HISTORY_BYTES:
        return [*persistent, *dialogue]
    start = 0
    while total > SESSION_HISTORY_AFTER_TRIM_BYTES and start + 2 < len(dialogue):
        total -= sizes[start] + sizes[start + 1]
        start += 2
    return [*persistent, *dialogue[start:]]


def recalled_memory_texts(history: list[Message]) -> set[str]:
    return {
        message["content"][len(RECALLED_MEMORY_PREFIX) :]
        for message in history
        if message["role"] == "system"
        and message["content"].startswith(RECALLED_MEMORY_PREFIX)
    }


def append_recalled_context(history: list[Message], passages: list[str]) -> None:
    existing = recalled_memory_texts(history)
    for passage in passages:
        if passage and passage not in existing:
            history.append(
                {"role": "system", "content": f"{RECALLED_MEMORY_PREFIX}{passage}"}
            )
            existing.add(passage)


DEFAULT_SYSTEM_PROMPT = "한국어로 대화하세요."


def build_messages(
    history: list[Message], current: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT
) -> list[Message]:
    if len(current.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f"User message exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes")
    messages: list[Message] = []
    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": f"{ASSISTANT_ROLE_GUIDANCE}\n\n{system_prompt}",
            }
        )
    return [*messages, *history, {"role": "user", "content": current}]


def split_system_prompt(messages: list[Message]) -> tuple[str, list[Message]]:
    if messages and messages[0]["role"] == "system":
        return messages[0]["content"], messages[1:]
    return "", messages
