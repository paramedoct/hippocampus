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


def build_messages(history: list[Message], current: str) -> list[Message]:
    if len(current.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f"User message exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes")
    guidance = (
        "Respond naturally and concisely in the user's language. Usually use one "
        "or two sentences. Use lists or headings only when requested. Respond "
        "to casual remarks directly before offering advice or analyzing emotions. "
        "Ask at most one question, only when it helps the conversation. Do not "
        "invent the user's feelings or experiences."
    )
    return [
        {"role": "system", "content": guidance},
        *history,
        {"role": "user", "content": current},
    ]
