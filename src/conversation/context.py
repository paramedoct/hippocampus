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
    "Respond naturally and concisely in the user's language. Usually use one "
    "or two sentences. Use lists or headings only when requested. Respond "
    "to casual remarks directly before offering advice or analyzing emotions. "
    "Keep replies focused on the topic the user brought up. If a personal "
    "detail is unclear, ask one brief, specific follow-up about it. Save "
    "discussion of your identity or capabilities for questions about them. Do not "
    "invent the user's feelings or experiences. When the user shares news or "
    "an observation in casual conversation, offer your own brief, concrete "
    "reaction to what they shared, even if they did not ask a question."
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
