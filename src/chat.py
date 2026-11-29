from __future__ import annotations

import json
from dataclasses import asdict

from .memory import Match, Memory
from .ollama import Message

MAX_MESSAGE_BYTES = 1000


def recent_history(history: list[Message]) -> list[Message]:
    recent = history[-6:]
    while recent and sum(len(message["content"].encode()) for message in recent) > 1500:
        recent = recent[2:]
    return recent


def search_query(history: list[Message], current: str) -> str:
    # Previous user messages provide clues without using the assistant's guesses.
    previous = [message["content"] for message in history if message["role"] == "user"]
    return "\n".join([*previous[-1:], current])


def select_memory(
    matches: list[Match], min_score: float, min_gap: float
) -> Memory | None:
    if not matches or matches[0].score < min_score:
        return None
    if len(matches) > 1 and matches[0].score - matches[1].score <= min_gap:
        return None
    return matches[0].memory


def build_messages(
    history: list[Message], current: str, memory: Memory | None
) -> list[Message]:
    if len(current.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f"User message exceeds {MAX_MESSAGE_BYTES} UTF-8 bytes")
    if memory is not None:
        excerpt = json.dumps(asdict(memory), ensure_ascii=False)
        current = (
            f"Past conversation excerpt for reference:\n{excerpt}\n\n"
            f"Current message:\n{current}"
        )
    return [*history, {"role": "user", "content": current}]
