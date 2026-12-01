from __future__ import annotations

import json
import re
from dataclasses import asdict

from .memory import Match, Memory
from .ollama import Message

MAX_MESSAGE_BYTES = 1000
RECENT_TURNS = 3
SESSION_HISTORY_BYTES = 10_000
SESSION_HISTORY_AFTER_TRIM_BYTES = 7_500
PAST_REFERENCE = re.compile(
    r"(?:지난번(?:에)?|저번(?:에)?|그때|예전(?:에)?|전에)\s*"
    r"(?:말(?:했|한|하던)|얘기(?:했|한|하던)|이야기(?:했|한|하던)|기억나)"
    r"|\b(?:last time we (?:talked|spoke)|(?:i|we) (?:told|mentioned|talked about).+before)\b",
    re.IGNORECASE,
)
VAGUE_COMPLETION = re.compile(r"(?:드디어\s*)?(?:다\s*)?끝났(?:어(?:요)?|다)[.!…\s]*")
ENGLISH_COMPLETION = re.compile(
    r"(?:(?:it(?:'s| is)|i(?:'m| am)) (?:finally )?(?:over|done)|finally done)[.!…\s]*",
    re.IGNORECASE,
)
ENGLISH_RESUME = re.compile(
    r"i (?:just )?(?:got back|came back)(?: from (?:talking|meeting) with [^.?!\n]{1,60})?",
    re.IGNORECASE,
)
IMPLICIT_RESUME = re.compile(
    r"(?:(?:오늘|어제|방금)\s*)?(?:보고\s*왔|다녀\s*왔|갔다\s*왔)(?:어(?:요)?|다)"
    r"|[^.!?\n]{1,60}(?:랑|하고|와|과)\s*(?:얘기|이야기)하고\s*돌아왔(?:어(?:요)?|다)"
)
HANGUL = re.compile(r"[가-힣]")


def unresolved_topic(history: list[Message], current: str) -> str | None:
    if any(message["role"] == "user" for message in history):
        return None
    if VAGUE_COMPLETION.fullmatch(current.strip()):
        return "어떤 일이 끝났어?"
    if ENGLISH_COMPLETION.fullmatch(current.strip()):
        return "What just ended?"
    statement = re.split(r"[.!?…]\s*", current.strip(), maxsplit=1)[0]
    if IMPLICIT_RESUME.fullmatch(statement):
        return "어떤 일이었어?"
    if ENGLISH_RESUME.fullmatch(statement):
        return "What did you get back from?"
    return None


def recall_query(history: list[Message], current: str) -> str | None:
    statement = re.split(r"[.!?…]\s*", current.strip(), maxsplit=1)[0]
    if " from " in statement.casefold() and ENGLISH_RESUME.fullmatch(statement):
        return current
    if PAST_REFERENCE.search(current) or unresolved_topic(history, current):
        return search_query(history, current)
    return None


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


def search_query(history: list[Message], current: str) -> str:
    # Previous user messages provide clues without using the assistant's guesses.
    previous = [message["content"] for message in history if message["role"] == "user"]
    return "\n".join([*previous[-1:], current])


def select_memory(
    matches: list[Match], min_score: float, min_gap: float
) -> Memory | None:
    return (
        matches[0].memory
        if memory_decision(matches, min_score, min_gap) == "selected"
        else None
    )


def memory_decision(matches: list[Match], min_score: float, min_gap: float) -> str:
    if not matches:
        return "no_candidates"
    if matches[0].score < min_score:
        return "below_min_score"
    if len(matches) > 1 and matches[0].score - matches[1].score <= min_gap:
        return "ambiguous_scores"
    return "selected"


def build_messages(
    history: list[Message], current: str, memory: Memory | None
) -> list[Message]:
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
    if memory is not None:
        excerpt = json.dumps(asdict(memory), ensure_ascii=False)
        guidance += (
            (
                " 과거 발췌는 관련 있을 때만 참고하고, 최근 대화의 흐름을 우선해."
                if korean
                else " Use the past excerpt only when relevant and prioritize recent dialogue."
            )
        )
        guidance += f"\n\nPast conversation excerpt:\n{excerpt}"
    return [
        {"role": "system", "content": guidance},
        *history,
        {"role": "user", "content": current},
    ]
