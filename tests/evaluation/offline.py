from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TypedDict, cast

from src.conversation.context import HANGUL, build_messages, recent_history
from src.memory import Match, Memory, MemoryStore
from src.memory.recall.selection import RecallSelector, ScoreSelector, choose_memory
from src.ollama import Message, Ollama, OllamaError, Reply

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


def search_query(history: list[Message], current: str) -> str:
    # Previous user messages provide clues without using the assistant's guesses.
    previous = [message["content"] for message in history if message["role"] == "user"]
    return "\n".join([*previous[-1:], current])


def evaluation_messages(
    history: list[Message], current: str, memory: Memory | None
) -> list[Message]:
    messages = build_messages(history, current)
    if memory is not None:
        korean = HANGUL.search(current) is not None
        excerpt = json.dumps(asdict(memory), ensure_ascii=False)
        messages[0]["content"] += (
            " 과거 발췌는 관련 있을 때만 참고하고, 최근 대화의 흐름을 우선해."
            if korean
            else " Use the past excerpt only when relevant and prioritize recent dialogue."
        )
        messages[0]["content"] += f"\n\nPast conversation excerpt:\n{excerpt}"
    return messages


class Utterance(TypedDict):
    speaker: str
    spoken_at: str
    text: str


class Case(TypedDict):
    id: str
    memories: list[Utterance]
    recent: list[Message]
    message: str
    expected_memory: int | None
    expected_behavior: str


def evaluate_case(
    ollama: Ollama,
    case: Case,
    min_score: float,
    min_gap: float,
    directory: Path,
    *,
    selector: RecallSelector | None = None,
) -> None:
    store = MemoryStore(directory / "memory.sqlite3")
    memories = [
        store.remember(ollama, note["speaker"], note["spoken_at"], note["text"])
        for note in case["memories"]
    ]
    expected = case["expected_memory"]
    gold = memories[expected] if expected is not None else None
    recent = recent_history(case["recent"])
    current = case["message"]
    query = recall_query(recent, current)
    fallback = unresolved_topic(recent, current)
    if selector is None:
        selector = ScoreSelector(min_score, min_gap)

    for condition in ("none", "oracle", "semantic"):
        selected: Memory | None = gold if condition == "oracle" else None
        matches: list[Match] = []
        search_ms: float | None = None
        if condition == "semantic" and query is not None:
            started = perf_counter()
            matches = store.search(ollama, query)
            selected, _ = choose_memory(current, query, matches, selector)
            search_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        if fallback and selected is None:
            reply = Reply(fallback, None)
            chat_ms = None
        else:
            reply = ollama.chat(
                evaluation_messages(recent, current, selected), temperature=0
            )
            chat_ms = (perf_counter() - started) * 1000
        print(
            json.dumps(
                {
                    "case": case["id"],
                    "condition": condition,
                    "chat_model": ollama.chat_model,
                    "embedding_model": ollama.embedding_model,
                    "recent": recent,
                    "message": current,
                    "expected_behavior": case["expected_behavior"],
                    "expected_memory": asdict(gold) if gold else None,
                    "selected_memory": asdict(selected) if selected else None,
                    "candidates": [
                        {"id": match.memory.id, "score": match.score}
                        for match in matches[:3]
                    ],
                    "min_score": min_score,
                    "min_gap": min_gap,
                    "reply": reply.text,
                    "prompt_tokens": reply.prompt_tokens,
                    "search_ms": search_ms,
                    "chat_ms": chat_ms,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def run_evaluation(
    ollama: Ollama, case_id: str | None, min_score: float, min_gap: float
) -> None:
    with Path(__file__).with_name("cases.json").open(encoding="utf-8") as source:
        cases = cast(list[Case], json.load(source))
    selected = [case for case in cases if case_id is None or case["id"] == case_id]
    if not selected:
        available = ", ".join(case["id"] for case in cases)
        raise ValueError(f"Unknown case {case_id!r}. Available cases: {available}")
    for case in selected:
        with TemporaryDirectory(prefix="hippocampus-eval-") as directory:
            evaluate_case(ollama, case, min_score, min_gap, Path(directory))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare offline recall conditions")
    parser.add_argument(
        "--url", default=os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    )
    parser.add_argument("--chat-model", default="lfm3:1.7b")
    parser.add_argument(
        "--embedding-model", default="hf.co/LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0"
    )
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--min-gap", type=float, default=0.04)
    parser.add_argument("--case", help="Run only the named case")
    args = parser.parse_args(argv)
    url = args.url if "://" in args.url else f"http://{args.url}"
    try:
        if not -1 <= args.min_score <= 1 or not 0 <= args.min_gap <= 2:
            raise ValueError("Use a score from -1 to 1 and a gap from 0 to 2")
        ollama = Ollama(url, args.chat_model, args.embedding_model, args.timeout)
        run_evaluation(ollama, args.case, args.min_score, args.min_gap)
    except (OllamaError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
