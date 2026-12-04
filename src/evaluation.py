from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TypedDict, cast

from .chat import build_messages, recall_query, recent_history, unresolved_topic
from .memory import Match, Memory, MemoryStore
from .memory.recall.selection import RecallSelector, ScoreSelector, choose_memory
from .ollama import Message, Ollama, Reply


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
                build_messages(recent, current, selected), temperature=0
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
