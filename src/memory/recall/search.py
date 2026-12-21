import json
import re
from time import perf_counter

from memory.store import MemoryStore
from memory.types import Memory
from ollama_client import Ollama, OllamaError

_PASSAGE_BREAK = re.compile(r"\n+|(?<=[.!?。！？])\s+")
_WORD = re.compile(r"[^\W_]+")


def recall(
    store: MemoryStore, ollama: Ollama, query: str, min_score: float, budget: int
) -> str:
    started = perf_counter()
    literal = store.text_matches(query)
    try:
        matches = store.search(ollama, query)
    except OllamaError:
        ollama.debug("memory.embedding_unavailable")
        matches = []
    semantic = [m.memory for m in matches if m.score >= min_score]
    notes: dict[int, Memory] = {}
    scores: dict[int, float] = {}
    for group in (literal, semantic):
        for rank, note in enumerate(group, 1):
            notes[note.id] = note
            scores[note.id] = scores.get(note.id, 0) + 1 / (60 + rank)

    included = []
    parts = []
    remaining = budget
    for key in sorted(scores, key=scores.__getitem__, reverse=True):
        note = notes[key]
        header = f"\n[{note.spoken_at}] "
        space = remaining - len(header.encode())
        if space <= 0:
            break
        body = note.text.encode()[:space].decode("utf-8", "ignore")
        if not body:
            break
        parts.append(header + body)
        included.append(key)
        remaining -= len(parts[-1].encode())

    ollama.debug(
        "memory.search",
        status="completed",
        decision="retrieved" if included else "no_candidates",
        included=included,
        candidate_count=len(scores),
        min_score=min_score,
        bytes_used=budget - remaining,
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        candidates=[
            {"id": m.memory.id, "score": round(m.score, 4)} for m in matches[:3]
        ],
        detail={
            "query": query,
            "literal": [n.id for n in literal],
            "semantic": [n.id for n in semantic],
            "excluded": [key for key in scores if key not in included],
        },
    )
    return "".join(parts)


def recall_passages(
    store: MemoryStore, ollama: Ollama, query: str, min_score: float, budget: int
) -> list[str]:
    started = perf_counter()
    passages = [
        (note, passage)
        for note in store.notes()
        for section in _PASSAGE_BREAK.split(note.text)
        for offset in range(0, len(section.strip()), 240)
        if (passage := section.strip()[offset : offset + 240].strip())
    ]
    if not passages:
        return []
    words = {
        word
        for word in _WORD.findall(query.casefold())
        if len(word) >= (3 if word.isascii() else 2)
    }
    literal = [sum(word in text.casefold() for word in words) for _, text in passages]
    try:
        semantic = store.score_passages(ollama, query, passages)
    except OllamaError:
        ollama.debug("memory.embedding_unavailable")
        semantic = [float("-inf")] * len(passages)

    ranked = sorted(
        range(len(passages)),
        key=lambda i: (literal[i], semantic[i]),
        reverse=True,
    )
    has_literal = any(literal)
    selected: dict[str, int] = {}
    included: list[int] = []
    used = 0
    for i in ranked:
        if has_literal:
            if literal[i] < literal[ranked[0]]:
                break
        elif semantic[i] < min_score:
            break
        note, text = passages[i]
        size = len(json.dumps(text, ensure_ascii=False).encode()) + 2
        if text in selected or used + size > budget:
            continue
        selected[text] = i
        included.append(note.id)
        used += size
        if len(selected) == 2:
            break

    ordered = sorted(selected, key=selected.__getitem__)
    ollama.debug(
        "memory.search",
        status="completed",
        decision="retrieved" if selected else "no_candidates",
        included=list(dict.fromkeys(included)),
        candidate_count=len(passages),
        min_score=min_score,
        bytes_used=used,
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        detail={"query": query, "passages": ordered},
    )
    return ordered
