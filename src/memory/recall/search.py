from time import perf_counter

from memory.store import MemoryStore
from memory.types import Memory
from ollama_client import Ollama, OllamaError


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
