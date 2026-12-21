from __future__ import annotations

from datetime import datetime
from time import perf_counter

from conversation.context import build_messages, split_system_prompt
from memory.store import MemoryStore
from ollama_client import Message, Ollama, OllamaError, Reply

MEMORY_CONTEXT_BYTES = 3000


def respond_with_retrieval(
    ollama: Ollama,
    store: MemoryStore,
    history: list[Message],
    current: str,
    *,
    min_score: float,
    system_prompt: str,
) -> Reply:
    messages = build_messages(history, current, system_prompt)
    previous = next(
        (
            message["content"]
            for message in reversed(history)
            if message["role"] == "user"
        ),
        "",
    )
    query = f"{previous}\n{current}" if previous else current
    started = perf_counter()
    try:
        matches = store.search(ollama, query)
    except OllamaError:
        ollama.debug("memory.search", status="error")
        return ollama.chat(messages, temperature=0)

    remaining = MEMORY_CONTEXT_BYTES
    excerpts: list[str] = []
    included: list[int] = []
    for match in matches:
        if match.score < min_score:
            break
        note = match.memory
        entity = ", ".join(note.entities)
        details = " ".join(
            value
            for value in (note.event_date, note.event_time, note.event_timezone)
            if value
        )
        header = f"\n{entity} ({details or note.spoken_at}):\n"
        header_size = len(header.encode())
        if header_size >= remaining:
            break
        excerpt = note.text.encode()[: remaining - header_size].decode(
            "utf-8", "ignore"
        )
        if not excerpt:
            break
        excerpts.append(header + excerpt)
        remaining -= header_size + len(excerpt.encode())
        included.append(note.id)

    decision = "no_candidates"
    if included:
        decision = "retrieved"
    elif matches and matches[0].score < min_score:
        decision = "below_min_score"
    ollama.debug(
        "memory.search",
        status="completed",
        decision=decision,
        min_score=min_score,
        included=included,
        candidate_count=len(matches),
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        candidates=[
            {"id": match.memory.id, "score": round(match.score, 4)}
            for match in matches[:3]
        ],
        detail={"query": query},
    )
    if not excerpts:
        return ollama.chat(messages, temperature=0)

    prompt, dialogue = split_system_prompt(messages)
    today = datetime.now(store.zone).date()
    notes = "".join(excerpts)
    guidance = (
        f"오늘 날짜는 {today.isoformat()} ({store.zone.key})입니다. "
        "대화 상대의 입장에서 마지막 메시지에 답하세요. 사용자가 새 소식이나 관찰을 전하면 "
        "질문이 없어도 새로 알려 준 내용을 바탕으로 짧고 구체적인 소감을 말하세요. "
        "현재 대화를 우선하고 저장된 메모는 관련이 있을 때만 배경 자료로 참고하세요. "
        "메모가 없다는 사실은 언급할 필요가 없습니다.\n"
        f"<saved_notes>{notes}\n</saved_notes>"
    )
    system = f"{prompt}\n\n{guidance}" if prompt else guidance
    request: list[Message] = [{"role": "system", "content": system}, *dialogue]
    # The inputs are already bounded in bytes; leave room for the response.
    context_tokens = max(
        4096, sum(len(message["content"].encode()) for message in request) + 1024
    )
    return ollama.chat(request, temperature=0, context_tokens=context_tokens)
