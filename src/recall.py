from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, replace
from time import perf_counter

from .chat import HANGUL, MAX_MESSAGE_BYTES, build_messages, memory_decision
from .memory import MemoryStore
from .ollama import Message, Ollama, OllamaError, Reply, ToolCall

EVIDENCE_FIELD = {
    "type": "string",
    "description": "Exact words from the latest user message that require recalling this information.",
}


WEEKDAYS = tuple(
    zip(
        "월화수목금토일",
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
        strict=True,
    )
)


def mentioned_weekdays(text: str) -> set[str]:
    return {
        english
        for korean, english in WEEKDAYS
        if f"{korean}요일" in text or re.search(rf"\b{english}\b", text, re.IGNORECASE)
    }


def memory_tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_memories",
                "description": "Search the user's saved memories for a personal fact, preference, plan, or event missing from the current conversation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Specific person, event, or topic to look up.",
                        },
                        "evidence": EVIDENCE_FIELD,
                    },
                    "required": ["query", "evidence"],
                },
            },
        }
    ]


def respond_with_memory(
    ollama: Ollama,
    store: MemoryStore,
    history: list[Message],
    current: str,
    min_score: float,
    min_gap: float,
    *,
    show_memory: bool,
) -> tuple[Reply, bool]:
    messages = build_messages(history, current, None)
    memory_guidance = (
        "사용자가 자신이 정하거나 고르거나 겪은 일의 구체적인 내용을 묻고 "
        "현재 대화에 답이 없으면 첫 응답으로 search_memories 도구를 호출해. "
        "예를 들어 '내가 정한 만남 장소가 어디야?'에는 만남 장소를 검색해. "
        "답을 추측하거나 되묻기 전에 도구를 사용해. "
        "일반 지식 질문이나 현재 대화에 답이 있는 질문은 바로 답해."
        if HANGUL.search(current)
        else "If the user asks about something they decided, chose, or experienced "
        "and the answer is missing from this conversation, call search_memories "
        "as your first response. For example, for 'Where did I decide to meet?', "
        "search for the meeting location. Use the tool before guessing or asking "
        "the user to repeat the information. Answer directly when general knowledge "
        "or the current conversation is sufficient."
    )
    messages[0]["content"] = f"{memory_guidance}\n\n{messages[0]['content']}"
    # Wait for the tool decision before showing any text from this request.
    initial = (
        replace(ollama, on_chat_chunk=None)
        if ollama.on_chat_chunk is not None
        else ollama
    )
    reply = initial.chat(
        messages,
        temperature=0,
        tools=memory_tools(),
    )
    call = reply.tool_call
    if call is None:
        ollama.debug("tool.none")
        ollama.debug("memory.skipped", reason="no_lookup_requested")
        return reply, False
    ollama.debug(
        "tool.requested",
        tool=call.name if call.name == "search_memories" else "unknown",
        source="model",
        detail={"name": call.name, "arguments": call.arguments},
    )

    query = call.arguments.get("query")
    evidence = call.arguments.get("evidence")
    if (
        call.name != "search_memories"
        or not isinstance(evidence, str)
        or not evidence.strip()
        or evidence.casefold() not in current.casefold()
    ):
        ollama.debug(
            "tool.rejected",
            reason="unknown_tool_or_missing_current_evidence",
            followup=not bool(reply.text),
        )
        if reply.text:
            return reply, False
        return ollama.chat(messages, temperature=0), False

    weekdays = mentioned_weekdays(current)
    if weekdays:
        query = current
    matches = []
    excluded_ids: list[int] = []
    started = perf_counter()
    search_status = "invalid_query"
    if (
        isinstance(query, str)
        and query.strip()
        and len(query.encode()) <= MAX_MESSAGE_BYTES
    ):
        try:
            matches = store.search(ollama, query.strip())
            if weekdays:
                eligible = []
                for match in matches:
                    if weekdays & mentioned_weekdays(match.memory.text):
                        eligible.append(match)
                    else:
                        excluded_ids.append(match.memory.id)
                matches = eligible
            search_status = "completed"
        except OllamaError as error:
            search_status = "error"
            print(f"Memory search unavailable: {error}", file=sys.stderr)
    decision = memory_decision(matches, min_score, min_gap)
    memory = matches[0].memory if decision == "selected" else None
    ollama.debug(
        "memory.search",
        min_score=min_score,
        min_gap=min_gap,
        status=search_status,
        decision=decision,
        selected=memory.id if memory else None,
        candidates=[
            {"id": match.memory.id, "score": round(match.score, 4)}
            for match in matches[:3]
        ],
        candidate_count=len(matches),
        excluded_weekday_ids=excluded_ids,
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        detail={"query": query, "selected_excerpt": asdict(memory) if memory else None},
    )
    if show_memory:
        preview = ", ".join(
            f"{match.memory.id}={match.score:.3f}" for match in matches[:3]
        )
        print(
            f"Memory candidates: {preview or 'none'}; selected: {memory.id if memory else 'none'}",
            file=sys.stderr,
        )
    result = json.dumps(
        {"past_excerpt": asdict(memory) if memory else None}, ensure_ascii=False
    )
    return continue_with_memory(
        ollama, messages, call, result, found=memory is not None
    ), True


def continue_with_memory(
    ollama: Ollama, messages: list[Message], call: ToolCall, result: str, *, found: bool
) -> Reply:
    ollama.debug("tool.followup", tool=call.name, memory_included=found)
    return ollama.chat(
        messages,
        temperature=0,
        tool_result=(call, result),
    )
