from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, replace
from datetime import datetime
from time import perf_counter

from .chat import HANGUL, MAX_MESSAGE_BYTES, build_messages, memory_decision
from .memory import MemoryStore
from .ollama import Message, Ollama, OllamaError, Reply, ToolCall
from .temporal import (
    DATE_PATTERN,
    PREVIOUS_VALUE,
    SPOKEN_DATE,
    DateFilter,
    date_from_match,
    explicit_date,
)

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
                        "when": {
                            "type": "string",
                            "description": "Optional date from the question: today, tomorrow, yesterday, 오늘, 내일, 어제, or YYYY-MM-DD.",
                        },
                        "date_basis": {
                            "type": "string",
                            "enum": ["event", "spoken"],
                            "description": "Defaults to event. Set spoken if the user is asking when they mentioned something.",
                        },
                        "version": {
                            "type": "string",
                            "enum": ["previous"],
                            "description": "Use previous for the value before the latest change. Omit for the current value.",
                        },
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
    today = datetime.now(store.zone).date()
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
    temporal_guidance = (
        f"오늘은 {today.isoformat()} ({store.zone.key})이야. 날짜가 지정된 기억 검색은 "
        "when을 써. 사건 날짜가 기본이고, 말한 날짜는 date_basis를 spoken으로 써. "
        "바뀌기 전 값을 묻고 현재 대화에 답이 없으면 version을 previous로 검색해. "
        "검색 결과에 확정된 event_date 또는 event_time이 있으면 그 값을 사용해."
        if HANGUL.search(current)
        else f"Today is {today.isoformat()} ({store.zone.key}). For a dated recall, "
        "use when for the event date. For when it was mentioned, also set "
        "date_basis=spoken. Use version=previous for the value before the latest change if "
        "it is missing from the conversation. Use the event_date and event_time "
        "from the tool result when available."
    )
    messages[0]["content"] = (
        f"{memory_guidance}\n{temporal_guidance}\n\n{messages[0]['content']}"
    )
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

    when = call.arguments.get("when")
    basis = call.arguments.get("date_basis")
    version = call.arguments.get("version")
    # These conditions refine a valid model call. They never start a lookup.
    if version is None and PREVIOUS_VALUE.search(current):
        version = "previous"
    date_filter = None
    valid_temporal = version in (None, "previous")
    spoken_date = SPOKEN_DATE.search(current) is not None
    if when is None and version is None and (basis is not None or spoken_date):
        requested_day = explicit_date(current, today)
        if requested_day is not None:
            when = requested_day.isoformat()
    if basis is None and when is not None and spoken_date:
        basis = "spoken"
    if when is not None or basis is not None:
        matched_date = (
            DATE_PATTERN.fullmatch(when.strip()) if isinstance(when, str) else None
        )
        day = date_from_match(matched_date, today) if matched_date else None
        if day is not None and basis in (None, "event", "spoken"):
            date_filter = DateFilter(
                "spoken" if basis == "spoken" else "event", day, store.zone
            )
        else:
            valid_temporal = False
    weekdays = (
        mentioned_weekdays(current) if date_filter is None and version is None else set()
    )
    if weekdays:
        query = current
    matches = []
    excluded_ids: list[int] = []
    started = perf_counter()
    search_status = "invalid_query" if valid_temporal else "invalid_temporal_filter"
    if (
        valid_temporal
        and isinstance(query, str)
        and query.strip()
        and len(query.encode()) <= MAX_MESSAGE_BYTES
    ):
        try:
            matches = (
                store.search(ollama, query.strip(), date_filter=date_filter)
                if date_filter is not None
                else store.search(ollama, query.strip())
            )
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
    excerpt: dict[str, object] | None = asdict(memory) if memory else None
    result_key = "past_excerpt"
    if version == "previous":
        result_key = "previous_version"
        excerpt = store.previous_version(memory) if memory is not None else None
        if memory is not None and excerpt is None:
            decision = "no_previous_version"
    selected_id = memory.id if memory is not None and excerpt is not None else None
    ollama.debug(
        "memory.search",
        min_score=min_score,
        min_gap=min_gap,
        status=search_status,
        decision=decision,
        selected=selected_id,
        candidates=[
            {"id": match.memory.id, "score": round(match.score, 4)}
            for match in matches[:3]
        ],
        candidate_count=len(matches),
        excluded_weekday_ids=excluded_ids,
        elapsed_ms=round((perf_counter() - started) * 1000, 1),
        date_basis=date_filter.basis if date_filter else None,
        date=date_filter.day.isoformat() if date_filter else None,
        version=version if version == "previous" else None,
        detail={"query": query, "selected_excerpt": excerpt},
    )
    if show_memory:
        preview = ", ".join(
            f"{match.memory.id}={match.score:.3f}" for match in matches[:3]
        )
        print(
            f"Memory candidates: {preview or 'none'}; selected: {selected_id or 'none'}",
            file=sys.stderr,
        )
    result: dict[str, object] = {result_key: excerpt}
    if date_filter is not None:
        result["date_filter"] = {
            "basis": date_filter.basis,
            "date": date_filter.day.isoformat(),
        }
    if not valid_temporal:
        result["error"] = "Invalid time filter. Ask for a supported date or date basis."
    return continue_with_memory(
        ollama, messages, call, json.dumps(result, ensure_ascii=False),
        found=excerpt is not None,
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
