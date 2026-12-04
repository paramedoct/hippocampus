from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from datetime import datetime
from time import perf_counter

from ...chat import MAX_MESSAGE_BYTES
from ...ollama import Message, Ollama, OllamaError, Reply, ToolCall
from .. import MemoryStore
from ..temporal import (
    DATE_PATTERN,
    PREVIOUS_VALUE,
    SPOKEN_DATE,
    DateFilter,
    date_from_match,
    explicit_date,
)
from .routing import RecallRouter, recall_messages, route_with_tools
from .selection import RecallSelector, ScoreSelector, choose_memory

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


def respond_with_memory(
    ollama: Ollama,
    store: MemoryStore,
    history: list[Message],
    current: str,
    min_score: float,
    min_gap: float,
    *,
    show_memory: bool,
    router: RecallRouter | None = None,
    selector: RecallSelector | None = None,
) -> tuple[Reply, bool]:
    today = datetime.now(store.zone).date()
    messages = recall_messages(history, current, today, store.zone)
    if router is None:
        reply = route_with_tools(ollama, messages)
        call = reply.tool_call
    else:
        lookup = router(history, current)
        reply = None
        call = lookup.tool_call() if lookup is not None else None
    if call is None:
        ollama.debug("tool.none")
        ollama.debug("memory.skipped", reason="no_lookup_requested")
        if reply is None:
            reply = ollama.chat(messages, temperature=0)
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
            followup=reply is None or not bool(reply.text),
        )
        if reply is not None and reply.text:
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
        mentioned_weekdays(current)
        if date_filter is None and version is None
        else set()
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
    memory, decision = choose_memory(
        current,
        query.strip() if isinstance(query, str) else "",
        matches,
        selector if selector is not None else ScoreSelector(min_score, min_gap),
    )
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
        ollama,
        messages,
        call,
        json.dumps(result, ensure_ascii=False),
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
