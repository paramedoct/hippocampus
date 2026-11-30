from __future__ import annotations

import json
import sys
from dataclasses import asdict
from time import perf_counter

from .chat import MAX_MESSAGE_BYTES, build_messages, memory_decision, recall_query
from .memory import MemoryStore
from .ollama import Message, Ollama, OllamaError, ToolCall

CHAT_OUTPUT_TOKENS = 64
EVIDENCE_FIELD = {
    "type": "string",
    "description": "Exact words from the latest user message that require recalling this information.",
}
MEMORY_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "get_preferred_name",
            "description": "Retrieve the name the user previously gave. Use only when asked what to call the user.",
            "parameters": {
                "type": "object",
                "properties": {"evidence": EVIDENCE_FIELD},
                "required": ["evidence"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memories",
            "description": "Find an older event or plan whose background is needed to answer this turn.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "evidence": EVIDENCE_FIELD},
                "required": ["query", "evidence"],
            },
        },
    },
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
) -> tuple[str, bool]:
    messages = build_messages(history, current, None)
    messages[-1]["content"] = (
        "Reply briefly to the current user. Use tools only when the reply requires a fact "
        "from another conversation. For greetings and small talk, reply normally.\n\n"
        + messages[-1]["content"]
    )
    reply = ollama.chat(
        messages,
        temperature=0,
        max_tokens=CHAT_OUTPUT_TOKENS,
        stop=("\n\n",),
        tools=MEMORY_TOOLS,
    )
    call = reply.tool_call
    source = "model"
    if call is None:
        ollama.debug("tool.none")
        fallback = recall_query(history, current)
        if fallback is None:
            ollama.debug("memory.skipped", reason="no_lookup_requested")
            return reply.text, False
        source = "fallback"
        call = ToolCall("search_memories", {"query": fallback, "evidence": current})
    ollama.debug(
        "tool.requested",
        tool=call.name
        if call.name in ("get_preferred_name", "search_memories")
        else "unknown",
        source=source,
        detail={"name": call.name, "arguments": call.arguments},
    )

    query = call.arguments.get("query")
    evidence = call.arguments.get("evidence")
    if (
        call.name not in ("get_preferred_name", "search_memories")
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
            return reply.text, False
        return ollama.chat(
            messages, temperature=0, max_tokens=CHAT_OUTPUT_TOKENS, stop=("\n\n",)
        ).text, False

    if call.name == "get_preferred_name":
        started = perf_counter()
        name = store.preferred_name()
        ollama.debug(
            "memory.profile",
            found=name is not None,
            elapsed_ms=round((perf_counter() - started) * 1000, 1),
            followup=False,
        )
        if show_memory:
            print("Memory lookup: preferred name", file=sys.stderr)
        return (
            f"I have your name as {name}." if name else "I don't know your name yet."
        ), True

    matches = []
    started = perf_counter()
    search_status = "invalid_query"
    if (
        isinstance(query, str)
        and query.strip()
        and len(query.encode()) <= MAX_MESSAGE_BYTES
    ):
        try:
            matches = store.search(ollama, query.strip())
            search_status = "completed"
        except OllamaError as error:
            search_status = "error"
            print(f"Memory search unavailable: {error}", file=sys.stderr)
    decision = memory_decision(matches, min_score, min_gap)
    memory = matches[0].memory if decision == "selected" else None
    ollama.debug(
        "memory.search",
        status=search_status,
        decision=decision,
        selected=memory.id if memory else None,
        candidates=[
            {"id": match.memory.id, "score": round(match.score, 4)}
            for match in matches[:3]
        ],
        candidate_count=len(matches),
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
    if reply.tool_call is None and memory is None:
        return reply.text, False
    result = json.dumps(
        {"past_excerpt": asdict(memory) if memory else None}, ensure_ascii=False
    )
    ollama.debug(
        "tool.followup", tool="search_memories", memory_included=memory is not None
    )
    answer = ollama.chat(
        messages,
        temperature=0,
        max_tokens=CHAT_OUTPUT_TOKENS,
        stop=("\n\n",),
        tool_result=(call, result),
    )
    return answer.text, True
