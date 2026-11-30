from __future__ import annotations

import json
import sys
from dataclasses import asdict

from .chat import MAX_MESSAGE_BYTES, build_messages, recall_query, select_memory
from .memory import MemoryStore
from .ollama import Message, Ollama, OllamaError, ToolCall

MEMORY_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "get_preferred_name",
            "description": "Retrieve the name the user previously gave. Call only when the current message asks about the user's own name or what to call the user.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memories",
            "description": "Find past events or plans the user discussed. Use when the user refers to or gives an update on an event whose background is missing from the recent conversation. Search for the likely topic using clues in the user's message.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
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
) -> str:
    messages = build_messages(history, current, None)
    guidance = (
        "Answer the current user message directly. Use tools only when the reply "
        "requires a fact from another conversation. For greetings and small talk, "
        "reply normally. If you cannot verify a requested fact, say you do not know."
    )
    messages[-1]["content"] = f"{guidance}\n\n{messages[-1]['content']}"
    reply = ollama.chat(messages, temperature=0, tools=MEMORY_TOOLS)
    call = reply.tool_call
    if call is None:
        fallback_query = recall_query(history, current)
        if fallback_query is None:
            return reply.text
        call = ToolCall("search_memories", {"query": fallback_query})

    if call.name == "get_preferred_name":
        result = json.dumps(
            {"users_preferred_name": store.preferred_name()}, ensure_ascii=False
        )
        if show_memory:
            print("Memory lookup: preferred name", file=sys.stderr)
    elif call.name == "search_memories":
        query = call.arguments.get("query")
        matches = []
        if (
            isinstance(query, str)
            and query.strip()
            and len(query.encode()) <= MAX_MESSAGE_BYTES
        ):
            try:
                matches = store.search(ollama, query.strip())
            except OllamaError as error:
                print(f"Memory search unavailable: {error}", file=sys.stderr)
        memory = select_memory(matches, min_score, min_gap)
        result = json.dumps(
            {"past_excerpt": asdict(memory) if memory else None}, ensure_ascii=False
        )
        if show_memory:
            preview = ", ".join(
                f"{match.memory.id}={match.score:.3f}" for match in matches[:3]
            )
            selected = memory.id if memory else "none"
            print(
                f"Memory candidates: {preview or 'none'}; selected: {selected}",
                file=sys.stderr,
            )
        if reply.tool_call is None and memory is None:
            return reply.text
    else:
        return ollama.chat(messages, temperature=0).text
    return ollama.chat(messages, temperature=0, tool_result=(call, result)).text
