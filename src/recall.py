from __future__ import annotations

import json
import sys
from dataclasses import asdict

from .chat import MAX_MESSAGE_BYTES, build_messages, recall_query, select_memory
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
    if call is None:
        fallback = recall_query(history, current)
        if fallback is None:
            return reply.text, False
        call = ToolCall("search_memories", {"query": fallback, "evidence": current})

    query = call.arguments.get("query")
    evidence = call.arguments.get("evidence")
    if (
        call.name not in ("get_preferred_name", "search_memories")
        or not isinstance(evidence, str)
        or not evidence.strip()
        or evidence.casefold() not in current.casefold()
    ):
        if reply.text:
            return reply.text, False
        return ollama.chat(
            messages, temperature=0, max_tokens=CHAT_OUTPUT_TOKENS, stop=("\n\n",)
        ).text, False

    if call.name == "get_preferred_name":
        name = store.preferred_name()
        if show_memory:
            print("Memory lookup: preferred name", file=sys.stderr)
        return (
            f"I have your name as {name}." if name else "I don't know your name yet."
        ), True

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
    answer = ollama.chat(
        messages,
        temperature=0,
        max_tokens=CHAT_OUTPUT_TOKENS,
        stop=("\n\n",),
        tool_result=(call, result),
    )
    return answer.text, True
