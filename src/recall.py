from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from time import perf_counter

from .chat import MAX_MESSAGE_BYTES, build_messages, memory_decision, recall_query
from .memory import MemoryStore
from .ollama import Message, Ollama, OllamaError, ToolCall

CHAT_OUTPUT_TOKENS = 64
PERSONAL = re.compile(r"\b(?:i|my|me|mine)\b", re.IGNORECASE)
RECALL_CUES = re.compile(
    r"\b(?:remember|recall|said|tell|told|prefer|favorite|usually|like)\b",
    re.IGNORECASE,
)
GENERAL_WORDS = {
    "what",
    "when",
    "where",
    "which",
    "does",
    "want",
    "know",
    "about",
    "that",
    "this",
    "like",
    "prefer",
    "preferred",
    "favorite",
    "usually",
    "instead",
    "remember",
    "recall",
    "tell",
    "told",
    "said",
    "you",
}
EVIDENCE_FIELD = {
    "type": "string",
    "description": "Exact words from the latest user message that require recalling this information.",
}


def memory_tools(keys: list[str]) -> list[dict[str, object]]:
    available = ", ".join(keys) or "none"
    return [
        {
            "type": "function",
            "function": {
                "name": "search_memories",
                "description": "Recall a personal fact, preference, or older event needed for the current turn. Use profile_key for a matching stored field, or query for semantic search.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Topic for semantic search.",
                        },
                        "profile_key": {
                            "type": "string",
                            "description": f"Exact stored field to look up. Available fields: {available}.",
                        },
                        "evidence": EVIDENCE_FIELD,
                    },
                    "required": ["evidence"],
                },
            },
        }
    ]


def profile_candidate(store: MemoryStore, current: str) -> tuple[str, str] | None:
    if (
        "?" not in current
        or not PERSONAL.search(current)
        or not RECALL_CUES.search(current)
    ):
        return None
    terms = set(re.findall(r"[a-z]{3,}", current.casefold())) - GENERAL_WORDS
    matches = [
        (key, value)
        for key, value in store.profile_facts().items()
        if terms.intersection(re.findall(r"[a-z]{3,}", f"{key} {value}".casefold()))
    ]
    return matches[0] if len(matches) == 1 else None


def use_profile_fact(
    ollama: Ollama,
    messages: list[Message],
    call: ToolCall,
    key: str,
    value: str,
    *,
    show_memory: bool,
) -> str:
    if show_memory:
        print("Memory lookup: found", file=sys.stderr)
    result = json.dumps(
        {"profile_fact": {"key": key, "value": value}}, ensure_ascii=False
    )
    return continue_with_memory(ollama, messages, call, result, found=True)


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
    started = perf_counter()
    profile = profile_candidate(store, current)
    if profile is not None:
        matched_key, matched_value = profile
        matched_call = ToolCall(
            "search_memories", {"profile_key": matched_key, "evidence": current}
        )
        ollama.debug(
            "tool.requested",
            tool=matched_call.name,
            source="profile_match",
            detail={"arguments": matched_call.arguments},
        )
        ollama.debug(
            "memory.lookup",
            mode="profile",
            found=True,
            elapsed_ms=round((perf_counter() - started) * 1000, 1),
        )
        return use_profile_fact(
            ollama,
            messages,
            matched_call,
            matched_key,
            matched_value,
            show_memory=show_memory,
        ), True

    keys = store.profile_keys()
    reply = ollama.chat(
        messages,
        temperature=0,
        max_tokens=CHAT_OUTPUT_TOKENS,
        stop=("\n\n",),
        tools=memory_tools(keys),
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
        tool=call.name if call.name == "search_memories" else "unknown",
        source=source,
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
            return reply.text, False
        return ollama.chat(
            messages, temperature=0, max_tokens=CHAT_OUTPUT_TOKENS, stop=("\n\n",)
        ).text, False

    matches = []
    started = perf_counter()
    key = call.arguments.get("profile_key", query)
    if isinstance(key, str) and key in keys:
        value = store.profile_fact(key)
        ollama.debug(
            "memory.lookup",
            mode="profile",
            found=value is not None,
            elapsed_ms=round((perf_counter() - started) * 1000, 1),
        )
        if value is not None:
            return use_profile_fact(
                ollama, messages, call, key, value, show_memory=show_memory
            ), True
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
    return continue_with_memory(
        ollama, messages, call, result, found=memory is not None
    ), True


def continue_with_memory(
    ollama: Ollama, messages: list[Message], call: ToolCall, result: str, *, found: bool
) -> str:
    ollama.debug("tool.followup", tool=call.name, memory_included=found)
    return ollama.chat(
        messages,
        temperature=0,
        max_tokens=CHAT_OUTPUT_TOKENS,
        stop=("\n\n",),
        tool_result=(call, result),
    ).text
