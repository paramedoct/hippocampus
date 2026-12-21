import sqlite3
from datetime import datetime

from conversation.context import build_messages
from memory.recall.search import recall
from memory.store import MemoryStore
from ollama_client import Message, Ollama, OllamaError, Reply

MEMORY_CONTEXT_BYTES = 3000

_RECALL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "recall",
        "description": "이전 대화에서 나눈 이야기가 필요할 때 기억을 찾는다.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "떠올릴 경험의 핵심 검색어"}
            },
            "required": ["query"],
        },
    },
}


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
    response = ollama.chat(messages, temperature=0, tools=[_RECALL])
    call = response.tool_call
    if call is None:
        ollama.debug("memory.recall", decision="skipped")
        return response
    query = call.arguments.get("query")
    if call.name != "recall" or not isinstance(query, str) or not query.strip():
        ollama.debug("memory.recall", decision="invalid")
        return ollama.chat(messages, temperature=0)
    ollama.debug("memory.recall", decision="called", detail={"query": query})
    ollama.debug("tool.requested", tool=call.name, source="model")
    try:
        today = datetime.now(store.zone).date()
        prefix = f"오늘 {today.isoformat()}\n"
        found = recall(
            store, ollama, query, min_score, MEMORY_CONTEXT_BYTES - len(prefix.encode())
        )
        result = prefix + found if found else "관련 기억을 찾지 못했습니다."
    except (sqlite3.Error, OllamaError):
        ollama.debug("memory.search", status="error", decision="error")
        result = "기억을 검색할 수 없습니다."
    size = sum(len(m["content"].encode()) for m in messages) + len(result.encode())
    return ollama.chat(
        messages,
        temperature=0,
        tool_result=(call, result),
        context_tokens=max(4096, size + 1024),
    )
