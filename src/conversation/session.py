from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum, auto
from time import perf_counter

from conversation.context import (
    DEFAULT_SYSTEM_PROMPT,
    RECENT_TURNS,
    recent_history,
    trim_session_history,
)
from memory import MemoryStore
from memory.recall.retrieval import respond_with_retrieval
from memory.recall.routing import RecallRouter
from memory.recall.selection import RecallSelector
from memory.recall.service import respond_with_memory
from memory.worker import MemoryWorker
from ollama_client import Message, Ollama


@dataclass(frozen=True)
class TurnInput:
    text: str
    min_score: float
    min_gap: float
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    spoken_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ConversationAction(Enum):
    RESET = auto()


@dataclass(frozen=True)
class ConsolidationRun:
    conversation_id: int


ReadInput = Callable[[], TurnInput | ConversationAction | ConsolidationRun | None]
ConversationRunner = Callable[
    [MemoryStore, Ollama, ReadInput, tuple[float, float]], None
]

def run_conversation(
    store: MemoryStore,
    ollama: Ollama,
    read_input: ReadInput,
    initial_settings: tuple[float, float],
    *,
    recall_router: RecallRouter | None = None,
    recall_selector: RecallSelector | None = None,
) -> None:
    ollama.debug(
        "session.start",
        memory="semantic",
        chat_model=ollama.chat_model,
        embedding_model=ollama.embedding_model,
        min_score=initial_settings[0],
        min_gap=initial_settings[1],
    )
    if ollama.trace is not None:
        ollama.debug("memory.inventory", records=store.memory_inventory())
    worker = MemoryWorker(
        store,
        replace(
            ollama,
            trace_scope="background",
            timeout=ollama.timeout if ollama.timeout is not None else 180,
            on_chat_chunk=None,
        ),
    )
    try:
        history = recent_history(store.load_recent_messages(RECENT_TURNS))
        ollama.debug(
            "context.restored", messages=len(history), detail={"history": history}
        )
        recalls: dict[int, list[Message]] = {}
        turn = 0
        while True:
            request = read_input()
            if request is None:
                return
            if isinstance(request, ConsolidationRun):
                worker.request(request.conversation_id)
                continue
            if request is ConversationAction.RESET:
                store.start_conversation()
                history.clear()
                recalls.clear()
                ollama.debug("context.reset")
                continue

            worker.idle.clear()
            # Apply committed batches on the conversation thread before recall.
            expired = {
                id(message)
                for key in worker.take_compacted_turns()
                for message in recalls.pop(key, [])
            }
            if expired:
                history = [message for message in history if id(message) not in expired]
            current = request.text
            previous_count = len(history)
            history = trim_session_history(history)
            turn += 1
            started = perf_counter()
            client = replace(ollama, trace_turn=turn)
            client.debug(
                "context.selected",
                messages=len(history),
                dropped_messages=previous_count - len(history),
                history_bytes=sum(
                    len(message["content"].encode()) for message in history
                ),
                detail={"history": history, "current": current},
            )
            # Both recall paths append new messages before the current exchange.
            context_start = len(history)
            if recall_router is None and recall_selector is None:
                client.debug("memory.recall", decision="search")
                answer = respond_with_retrieval(
                    client,
                    store,
                    history,
                    current,
                    min_score=request.min_score,
                    system_prompt=request.system_prompt,
                )
            else:
                answer, recalled = respond_with_memory(
                    client,
                    store,
                    history,
                    current,
                    request.min_score,
                    request.min_gap,
                    system_prompt=request.system_prompt,
                    router=recall_router,
                    selector=recall_selector,
                )
                if recalled:
                    answer = replace(answer, used_memory=True)
            recalled_messages = history[context_start:]
            queued_id = store.save_turn(
                current,
                answer.text,
                recalled_context=recalled_messages,
                recalled_ids=answer.recalled_ids,
                assistant_used_memory=answer.used_memory,
                spoken_at=request.spoken_at,
            )
            if recalled_messages:
                recalls[queued_id] = recalled_messages
            history.extend(
                (
                    {"role": "user", "content": current},
                    {"role": "assistant", "content": answer.text},
                )
            )
            worker.idle.set()
            client.debug(
                "turn.finished",
                elapsed_ms=round((perf_counter() - started) * 1000, 1),
                saved=True,
                eligible_for_next_context=True,
                output_limit_reached=answer.done_reason == "length",
                detail={"reply": answer.text},
            )
    finally:
        worker.close()
        ollama.debug("session.end")
