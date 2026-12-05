from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, auto
from time import perf_counter

from conversation.context import RECENT_TURNS, recent_history, trim_session_history
from memory import MemoryStore
from memory.episodes.classifier import EpisodeClassifier
from memory.episodes.worker import MemoryWorker
from memory.recall.routing import RecallRouter
from memory.recall.selection import RecallSelector
from memory.recall.service import respond_with_memory
from ollama_client import Ollama


@dataclass(frozen=True)
class TurnInput:
    text: str
    min_score: float
    min_gap: float


class ConversationAction(Enum):
    RESET = auto()


ReadInput = Callable[[], TurnInput | ConversationAction | None]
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
    episode_classifier: EpisodeClassifier | None = None,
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
    memory_think = os.getenv("HIPPOCAMPUS_MEMORY_THINK") == "1"
    worker = MemoryWorker(
        store,
        replace(
            ollama,
            trace_scope="background",
            on_chat_chunk=None,
            think=memory_think,
            timeout=max(ollama.timeout, 600.0) if memory_think else ollama.timeout,
        ),
        classifier=episode_classifier,
    )
    try:
        history = recent_history(store.load_recent_messages(RECENT_TURNS))
        ollama.debug(
            "context.restored", messages=len(history), detail={"history": history}
        )
        turn = 0
        while True:
            worker.resume()
            request = read_input()
            worker.idle.clear()
            if request is None:
                return
            if request is ConversationAction.RESET:
                store.start_conversation()
                history.clear()
                ollama.debug("context.reset")
                continue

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
            answer, recalled = respond_with_memory(
                client,
                store,
                history,
                current,
                request.min_score,
                request.min_gap,
                router=recall_router,
                selector=recall_selector,
            )
            store.save_turn(current, answer.text, recalled=recalled)
            if not recalled:
                history.extend(
                    (
                        {"role": "user", "content": current},
                        {"role": "assistant", "content": answer.text},
                    )
                )
            client.debug(
                "turn.finished",
                elapsed_ms=round((perf_counter() - started) * 1000, 1),
                saved=True,
                eligible_for_next_context=not recalled,
                output_limit_reached=answer.done_reason == "length",
                detail={"reply": answer.text},
            )
    finally:
        worker.close()
        ollama.debug("session.end")
