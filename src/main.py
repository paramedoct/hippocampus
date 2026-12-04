from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .chat import (
    MAX_MESSAGE_BYTES,
    RECENT_TURNS,
    build_messages,
    recent_history,
    trim_session_history,
    unresolved_topic,
)
from .evaluation import run_evaluation
from .memory import MemoryStore
from .memory.episodes.classifier import EpisodeClassifier
from .memory.episodes.worker import MemoryWorker
from .memory.recall.routing import RecallRouter
from .memory.recall.selection import RecallSelector
from .memory.recall.service import respond_with_memory
from .memory_test import run_memory_tests
from .ollama import Ollama, OllamaError, Reply
from .trace import Trace


def add_search_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-score", type=float, default=0.55, help="Minimum cosine similarity"
    )
    parser.add_argument(
        "--min-gap", type=float, default=0.04, help="Minimum lead over the next match"
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local long-term memory experiments"
    )
    parser.add_argument(
        "--url", default=os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    )
    parser.add_argument("--chat-model", default="lfm3:1.7b")
    parser.add_argument(
        "--embedding-model", default="hf.co/LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0"
    )
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--db", type=Path, default=Path(".hippocampus/memory.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    remember = commands.add_parser("remember", help="Store a selected past utterance")
    remember.add_argument("text")
    remember.add_argument("--speaker", choices=("user", "assistant"), default="user")
    remember.add_argument("--at", help="ISO 8601 timestamp with offset (default: now)")
    chat = commands.add_parser("chat", help="Start a new interactive session")
    chat.add_argument(
        "--memory",
        choices=("none", "semantic"),
        default="semantic",
        help="Save and resume chats locally, or use none for a temporary conversation",
    )
    add_search_options(chat)
    chat.add_argument("--show-memory", action="store_true")
    chat.add_argument(
        "--debug", action="store_true", help="Show turn diagnostics alongside replies"
    )
    chat.add_argument(
        "--debug-context",
        action="store_true",
        help="Include raw conversation and model requests in diagnostics",
    )
    chat.add_argument(
        "--trace-file", type=Path, help="Append diagnostic events to a JSONL file"
    )
    web = commands.add_parser("web", help="Open the local chat and memory inspector")
    web.add_argument(
        "--host", default="127.0.0.1", help="Bind IPv4 address (default: 127.0.0.1)"
    )
    web.add_argument(
        "--port", type=int, default=8765, help="Local HTTP port (default: 8765)"
    )
    add_search_options(web)
    web.set_defaults(memory="semantic", show_memory=False)
    evaluate = commands.add_parser(
        "evaluate",
        help="Compare memory conditions on the included English cases (JSONL)",
    )
    add_search_options(evaluate)
    evaluate.add_argument(
        "--case", help="Run only the named case; omit to run the entire suite"
    )
    memory_test = commands.add_parser(
        "memory-test", help="Run randomized chat and restart memory trials (JSONL)"
    )
    memory_test.add_argument("--runs", type=int, default=1)
    memory_test.add_argument(
        "--seed", type=int, help="Reproduce the randomized case order"
    )
    memory_test.add_argument(
        "--debug-context",
        action="store_true",
        help="Show raw model requests and replies",
    )
    add_search_options(memory_test)
    return parser.parse_args(argv)


def run_chat(
    args: argparse.Namespace,
    ollama: Ollama,
    *,
    console: Trace | None = None,
    read_input: Callable[[], str] | None = None,
    recall_router: RecallRouter | None = None,
    recall_selector: RecallSelector | None = None,
    episode_classifier: EpisodeClassifier | None = None,
) -> None:
    if console is None:
        console = Trace(
            terminal=args.debug or args.debug_context,
            path=args.trace_file,
            context=args.debug_context,
        )
    if console.terminal or console.path is not None or console.listener is not None:
        ollama = replace(ollama, trace=console)
    store = MemoryStore(args.db) if args.memory == "semantic" else None
    ollama.debug(
        "session.start",
        memory=args.memory,
        chat_model=ollama.chat_model,
        embedding_model=ollama.embedding_model,
        min_score=args.min_score,
        min_gap=args.min_gap,
    )
    if store is not None and ollama.trace is not None:
        ollama.debug("memory.inventory", records=store.memory_inventory())
    worker = (
        MemoryWorker(
            store,
            replace(ollama, trace_scope="background", on_chat_chunk=None),
            console=console,
            show_memory=args.show_memory,
            classifier=episode_classifier,
        )
        if store
        else None
    )
    try:
        chat_loop(
            args,
            ollama,
            store,
            worker,
            console,
            read_input=read_input,
            recall_router=recall_router,
            recall_selector=recall_selector,
        )
    finally:
        if worker is not None:
            worker.close()
        ollama.debug("session.end")


def chat_loop(
    args: argparse.Namespace,
    ollama: Ollama,
    store: MemoryStore | None,
    worker: MemoryWorker | None,
    console: Trace,
    *,
    read_input: Callable[[], str] | None = None,
    recall_router: RecallRouter | None = None,
    recall_selector: RecallSelector | None = None,
) -> None:
    history = recent_history(store.load_recent_messages(RECENT_TURNS)) if store else []
    ollama.debug("context.restored", messages=len(history), detail={"history": history})
    turn = 0
    get_input = read_input or console.read_input
    while True:
        if worker is not None:
            worker.resume()
        try:
            current = get_input().strip()
        except EOFError:
            return
        if worker is not None:
            worker.idle.clear()
        if current == "/quit":
            return
        if current == "/new":
            if store is not None:
                store.start_conversation()
            history.clear()
            ollama.debug("context.reset")
            continue
        if not current:
            continue
        if len(current.encode()) > MAX_MESSAGE_BYTES:
            print(
                f"Use up to {MAX_MESSAGE_BYTES} UTF-8 bytes per message",
                file=sys.stderr,
            )
            continue
        previous_count = len(history)
        history = trim_session_history(history)
        turn += 1
        started = perf_counter()
        client = (
            replace(ollama, trace_turn=turn) if ollama.trace is not None else ollama
        )
        client.debug(
            "context.selected",
            messages=len(history),
            dropped_messages=previous_count - len(history),
            history_bytes=sum(len(message["content"].encode()) for message in history),
            detail={"history": history, "current": current},
        )
        if store is not None:
            answer, recalled = respond_with_memory(
                client,
                store,
                history,
                current,
                args.min_score,
                args.min_gap,
                show_memory=args.show_memory,
                router=recall_router,
                selector=recall_selector,
            )
            store.save_turn(current, answer.text, recalled=recalled)
        else:
            client.debug("memory.disabled")
            recalled = False
            clarification = unresolved_topic(history, current)
            if clarification:
                client.debug("response.clarification", source="local_rule")
                answer = Reply(clarification, None)
            else:
                answer = client.chat(
                    build_messages(history, current, None), temperature=0.7
                )
        reply = answer.text
        if not recalled:
            history.extend(
                (
                    {"role": "user", "content": current},
                    {"role": "assistant", "content": reply},
                )
            )
        displayed_reply = (
            f"{reply}\n\n[Output limit reached]"
            if answer.done_reason == "length"
            else reply
        )
        if read_input is None:
            if console.terminal:
                console.answer(displayed_reply)
            else:
                print(f"Assistant: {displayed_reply}", flush=True)
        client.debug(
            "turn.finished",
            elapsed_ms=round((perf_counter() - started) * 1000, 1),
            saved=store is not None,
            eligible_for_next_context=not recalled,
            output_limit_reached=answer.done_reason == "length",
            detail={"reply": reply},
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    url = args.url if "://" in args.url else f"http://{args.url}"
    ollama = Ollama(url, args.chat_model, args.embedding_model, args.timeout)
    try:
        if args.command in ("chat", "evaluate", "memory-test", "web") and (
            not -1 <= args.min_score <= 1 or not 0 <= args.min_gap <= 2
        ):
            raise ValueError("Use a score from -1 to 1 and a gap from 0 to 2")
        if args.command == "remember":
            at = (
                datetime.fromisoformat(args.at.replace("Z", "+00:00"))
                if args.at
                else datetime.now(timezone.utc)
            )
            if at.utcoffset() is None:
                raise ValueError("--at must include a time-zone offset")
            memory = MemoryStore(args.db).remember(
                ollama, args.speaker, at.isoformat(), args.text
            )
            print(f"Saved memory {memory.id}")
        elif args.command == "evaluate":
            run_evaluation(ollama, args.case, args.min_score, args.min_gap)
        elif args.command == "memory-test":
            return run_memory_tests(
                ollama,
                args.runs,
                args.seed,
                args.min_score,
                args.min_gap,
                debug_context=args.debug_context,
            )
        elif args.command == "web":
            from .web.server import serve

            serve(args, ollama, run_chat)
        else:
            run_chat(args, ollama)
    except (OllamaError, OSError, sqlite3.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
