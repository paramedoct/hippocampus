from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from .chat import (
    MAX_MESSAGE_BYTES,
    RECENT_TURNS,
    build_messages,
    recent_history,
    unresolved_topic,
)
from .episodes import MemoryWorker
from .evaluation import run_evaluation
from .memory import MemoryStore
from .ollama import Ollama, OllamaError
from .recall import respond_with_memory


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
    evaluate = commands.add_parser(
        "evaluate",
        help="Compare memory conditions on the included English cases (JSONL)",
    )
    add_search_options(evaluate)
    evaluate.add_argument(
        "--case", help="Run only the named case; omit to run the entire suite"
    )
    return parser.parse_args(argv)


def run_chat(args: argparse.Namespace, ollama: Ollama) -> None:
    store = MemoryStore(args.db) if args.memory == "semantic" else None
    worker = (
        MemoryWorker(store, ollama, show_memory=args.show_memory) if store else None
    )
    try:
        chat_loop(args, ollama, store, worker)
    finally:
        if worker is not None:
            worker.close()


def chat_loop(
    args: argparse.Namespace,
    ollama: Ollama,
    store: MemoryStore | None,
    worker: MemoryWorker | None,
) -> None:
    history = store.load_recent_messages(RECENT_TURNS) if store else []
    while True:
        if worker is not None:
            worker.resume()
        try:
            current = input("You: ").strip()
        except EOFError:
            return
        if worker is not None:
            worker.idle.clear()
        if current == "/quit":
            return
        if not current:
            continue
        if len(current.encode()) > MAX_MESSAGE_BYTES:
            print(
                f"Use up to {MAX_MESSAGE_BYTES} UTF-8 bytes per message",
                file=sys.stderr,
            )
            continue
        recent = recent_history(history)
        if store is not None:
            reply, recalled = respond_with_memory(
                ollama,
                store,
                recent,
                current,
                args.min_score,
                args.min_gap,
                show_memory=args.show_memory,
            )
            store.save_turn(current, reply, recalled=recalled)
            history = store.load_recent_messages(RECENT_TURNS)
        else:
            reply = (
                unresolved_topic(recent, current)
                or ollama.chat(
                    build_messages(recent, current, None), temperature=0.7
                ).text
            )
            history = [
                *recent,
                {"role": "user", "content": current},
                {"role": "assistant", "content": reply},
            ]
        print(f"Assistant: {reply}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    url = args.url if "://" in args.url else f"http://{args.url}"
    ollama = Ollama(url, args.chat_model, args.embedding_model, args.timeout)
    try:
        if args.command in ("chat", "evaluate") and (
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
