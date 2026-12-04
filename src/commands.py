from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from ollama_client import Ollama, OllamaError
from web.server import serve


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hippocampus", description="Serve the Hippocampus web interface"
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
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind IPv4 address (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="Local HTTP port (default: 8765)"
    )
    parser.add_argument(
        "--min-score", type=float, default=0.55, help="Minimum cosine similarity"
    )
    parser.add_argument(
        "--min-gap", type=float, default=0.04, help="Minimum lead over the next match"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    url = args.url if "://" in args.url else f"http://{args.url}"
    ollama = Ollama(url, args.chat_model, args.embedding_model, args.timeout)
    try:
        if not -1 <= args.min_score <= 1 or not 0 <= args.min_gap <= 2:
            raise ValueError("Use a score from -1 to 1 and a gap from 0 to 2")
        serve(args, ollama)
    except (OllamaError, OSError, sqlite3.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
