from __future__ import annotations

import argparse
import json
import sqlite3
import sys

import config
from ollama_client import Ollama, OllamaError
from web.server import serve
from web.session import recall_settings
from web.topics import serve_topics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--conversation", action="store_true", help="Run the previous chat workspace"
    )
    args = parser.parse_args()
    url = config.OLLAMA_URL
    if "://" not in url:
        url = f"http://{url}"
    ollama = Ollama(
        url,
        config.CHAT_MODEL,
        config.EMBEDDING_MODEL,
        timeout=None if args.conversation else 180,
        generation_options=config.GENERATION_OPTIONS,
    )
    try:
        settings = recall_settings(
            {"min_score": config.MIN_SCORE, "min_gap": config.MIN_GAP}
        )
        if not args.conversation:
            saved = config.MEMORY_DB.with_suffix(
                config.MEMORY_DB.suffix + ".recall.json"
            )
            minimum = (
                recall_settings(json.loads(saved.read_text()))[0]
                if saved.exists()
                else settings[0]
            )
            serve_topics(
                config.WEB_HOST, config.WEB_PORT, config.JOURNAL_DB, ollama, minimum
            )
            return 0
        serve(
            config.WEB_HOST,
            config.WEB_PORT,
            config.MEMORY_DB,
            ollama,
            settings=settings,
        )
    except (OllamaError, OSError, sqlite3.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
