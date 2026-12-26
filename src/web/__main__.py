from __future__ import annotations

import argparse
import sqlite3
import sys

import config
from ollama_client import Ollama, OllamaError
from web.topics import serve_topics


def main() -> int:
    argparse.ArgumentParser(description="Run the VIGREUX journal dashboard").parse_args()
    url = config.OLLAMA_URL
    if "://" not in url:
        url = f"http://{url}"
    ollama = Ollama(
        url,
        config.CHAT_MODEL,
        config.EMBEDDING_MODEL,
        timeout=180,
        generation_options=config.GENERATION_OPTIONS,
    )
    try:
        serve_topics(
            config.WEB_HOST, config.WEB_PORT, config.JOURNAL_DB, ollama, config.MIN_SCORE
        )
    except (OllamaError, OSError, sqlite3.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
