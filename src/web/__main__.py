from __future__ import annotations

import sqlite3
import sys

import config
from ollama_client import Ollama, OllamaError
from web.server import serve
from web.session import recall_settings


def main() -> int:
    url = config.OLLAMA_URL
    if "://" not in url:
        url = f"http://{url}"
    ollama = Ollama(
        url,
        config.CHAT_MODEL,
        config.EMBEDDING_MODEL,
        generation_options=config.GENERATION_OPTIONS,
    )
    try:
        settings = recall_settings(
            {"min_score": config.MIN_SCORE, "min_gap": config.MIN_GAP}
        )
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
