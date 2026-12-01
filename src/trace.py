from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import TextIO
from uuid import uuid4

EVENT_COLORS = {
    "context": "94",
    "memory": "33",
    "tool": "35",
    "model": "36",
    "background": "32",
    "session": "39",
    "turn": "39",
    "status": "39",
    "error": "31",
}


def terminal_style(text: str, style: str, stream: TextIO) -> str:
    if not stream.isatty() or "NO_COLOR" in os.environ or os.getenv("TERM") == "dumb":
        return text
    return f"\x1b[{style}m{text}\x1b[0m"


def event_category(event: str, scope: str) -> str:
    if event.endswith((".error", ".postponed")):
        return "error"
    if scope == "background" or event.startswith("episode."):
        return "background"
    family = event.split(".", maxsplit=1)[0]
    if family == "ollama":
        return "model"
    return family if family in EVENT_COLORS else "status"


class Trace:
    def __init__(self, *, terminal: bool, path: Path | None, context: bool) -> None:
        self.terminal = terminal
        self.path = path
        self.context = context
        self.session = uuid4().hex
        self.lock = Lock()
        if path is not None:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.close(fd)

    def answer(self, reply: str) -> None:
        with self.lock:
            label = terminal_style("Assistant:", "1;7", sys.stdout)
            print(f"\n{label} {reply}\n", flush=True)

    def emit(
        self,
        event: str,
        *,
        scope: str = "chat",
        turn: int | None = None,
        detail: dict[str, object] | None = None,
        **fields: object,
    ) -> None:
        record = {
            "at": datetime.now(timezone.utc).isoformat(),
            "session": self.session,
            "scope": scope,
            "turn": turn,
            "event": event,
            **fields,
        }
        if self.context and detail is not None:
            record["context"] = detail
        with self.lock:
            if self.terminal:
                category = event_category(event, scope)
                label = category.upper()
                if turn is not None:
                    label = f"{label} · {turn}"
                badge = terminal_style(
                    f"[{label}]", f"1;{EVENT_COLORS[category]}", sys.stderr
                )
                summary = " ".join(
                    f"{key}={json.dumps(value, ensure_ascii=False)}"
                    for key, value in fields.items()
                )
                print(
                    f"{badge} {event} {summary}".rstrip(),
                    file=sys.stderr,
                    flush=True,
                )
                if self.context and detail is not None:
                    print(
                        "\n".join(
                            f"    | {line}"
                            for line in json.dumps(
                                detail, ensure_ascii=False, indent=2
                            ).splitlines()
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
            if self.path is not None:
                try:
                    with self.path.open("a", encoding="utf-8") as output:
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                except OSError as error:
                    print(f"Debug log unavailable: {error}", file=sys.stderr)
                    self.path = None
