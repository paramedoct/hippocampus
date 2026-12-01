from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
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
    def __init__(
        self,
        *,
        terminal: bool,
        path: Path | None,
        context: bool,
        listener: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.terminal = terminal
        self.path = path
        self.context = context
        self.listener = listener
        self.session = uuid4().hex
        self.lock = Lock()
        self._reading_input = False
        self._pending_background: list[str] = []
        if path is not None:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.close(fd)

    def answer(self, reply: str, *, stream: TextIO | None = None) -> None:
        output = stream if stream is not None else sys.stdout
        with self.lock:
            label = terminal_style("Assistant:", "1;7", output)
            print(f"\n{label} {reply}\n", file=output, flush=True)

    def read_input(self) -> str:
        with self.lock:
            self._reading_input = True
        submitted = False
        try:
            text = input("› ")
            submitted = True
            return text
        finally:
            with self.lock:
                self._reading_input = False
                if self._pending_background:
                    prefix = "" if submitted and sys.stdin.isatty() else "\n"
                    print(
                        prefix + "\n".join(self._pending_background),
                        file=sys.stderr,
                        flush=True,
                    )
                    self._pending_background.clear()

    def background_line(self, text: str) -> None:
        with self.lock:
            self._write_terminal(text, background=True)

    def _write_terminal(self, text: str, *, background: bool) -> None:
        if background and self._reading_input:
            self._pending_background.append(text)
        else:
            print(text, file=sys.stderr, flush=True)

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
            if self.listener is not None:
                self.listener(record)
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
                line = f"{badge} {event} {summary}".rstrip()
                if self.context and detail is not None:
                    line += "\n" + "\n".join(
                        f"    | {part}"
                        for part in json.dumps(
                            detail, ensure_ascii=False, indent=2
                        ).splitlines()
                    )
                self._write_terminal(line, background=scope == "background")
            if self.path is not None:
                try:
                    with self.path.open("a", encoding="utf-8") as output:
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                except OSError as error:
                    self._write_terminal(
                        f"Debug log unavailable: {error}",
                        background=scope == "background",
                    )
                    self.path = None
