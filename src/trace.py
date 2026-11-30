from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4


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
                label = f"turn {turn}" if turn is not None else scope
                summary = " ".join(
                    f"{key}={json.dumps(value, ensure_ascii=False)}"
                    for key, value in fields.items()
                )
                print(
                    f"[debug {label}] {event} {summary}".rstrip(),
                    file=sys.stderr,
                    flush=True,
                )
                if self.context and detail is not None:
                    print(
                        json.dumps(detail, ensure_ascii=False, indent=2),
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
