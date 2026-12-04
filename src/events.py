from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4


class Trace:
    def __init__(
        self,
        *,
        listener: Callable[[dict[str, object]], None],
        context: bool = False,
    ) -> None:
        self.listener = listener
        self.context = context
        self.session = uuid4().hex
        self.lock = Lock()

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
            self.listener(record)
