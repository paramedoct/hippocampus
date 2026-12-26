"""Read the local system journal in cursor order."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Generator
from contextlib import closing
from itertools import islice
from typing import Literal

from memory.topics import BATCH_SIZE, IGNORED_SOURCES, Entry


def redact(message: str) -> str:
    message = re.sub(r"(?i)https?://\S+", "[url]", message)
    message = re.sub(
        r"""(?ix)(?:authorization|cookie|password|passwd|secret|token|api[_-]?key|bearer|private[ _]key|command\s*=)""",
        "[sensitive]",
        message,
        count=1,
    )
    return message.split("[sensitive]", 1)[0][:512].strip()


def entry(line: bytes) -> Entry:
    row = json.loads(line)
    cursor = row["__CURSOR"]
    if not isinstance(cursor, str) or not cursor:
        raise ValueError("Missing journal cursor")
    source = row.get("SYSLOG_IDENTIFIER") or row.get("_COMM")
    message = row.get("MESSAGE")
    return Entry(
        cursor,
        int(row["__REALTIME_TIMESTAMP"]),
        str(row["_BOOT_ID"]),
        str(source or "system")[:128],
        redact(message) if isinstance(message, str) else "[binary or unavailable]",
    )


def _journal_entries(
    cursor: str | None, operation: Literal["read", "count"]
) -> Generator[Entry, None, None]:
    command = [
        "/usr/bin/journalctl",
        "--system",
        "--no-pager",
        "--output=json",
        "--output-fields=SYSLOG_IDENTIFIER,_COMM,MESSAGE",
        "--cursor=" + cursor if cursor else "--since=1 hour ago",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                item = entry(line)
                if item.source in IGNORED_SOURCES:
                    continue
                if cursor:
                    # journalctl includes the starting record when it still exists.
                    matched = item.cursor == cursor
                    cursor = None
                    if matched:
                        continue
                    if operation == "read":
                        print(
                            "Journal cursor unavailable; possible gap in coverage",
                            flush=True,
                        )
                yield item
        except BaseException:
            # Closing a bounded read also stops journalctl before exiting its context.
            process.kill()
            raise
        if process.wait():
            raise OSError(f"Unable to {operation} the system journal")


def read(cursor: str | None, limit: int = BATCH_SIZE) -> list[Entry]:
    if limit < 1:
        raise ValueError("Journal read limit must be positive")
    with closing(_journal_entries(cursor, "read")) as entries:
        return list(islice(entries, limit))


def pending_count(cursor: str | None) -> int:
    """Count non-ignored journal entries after a cursor."""
    return sum(1 for _ in _journal_entries(cursor, "count"))
