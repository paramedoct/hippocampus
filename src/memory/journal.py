"""Read the local system journal in cursor order."""

from __future__ import annotations

import json
import re
import subprocess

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


def read(cursor: str | None, limit: int = BATCH_SIZE) -> list[Entry]:
    if limit < 1:
        raise ValueError("Journal read limit must be positive")
    command = [
        "/usr/bin/journalctl",
        "--system",
        "--no-pager",
        "--output=json",
        "--output-fields=SYSLOG_IDENTIFIER,_COMM,MESSAGE",
        "--cursor=" + cursor if cursor else "--since=1 hour ago",
    ]
    batch: list[Entry] = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        try:
            first = True
            for line in process.stdout:
                item = entry(line)
                if item.source in IGNORED_SOURCES:
                    continue
                if first and cursor:
                    first = False
                    if item.cursor == cursor:
                        continue
                    print(
                        "Journal cursor unavailable; possible gap in coverage",
                        flush=True,
                    )
                elif first:
                    first = False
                batch.append(item)
                if len(batch) == limit:
                    process.kill()
                    process.wait()
                    return batch
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise OSError("Unable to read the system journal")
    return batch


def pending_count(cursor: str | None) -> int:
    """Count non-ignored journal entries after a cursor."""
    command = [
        "/usr/bin/journalctl",
        "--system",
        "--no-pager",
        "--output=json",
        "--output-fields=SYSLOG_IDENTIFIER,_COMM,MESSAGE",
        "--cursor=" + cursor if cursor else "--since=1 hour ago",
    ]
    count = 0
    first = True
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        for line in process.stdout:
            item = entry(line)
            if item.source in IGNORED_SOURCES:
                continue
            if first and cursor:
                first = False
                if item.cursor == cursor:
                    continue
            elif first:
                first = False
            count += 1
        if process.wait():
            raise OSError("Unable to count the system journal")
    return count
