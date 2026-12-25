"""Read the local system journal in cursor order."""

from __future__ import annotations

import json
import re
import subprocess
from time import sleep, time

import config
from memory.topics import IGNORED_SOURCES, Entry, Topics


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
    source = (
        row.get("_SYSTEMD_UNIT")
        or row.get("SYSLOG_IDENTIFIER")
        or row.get("_TRANSPORT")
    )
    message = row.get("MESSAGE")
    return Entry(
        cursor,
        int(row["__REALTIME_TIMESTAMP"]),
        str(row["_BOOT_ID"]),
        str(source or "system")[:128],
        redact(message) if isinstance(message, str) else "[binary or unavailable]",
    )


def collect(store: Topics) -> None:
    cursor = store.cursor()
    command = [
        "/usr/bin/journalctl",
        "--system",
        "--no-pager",
        "--output=json",
        "--output-fields=_SYSTEMD_UNIT,SYSLOG_IDENTIFIER,_TRANSPORT,MESSAGE",
        "--cursor=" + cursor if cursor else "--since=1 hour ago",
    ]
    batch: list[Entry] = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        try:
            for index, line in enumerate(process.stdout):
                item = entry(line)
                if item.source in IGNORED_SOURCES:
                    continue
                if index == 0 and cursor:
                    if item.cursor == cursor:
                        continue
                    print(
                        "Journal cursor unavailable; possible gap in coverage",
                        flush=True,
                    )
                batch.append(item)
                if len(batch) == 256:
                    store.enqueue(batch)
                    batch.clear()
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise OSError("Unable to read the system journal")
    store.enqueue(batch)


def main() -> None:
    store = Topics(config.JOURNAL_DB, config.EMBEDDING_MODEL)
    while True:
        try:
            collect(store)
            with store.connect() as db:
                db.execute("UPDATE progress SET checked=?", (int(time()),))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Journal collection failed: {type(error).__name__}", flush=True)
        sleep(30)


if __name__ == "__main__":
    main()
