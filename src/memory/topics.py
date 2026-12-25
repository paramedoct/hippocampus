"""Incremental journal topics. One writer assigns entries in journal order."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from memory.compaction import compact_journal
from memory.store import MemoryStore
from ollama_client import Ollama, OllamaError


@dataclass(frozen=True)
class Entry:
    cursor: str
    timestamp: int
    boot: str
    source: str
    message: str


BATCH_SIZE = 32
IGNORED_SOURCES = frozenset(
    {"ollama.service", "hippocampus.service", "hippocampus-journal.service"}
)


class Topics:
    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS progress (
                    id INTEGER PRIMARY KEY CHECK(id=1), cursor TEXT, checked INTEGER, model TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS topics (
                    id INTEGER PRIMARY KEY, vector_sum TEXT NOT NULL,
                    count INTEGER NOT NULL, updated INTEGER NOT NULL,
                    title TEXT DEFAULT '', summary TEXT DEFAULT '',
                    summarized INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY, cursor TEXT UNIQUE NOT NULL,
                    timestamp INTEGER NOT NULL, boot TEXT NOT NULL,
                    source TEXT NOT NULL, message TEXT NOT NULL,
                    topic INTEGER REFERENCES topics(id), score REAL, threshold REAL, vector BLOB
                );
                CREATE INDEX IF NOT EXISTS topic_entries ON entries(topic, id);
            """)
            db.execute(
                "INSERT OR IGNORE INTO progress(id, model) VALUES(1, ?)", (model,)
            )
            if db.execute("SELECT model FROM progress").fetchone()[0] != model:
                raise ValueError("Journal vectors require the original embedding model")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def cursor(self) -> str | None:
        with self.connect() as db:
            return db.execute("SELECT cursor FROM progress").fetchone()[0]

    def enqueue(self, entries: Sequence[Entry]) -> None:
        if not entries:
            return
        with self.connect() as db:
            db.executemany(
                """INSERT INTO entries(cursor,timestamp,boot,source,message)
                   VALUES(?,?,?,?,?) ON CONFLICT(cursor) DO NOTHING""",
                [(e.cursor, e.timestamp, e.boot, e.source, e.message) for e in entries],
            )
            db.execute("UPDATE progress SET cursor=?", (entries[-1].cursor,))

    def prune_sources(self, sources: Sequence[str] = IGNORED_SOURCES) -> int:
        """Remove self-generated logs and rebuild topic assignments once."""
        values = tuple(dict.fromkeys(sources))
        if not values:
            return 0
        placeholders = ",".join("?" for _ in values)
        with self.connect() as db:
            removed = db.execute(
                f"DELETE FROM entries WHERE source IN ({placeholders})", values
            ).rowcount
            if not removed:
                return 0
            db.execute("DELETE FROM topics")
            db.execute(
                """UPDATE entries SET topic=NULL,score=NULL,threshold=NULL,vector=NULL"""
            )
        return removed

    @staticmethod
    def _title(db: sqlite3.Connection, topic: int) -> str:
        first = db.execute(
            "SELECT timestamp FROM entries WHERE topic=? ORDER BY id LIMIT 1", (topic,)
        ).fetchone()
        sources = [
            row[0]
            for row in db.execute(
                """SELECT DISTINCT source FROM entries
                   WHERE topic=? ORDER BY source LIMIT 4""",
                (topic,),
            )
        ]
        if first is None or not sources:
            return f"Topic #{topic}"
        day = datetime.fromtimestamp(first[0] / 1e6, timezone.utc).date().isoformat()
        return f"{day} · {', '.join(sources)}"

    def refresh_titles(self) -> None:
        with self.connect() as db:
            for row in db.execute("SELECT id FROM topics"):
                db.execute(
                    "UPDATE topics SET title=? WHERE id=?",
                    (self._title(db, row[0]), row[0]),
                )

    def assign(self, client: Ollama, threshold: float) -> int:
        if client.embedding_model != self.model or not -1 <= threshold <= 1:
            raise ValueError("Invalid model or threshold")
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM entries WHERE topic IS NULL ORDER BY id LIMIT ?",
                (BATCH_SIZE,),
            ).fetchall()
            if not rows:
                return 0
            texts = [
                MemoryStore._document_input(
                    self.model, f"{r['source']}: {r['message']}"
                )
                for r in rows
            ]
            vectors = client.embed_many(texts)
            if len(vectors) != len(rows):
                raise OllamaError("Missing journal embeddings")
            db.execute("BEGIN IMMEDIATE")
            sums = {
                row["id"]: json.loads(row["vector_sum"])
                for row in db.execute("SELECT id, vector_sum FROM topics ORDER BY id")
            }
            for row, vector in zip(rows, vectors, strict=True):
                if (
                    db.execute(
                        "SELECT topic FROM entries WHERE id=?", (row["id"],)
                    ).fetchone()[0]
                    is not None
                ):
                    continue
                best = None
                score = None
                for key, values in sums.items():
                    norm = math.hypot(*values)
                    if not norm:
                        continue
                    dot = math.fsum(a * b for a, b in zip(values, vector, strict=True))
                    similarity = max(-1.0, min(1.0, dot / norm))
                    if score is None or similarity > score:
                        best, score = key, similarity
                if best is None or score is None or score < threshold:
                    best = db.execute(
                        "INSERT INTO topics(vector_sum,count,updated) VALUES(?,1,?)",
                        (json.dumps(vector), row["timestamp"]),
                    ).lastrowid
                    assert best is not None
                    sums[best] = list(vector)
                else:
                    values = sums[best]
                    for i, value in enumerate(vector):
                        values[i] += value
                    db.execute(
                        """UPDATE topics SET vector_sum=?, count=count+1,
                           updated=max(updated,?) WHERE id=?""",
                        (json.dumps(values), row["timestamp"], best),
                    )
                db.execute(
                    "UPDATE entries SET topic=?,score=?,threshold=?,vector=? WHERE id=?",
                    (
                        best,
                        score,
                        threshold,
                        struct.pack(f"<{len(vector)}f", *vector),
                        row["id"],
                    ),
                )
            return len(rows)

    def summarize(self, client: Ollama) -> bool:
        """Advance one topic by a bounded chunk, retaining all original entries."""
        with self.connect() as db:
            topic = db.execute(
                """SELECT t.id,t.summary,t.summarized FROM topics t
                   JOIN entries e ON e.topic=t.id AND e.id>t.summarized
                   ORDER BY e.id LIMIT 1"""
            ).fetchone()
            if topic is None:
                return False
            observations = []
            for row in db.execute(
                """SELECT id,timestamp,source,message FROM entries
                   WHERE topic=? AND id>? ORDER BY id LIMIT 32""",
                (topic["id"], topic["summarized"]),
            ):
                observations.append(
                    {
                        "time": datetime.fromtimestamp(
                            row["timestamp"] / 1e6, timezone.utc
                        ).isoformat(),
                        "source": row["source"],
                        "message": row["message"],
                    }
                )
                through = row["id"]
                if sum(len(str(item).encode()) for item in observations) >= 3000:
                    break
        summary = compact_journal(client, topic["summary"], observations)
        with self.connect() as db:
            db.execute(
                """UPDATE topics SET title=?,summary=?,summarized=?
                   WHERE id=? AND summarized=?""",
                (
                    self._title(db, topic["id"]),
                    summary,
                    through,
                    topic["id"],
                    topic["summarized"],
                ),
            )
        return True
