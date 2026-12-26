"""Incremental journal topics. One writer assigns entries in journal order."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, time

from memory.compaction import compact_journal, sanitize_journal_summary
from ollama_client import Ollama, OllamaError


@dataclass(frozen=True)
class Entry:
    cursor: str
    timestamp: int
    boot: str
    source: str
    message: str


# Keep journal batches below the model context budget while avoiding excessive
# one-topic compaction calls for a large backlog.
BATCH_SIZE = 128
IGNORED_SOURCES = frozenset({"ollama"})


def _document_input(model: str, text: str) -> str:
    if model.split(":", 1)[0] == "embeddinggemma":
        return f"title: none | text: {text}"
    if "lfm2.5-embedding-350m" in model.casefold():
        return f"document: {text}"
    return text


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
                CREATE TABLE IF NOT EXISTS compactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                    at INTEGER NOT NULL, duration_ms REAL NOT NULL,
                    input_count INTEGER NOT NULL, summary TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY, cursor TEXT UNIQUE NOT NULL,
                    timestamp INTEGER NOT NULL, boot TEXT NOT NULL,
                    source TEXT NOT NULL, message TEXT NOT NULL,
                    topic INTEGER REFERENCES topics(id), score REAL, threshold REAL, vector BLOB
                );
                CREATE INDEX IF NOT EXISTS topic_entries ON entries(topic, id);
            """)
            if "compaction_id" not in {
                row["name"] for row in db.execute("PRAGMA table_info(entries)")
            }:
                db.execute(
                    "ALTER TABLE entries ADD COLUMN compaction_id INTEGER REFERENCES compactions(id)"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS compaction_entries ON entries(compaction_id, id)"
            )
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
            cursor: str | None = db.execute("SELECT cursor FROM progress").fetchone()[0]
            return cursor

    def mark_checked(self) -> None:
        with self.connect() as db:
            db.execute("UPDATE progress SET checked=?", (int(time()),))

    def migrate_legacy(self, client: Ollama, threshold: float) -> int:
        """Finish only the outstanding work from the staged pipeline."""
        with self.connect() as db:
            count: int = db.execute(
                """SELECT (SELECT count(*) FROM entries WHERE topic IS NULL)
                          + (SELECT count(*) FROM topics t JOIN entries e
                             ON e.topic=t.id AND e.id>t.summarized)"""
            ).fetchone()[0]
        if not count:
            return 0
        while self.assign(client, threshold):
            pass
        while self.summarize(client):
            pass
        return count

    @staticmethod
    def _record_compaction(
        db: sqlite3.Connection,
        topic_id: int,
        entry_ids: list[int],
        summary: str,
        duration_ms: float,
    ) -> None:
        compaction_id = db.execute(
            """INSERT INTO compactions(topic_id,at,duration_ms,input_count,summary)
               VALUES(?,?,?,?,?)""",
            (topic_id, int(time()), duration_ms, len(entry_ids), summary),
        ).lastrowid
        db.execute(
            """UPDATE entries SET compaction_id=?
               WHERE topic=? AND id BETWEEN ? AND ?""",
            (compaction_id, topic_id, entry_ids[0], entry_ids[-1]),
        )

    @staticmethod
    def _merge_summary(left: str, right: str) -> str:
        parts = [
            value
            for value in (
                sanitize_journal_summary(left),
                sanitize_journal_summary(right),
            )
            if value
        ]
        return " ".join(parts)[:1200]

    def _merge_similar_topics(
        self, db: sqlite3.Connection, threshold: float
    ) -> int:
        merged = 0
        while True:
            rows = db.execute(
                """SELECT id,vector_sum,count,updated,title,summary,summarized
                   FROM topics ORDER BY id"""
            ).fetchall()
            pair: tuple[sqlite3.Row, sqlite3.Row] | None = None
            for index, left in enumerate(rows):
                left_vector = json.loads(left["vector_sum"])
                left_norm = math.hypot(*left_vector)
                if not left_norm:
                    continue
                for right in rows[index + 1 :]:
                    right_vector = json.loads(right["vector_sum"])
                    right_norm = math.hypot(*right_vector)
                    if not right_norm:
                        continue
                    score = math.fsum(
                        a * b
                        for a, b in zip(left_vector, right_vector, strict=True)
                    ) / (left_norm * right_norm)
                    if score >= threshold:
                        pair = left, right
                        break
                if pair is not None:
                    break
            if pair is None:
                return merged

            winner, loser = pair
            winner_vector = json.loads(winner["vector_sum"])
            loser_vector = json.loads(loser["vector_sum"])
            merged_vector = [
                left + right
                for left, right in zip(winner_vector, loser_vector, strict=True)
            ]
            winner_title = winner["title"] or loser["title"]
            db.execute(
                "UPDATE entries SET topic=? WHERE topic=?",
                (winner["id"], loser["id"]),
            )
            db.execute(
                "UPDATE compactions SET topic_id=? WHERE topic_id=?",
                (winner["id"], loser["id"]),
            )
            db.execute(
                """UPDATE topics
                   SET vector_sum=?, count=?, updated=?, title=?, summary=?,
                       summarized=?
                   WHERE id=?""",
                (
                    json.dumps(merged_vector),
                    winner["count"] + loser["count"],
                    max(winner["updated"], loser["updated"]),
                    winner_title,
                    self._merge_summary(winner["summary"], loser["summary"]),
                    max(winner["summarized"], loser["summarized"]),
                    winner["id"],
                ),
            )
            db.execute("DELETE FROM topics WHERE id=?", (loser["id"],))
            merged += 1

    def merge_similar_topics(self, threshold: float) -> int:
        if not -1 <= threshold <= 1:
            raise ValueError("Invalid topic merge threshold")
        with self.connect() as db:
            return self._merge_similar_topics(db, threshold)

    def process_entries(
        self,
        client: Ollama,
        entries: Sequence[Entry],
        threshold: float,
        on_compacting: Callable[[int], None] | None = None,
    ) -> int:
        """Commit journal inputs, centroid changes and summaries together."""
        if client.embedding_model != self.model or not -1 <= threshold <= 1:
            raise ValueError("Invalid model or threshold")
        if not entries:
            return 0
        unique: dict[str, Entry] = {}
        for item in entries:
            unique.setdefault(item.cursor, item)
        placeholders = ",".join("?" for _ in unique)
        with self.connect() as db:
            for row in db.execute(
                f"SELECT cursor FROM entries WHERE cursor IN ({placeholders})",
                tuple(unique),
            ):
                del unique[row["cursor"]]
        entries = list(unique.values())
        if not entries:
            return 0
        texts = [
            _document_input(
                self.model, f"{item.source}: {item.message}"
            )
            for item in entries
        ]
        vectors = client.embed_many(texts)
        if len(vectors) != len(entries):
            raise OllamaError("Missing journal embeddings")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            sums = {
                row["id"]: json.loads(row["vector_sum"])
                for row in db.execute("SELECT id, vector_sum FROM topics ORDER BY id")
            }
            summaries = {
                row["id"]: row["summary"]
                for row in db.execute("SELECT id, summary FROM topics")
            }
            observations: dict[int, list[dict[str, str]]] = {}
            entry_ids: dict[int, list[int]] = {}
            for item, vector in zip(entries, vectors, strict=True):
                best = None
                score = None
                for key, values in sums.items():
                    norm = math.hypot(*values)
                    if not norm:
                        continue
                    dot = math.fsum(
                        a * b for a, b in zip(values, vector, strict=True)
                    )
                    similarity = max(-1.0, min(1.0, dot / norm))
                    if score is None or similarity > score:
                        best, score = key, similarity
                if best is None or score is None or score < threshold:
                    best = db.execute(
                        "INSERT INTO topics(vector_sum,count,updated) VALUES(?,1,?)",
                        (json.dumps(vector), item.timestamp),
                    ).lastrowid
                    assert best is not None
                    sums[best] = list(vector)
                    summaries[best] = ""
                else:
                    values = sums[best]
                    for index, value in enumerate(vector):
                        values[index] += value
                    db.execute(
                        """UPDATE topics SET vector_sum=?, count=count+1,
                           updated=max(updated,?) WHERE id=?""",
                        (json.dumps(values), item.timestamp, best),
                    )
                entry_id = db.execute(
                    """INSERT INTO entries(cursor,timestamp,boot,source,message,topic,score,threshold)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        item.cursor, item.timestamp, item.boot, item.source,
                        item.message, best, score, threshold,
                    ),
                ).lastrowid
                assert entry_id is not None
                entry_ids.setdefault(best, []).append(entry_id)
                observations.setdefault(best, []).append(
                    {
                        "time": datetime.fromtimestamp(
                            item.timestamp / 1e6, timezone.utc
                        ).isoformat(),
                        "source": item.source,
                        "message": item.message,
                    }
                )
            for topic_id, items in observations.items():
                if on_compacting is not None:
                    on_compacting(topic_id)
                started = monotonic()
                summary = compact_journal(client, summaries[topic_id], items)
                db.execute(
                    """UPDATE topics SET summary=?,summarized=?,updated=max(updated,?)
                       WHERE id=?""",
                    (summary, entry_ids[topic_id][-1], entries[-1].timestamp, topic_id),
                )
                self._record_compaction(
                    db, topic_id, entry_ids[topic_id], summary,
                    round((monotonic() - started) * 1000, 1),
                )
            self._merge_similar_topics(db, threshold)
            db.execute(
                "UPDATE progress SET cursor=?,checked=?",
                (entries[-1].cursor, int(time())),
            )
        return len(entries)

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

    def prune_sources(self, sources: Iterable[str] = IGNORED_SOURCES) -> int:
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
                """UPDATE entries SET topic=NULL,score=NULL,threshold=NULL,vector=NULL,
                                      compaction_id=NULL"""
            )
        return removed

    def sanitize_summaries(self) -> None:
        with self.connect() as db:
            rows = db.execute("SELECT id,summary FROM topics").fetchall()
            for row in rows:
                cleaned = sanitize_journal_summary(row["summary"])
                if cleaned and cleaned != row["summary"]:
                    db.execute(
                        "UPDATE topics SET summary=? WHERE id=?",
                        (cleaned, row["id"]),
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
                _document_input(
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
            entry_ids = []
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
                entry_ids.append(row["id"])
                if sum(len(str(item).encode()) for item in observations) >= 3000:
                    break
        started = monotonic()
        summary = compact_journal(client, topic["summary"], observations)
        duration_ms = round((monotonic() - started) * 1000, 1)
        with self.connect() as db:
            db.execute(
                """UPDATE topics SET summary=?,summarized=?
                   WHERE id=? AND summarized=?""",
                (
                    summary,
                    entry_ids[-1],
                    topic["id"],
                    topic["summarized"],
                ),
            )
            self._record_compaction(db, topic["id"], entry_ids, summary, duration_ms)
        return True

    def entries_page(
        self, scope: str, record_id: int, before: int | None = None
    ) -> dict[str, object] | None:
        """Read a bounded page in reverse journal order, without internal metadata."""
        if scope == "topics":
            parent = "SELECT count FROM topics WHERE id=?"
            column = "topic"
        elif scope == "compactions":
            parent = "SELECT input_count FROM compactions WHERE id=?"
            column = "compaction_id"
        else:
            raise ValueError("Invalid entries scope")
        limit = 50
        with self.connect() as db:
            db.execute("BEGIN")
            record = db.execute(parent, (record_id,)).fetchone()
            if record is None:
                return None
            rows = db.execute(
                f"""SELECT id,timestamp,source,message FROM entries
                    WHERE {column}=? AND id<=? ORDER BY id DESC LIMIT ?""",
                (record_id, before - 1 if before is not None else 2**63 - 1, limit + 1),
            ).fetchall()
        return {
            "total": record[0],
            "entries": [
                {
                    "timestamp": row["timestamp"],
                    "source": row["source"],
                    "message": row["message"],
                }
                for row in rows[:limit]
            ],
            "before": rows[limit - 1]["id"] if len(rows) > limit else None,
        }

    def insights(self, *, compaction_limit: int = 12) -> dict[str, list[dict[str, object]]]:
        """Return topic metadata, recent compactions, and centroid neighbors."""
        if compaction_limit < 1:
            raise ValueError("compaction_limit must be positive")
        with self.connect() as db:
            rows = db.execute(
                """SELECT id,summary,count,updated,vector_sum,
                          EXISTS(
                              SELECT 1 FROM entries pending
                              WHERE pending.topic=topics.id AND pending.id>topics.summarized
                          ) AS pending,
                          (
                              SELECT count(*) FROM entries pending
                              WHERE pending.topic=topics.id AND pending.id>topics.summarized
                          ) AS pending_entries
                   FROM topics ORDER BY updated DESC,id DESC"""
            ).fetchall()
            counts = dict(
                db.execute(
                    "SELECT topic_id,count(*) FROM compactions GROUP BY topic_id"
                ).fetchall()
            )
            latest = dict(
                db.execute(
                    """SELECT topic_id,max(at) FROM compactions GROUP BY topic_id"""
                ).fetchall()
            )
            compacted = db.execute(
                """SELECT id,topic_id,at,duration_ms,input_count,summary
                   FROM compactions ORDER BY id DESC LIMIT ?""",
                (compaction_limit,),
            ).fetchall()

        vectors = {
            row["id"]: json.loads(row["vector_sum"])
            for row in rows
        }
        neighbors: dict[int, list[dict[str, float]]] = {}
        for topic_id, vector in vectors.items():
            norm = math.hypot(*vector)
            if not norm:
                neighbors[topic_id] = []
                continue
            matches: list[dict[str, float]] = []
            for other_id, other in vectors.items():
                if other_id == topic_id:
                    continue
                other_norm = math.hypot(*other)
                if not other_norm:
                    continue
                score = math.fsum(
                    left * right for left, right in zip(vector, other, strict=True)
                ) / (norm * other_norm)
                matches.append(
                    {"id": other_id, "score": round(max(-1.0, min(1.0, score)), 4)}
                )
            neighbors[topic_id] = sorted(
                matches, key=lambda item: (-item["score"], item["id"])
            )

        topics = []
        for row in rows:
            topics.append(
                {
                    "id": row["id"],
                    "summary": sanitize_journal_summary(row["summary"]),
                    "count": row["count"],
                    "updated": row["updated"],
                    "pending": bool(row["pending"]),
                    "pending_entries": row["pending_entries"],
                    "compactions": counts.get(row["id"], 0),
                    "last_compacted_at": latest.get(row["id"]),
                    "related": neighbors.get(row["id"], []),
                }
            )
        return {
            "topics": topics,
            "compactions": [
                {**dict(row), "summary": sanitize_journal_summary(row["summary"])}
                for row in compacted
            ],
        }
