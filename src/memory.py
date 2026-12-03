from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .ollama import Message, Ollama

MAX_MEMORY_BYTES = 1000


@dataclass(frozen=True)
class Memory:
    id: int
    speaker: str
    spoken_at: str
    text: str


@dataclass(frozen=True)
class Match:
    memory: Memory
    score: float


@dataclass(frozen=True)
class SourceTurn:
    id: int
    text: str
    spoken_at: str


class MemoryStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY,
                    speaker TEXT NOT NULL,
                    spoken_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'legacy'
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_vectors (
                    memory_id INTEGER NOT NULL REFERENCES memories (id),
                    embedding_model TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    PRIMARY KEY (memory_id, embedding_model)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    spoken_at TEXT,
                    recalled INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            if "kind" not in {
                row[1] for row in connection.execute("PRAGMA table_info(memories)")
            }:
                connection.execute(
                    "ALTER TABLE memories ADD COLUMN kind TEXT NOT NULL DEFAULT 'legacy'"
                )
            if "spoken_at" not in {
                row[1]
                for row in connection.execute("PRAGMA table_info(conversation_turns)")
            }:
                connection.execute(
                    "ALTER TABLE conversation_turns ADD COLUMN spoken_at TEXT"
                )
            if "recalled" not in {
                row[1]
                for row in connection.execute("PRAGMA table_info(conversation_turns)")
            }:
                connection.execute(
                    "ALTER TABLE conversation_turns ADD COLUMN recalled INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_boundary (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_turn INTEGER NOT NULL
                )
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS episode_progress (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_turn INTEGER NOT NULL
                )
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS episode_revisions (
                    memory_id INTEGER NOT NULL,
                    source_turn INTEGER NOT NULL,
                    excerpt TEXT NOT NULL,
                    previous_text TEXT,
                    PRIMARY KEY (memory_id, source_turn)
                )
                """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS delete_episode_revisions
                AFTER DELETE ON memories
                BEGIN
                    DELETE FROM episode_revisions WHERE memory_id = OLD.id;
                END
                """)
            connection.execute("""
                INSERT OR IGNORE INTO episode_progress (id, last_turn)
                SELECT 1, COALESCE(MAX(id), 0) FROM conversation_turns
                """)

    def memory_inventory(self) -> dict[str, int]:
        with closing(sqlite3.connect(self.database)) as connection:
            return {
                kind: count
                for kind, count in connection.execute(
                    "SELECT kind, COUNT(*) FROM memories GROUP BY kind"
                )
            }

    def memory_records(self) -> list[dict[str, object]]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                {
                    "id": memory_id,
                    "kind": kind,
                    "speaker": speaker,
                    "spoken_at": spoken_at,
                    "text": text,
                }
                for memory_id, kind, speaker, spoken_at, text in connection.execute("""
                    SELECT id, kind, speaker, spoken_at, text FROM memories
                    ORDER BY spoken_at DESC, id DESC
                """)
            ]

    def start_conversation(self) -> None:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("""
                INSERT INTO conversation_boundary (id, last_turn)
                VALUES (1, (SELECT COALESCE(MAX(id), 0) FROM conversation_turns))
                ON CONFLICT(id) DO UPDATE SET last_turn = excluded.last_turn
                """)

    def load_recent_messages(self, turn_limit: int) -> list[Message]:
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                """
                SELECT user_text, assistant_text FROM (
                    SELECT id, user_text, assistant_text, recalled FROM conversation_turns
                    WHERE id > COALESCE(
                        (SELECT last_turn FROM conversation_boundary WHERE id = 1), 0
                    )
                    ORDER BY id DESC LIMIT ?
                ) WHERE recalled = 0 ORDER BY id DESC
                """,
                (turn_limit,),
            ).fetchall()
        messages: list[Message] = []
        for user_text, assistant_text in reversed(rows):
            messages.extend(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ]
            )
        return messages

    def save_turn(
        self, user_text: str, assistant_text: str, *, recalled: bool = False
    ) -> None:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "INSERT INTO conversation_turns (user_text, assistant_text, spoken_at, recalled) VALUES (?, ?, ?, ?)",
                (
                    user_text,
                    assistant_text,
                    datetime.now(timezone.utc).isoformat(),
                    recalled,
                ),
            )

    def pending_episode_batch(
        self, batch_size: int
    ) -> tuple[int, list[SourceTurn]]:
        with closing(sqlite3.connect(self.database)) as connection:
            cursor = int(
                connection.execute(
                    "SELECT last_turn FROM episode_progress WHERE id = 1"
                ).fetchone()[0]
            )
            rows = connection.execute(
                """
                SELECT id, user_text, spoken_at FROM conversation_turns
                WHERE id > ?
                ORDER BY id LIMIT ?
                """,
                (cursor, batch_size),
            ).fetchall()
        return cursor, [SourceTurn(*row) for row in rows]

    def recent_episodes(self) -> list[Memory]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                Memory(*row)
                for row in connection.execute("""
                SELECT id, speaker, spoken_at, text FROM memories
                WHERE kind = 'episode' ORDER BY spoken_at DESC, id DESC LIMIT 5
                """)
            ]

    def finish_episode_batch(
        self,
        ollama: Ollama,
        cursor: int,
        last_turn: int,
        source: SourceTurn | None,
        excerpt: str,
        previous: Memory | None,
        *,
        summary: str | None = None,
    ) -> bool:
        text = summary if previous else excerpt
        encoded = None
        if source is not None:
            if not text or not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
                raise ValueError("Invalid episode text")
            encoded = self._encode_document(ollama, text)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            result = connection.execute(
                """
                UPDATE episode_progress SET last_turn = ? WHERE id = 1 AND last_turn = ?
                """,
                (last_turn, cursor),
            )
            if result.rowcount == 0:
                return False
            if source is None:
                return True
            if previous is not None:
                updated = connection.execute(
                    """
                    UPDATE memories SET spoken_at = ?, text = ?, embedding_model = ?, embedding = ?
                    WHERE id = ? AND kind = 'episode' AND text = ? AND spoken_at = ?
                    """,
                    (
                        source.spoken_at,
                        text,
                        ollama.embedding_model,
                        json.dumps(encoded),
                        previous.id,
                        previous.text,
                        previous.spoken_at,
                    ),
                )
                if updated.rowcount == 0:
                    connection.rollback()
                    return False
                memory_id = previous.id
                connection.execute(
                    "DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,)
                )
            else:
                inserted = connection.execute(
                    """
                    INSERT INTO memories (speaker, spoken_at, text, embedding_model, embedding, kind)
                    VALUES ('user', ?, ?, ?, ?, 'episode')
                    """,
                    (
                        source.spoken_at,
                        text,
                        ollama.embedding_model,
                        json.dumps(encoded),
                    ),
                )
                memory_id = inserted.lastrowid
            connection.execute(
                """
                INSERT INTO episode_revisions (memory_id, source_turn, excerpt, previous_text)
                VALUES (?, ?, ?, ?)
                """,
                (memory_id, source.id, excerpt, previous.text if previous else None),
            )
        return True

    @staticmethod
    def _encode_document(ollama: Ollama, text: str) -> tuple[float, ...]:
        if ollama.embedding_model.split(":", 1)[0] == "embeddinggemma":
            text = f"title: none | text: {text}"
        elif "lfm2.5-embedding-350m" in ollama.embedding_model.casefold():
            text = f"document: {text}"
        return ollama.embed(text)

    def remember(
        self, ollama: Ollama, speaker: str, spoken_at: str, text: str
    ) -> Memory:
        if not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
            raise ValueError(
                f"Memory text must have 1 to {MAX_MEMORY_BYTES} UTF-8 bytes"
            )
        embedding = self._encode_document(ollama, text)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            result = connection.execute(
                """
                INSERT INTO memories (speaker, spoken_at, text, embedding_model, embedding, kind)
                VALUES (?, ?, ?, ?, ?, 'manual')
                """,
                (
                    speaker,
                    spoken_at,
                    text,
                    ollama.embedding_model,
                    json.dumps(embedding),
                ),
            )
            memory_id = result.lastrowid
        if memory_id is None:
            raise RuntimeError("SQLite did not return a memory ID")
        return Memory(memory_id, speaker, spoken_at, text)

    def search(
        self, ollama: Ollama, query: str, *, episodes_only: bool = False
    ) -> list[Match]:
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                """
                SELECT m.id, m.speaker, m.spoken_at, m.text,
                       CASE WHEN m.embedding_model = ? THEN m.embedding ELSE v.embedding END
                FROM memories AS m
                LEFT JOIN memory_vectors AS v ON v.memory_id = m.id AND v.embedding_model = ?
                WHERE m.kind IN ('manual', 'episode') AND (? = 0 OR m.kind = 'episode')
                ORDER BY m.id
                """,
                (ollama.embedding_model, ollama.embedding_model, episodes_only),
            ).fetchall()
        if not rows:
            return []
        if ollama.embedding_model.split(":", 1)[0] == "embeddinggemma":
            query = f"task: search result | query: {query}"
        elif "lfm2.5-embedding-350m" in ollama.embedding_model.casefold():
            query = f"query: {query}"
        vector = ollama.embed(query)
        matches = []
        for memory_id, speaker, spoken_at, text, embedding in rows:
            if embedding is None:
                stored = self._encode_document(ollama, text)
                with closing(sqlite3.connect(self.database)) as connection, connection:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO memory_vectors (memory_id, embedding_model, embedding)
                        SELECT id, ?, ? FROM memories WHERE id = ? AND text = ?
                        """,
                        (ollama.embedding_model, json.dumps(stored), memory_id, text),
                    )
            else:
                stored = json.loads(embedding)
            if len(stored) != len(vector):
                raise ValueError("Stored vector size differs from the embedding model")
            score = math.fsum(a * b for a, b in zip(stored, vector, strict=True))
            matches.append(Match(Memory(memory_id, speaker, spoken_at, text), score))
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches
