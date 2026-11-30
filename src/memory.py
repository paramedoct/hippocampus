from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .ollama import Message, Ollama
from .profile import preferred_name_from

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


class MemoryStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY,
                    speaker TEXT NOT NULL,
                    spoken_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding TEXT NOT NULL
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
                    assistant_text TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profile (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def load_recent_messages(self, turn_limit: int) -> list[Message]:
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                """
                SELECT user_text, assistant_text FROM conversation_turns
                ORDER BY id DESC LIMIT ?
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

    def save_turn(self, user_text: str, assistant_text: str) -> None:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "INSERT INTO conversation_turns (user_text, assistant_text) VALUES (?, ?)",
                (user_text, assistant_text),
            )
            name = preferred_name_from(user_text)
            if name is not None:
                connection.execute(
                    """
                    INSERT INTO user_profile (key, value) VALUES ('preferred_name', ?)
                    ON CONFLICT (key) DO UPDATE SET value = excluded.value
                    """,
                    (name,),
                )

    def preferred_name(self) -> str | None:
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute(
                "SELECT value FROM user_profile WHERE key = 'preferred_name'"
            ).fetchone()
            if row:
                return str(row[0])
            # Existing databases may have introductions saved before profiles existed.
            for (user_text,) in connection.execute(
                "SELECT user_text FROM conversation_turns ORDER BY id DESC"
            ):
                name = preferred_name_from(user_text)
                if name is not None:
                    return name
        return None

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
                INSERT INTO memories (speaker, spoken_at, text, embedding_model, embedding)
                VALUES (?, ?, ?, ?, ?)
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

    def search(self, ollama: Ollama, query: str) -> list[Match]:
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                """
                SELECT m.id, m.speaker, m.spoken_at, m.text,
                       CASE WHEN m.embedding_model = ? THEN m.embedding ELSE v.embedding END
                FROM memories AS m
                LEFT JOIN memory_vectors AS v ON v.memory_id = m.id AND v.embedding_model = ?
                ORDER BY m.id
                """,
                (ollama.embedding_model, ollama.embedding_model),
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
                        VALUES (?, ?, ?)
                        """,
                        (memory_id, ollama.embedding_model, json.dumps(stored)),
                    )
            else:
                stored = json.loads(embedding)
            if len(stored) != len(vector):
                raise ValueError("Stored vector size differs from the embedding model")
            score = math.fsum(a * b for a, b in zip(stored, vector, strict=True))
            matches.append(Match(Memory(memory_id, speaker, spoken_at, text), score))
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches
