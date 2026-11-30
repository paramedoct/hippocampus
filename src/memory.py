from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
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
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL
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

    def remember(
        self, ollama: Ollama, speaker: str, spoken_at: str, text: str
    ) -> Memory:
        if not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
            raise ValueError(
                f"Memory text must have 1 to {MAX_MEMORY_BYTES} UTF-8 bytes"
            )
        document = text
        if ollama.embedding_model.split(":", 1)[0] == "embeddinggemma":
            document = f"title: none | text: {text}"
        elif "lfm2.5-embedding-350m" in ollama.embedding_model.casefold():
            document = f"document: {text}"
        embedding = ollama.embed(document)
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
                SELECT id, speaker, spoken_at, text, embedding
                FROM memories WHERE embedding_model = ? ORDER BY id
                """,
                (ollama.embedding_model,),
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
            stored = json.loads(embedding)
            if len(stored) != len(vector):
                raise ValueError("Stored vector size differs from the embedding model")
            score = math.fsum(a * b for a, b in zip(stored, vector, strict=True))
            matches.append(Match(Memory(memory_id, speaker, spoken_at, text), score))
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches
