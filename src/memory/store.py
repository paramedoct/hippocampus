from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from memory.profile import (
    PROFILE_BATCH_SIZE,
    USER_SUBJECT,
    MemorySubject,
    ProfileChange,
    ProfileMemory,
    mentions_subject,
)
from memory.temporal import (
    DateFilter,
    EventTime,
    combine_event_times,
    event_time_from_excerpt,
    later_mention,
    memory_timezone,
)
from memory.types import MAX_MEMORY_BYTES, EpisodeReview, Match, Memory, SourceTurn
from ollama_client import Message, Ollama


class MemoryStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        self.zone = memory_timezone()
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
            memory_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(memories)")
            }
            for column in ("event_date", "event_time", "event_timezone"):
                if column not in memory_columns:
                    connection.execute(f"ALTER TABLE memories ADD COLUMN {column} TEXT")
            if "consolidation_pending" not in memory_columns:
                connection.execute(
                    "ALTER TABLE memories ADD COLUMN consolidation_pending INTEGER NOT NULL DEFAULT 1"
                )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS memory_id_sequence (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_id INTEGER NOT NULL
                )
                """)
            connection.execute("""
                INSERT OR IGNORE INTO memory_id_sequence (id, last_id)
                SELECT 1, COALESCE(MAX(id), 0) FROM memories
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS episode_pair_reviews (
                    first_id INTEGER NOT NULL REFERENCES memories(id),
                    second_id INTEGER NOT NULL REFERENCES memories(id),
                    relationship TEXT NOT NULL,
                    PRIMARY KEY (first_id, second_id)
                )
                """)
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
                CREATE TABLE IF NOT EXISTS conversation_boundaries (
                    last_turn INTEGER PRIMARY KEY
                )
                """)
            connection.execute("""
                INSERT OR IGNORE INTO conversation_boundaries (last_turn)
                SELECT last_turn FROM conversation_boundary
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS episode_progress (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_turn INTEGER NOT NULL
                )
                """)
            self._initialize_episode_history(connection)
            self._initialize_profile(connection)
            if "merged_into" in memory_columns:
                archived = connection.execute("""
                    SELECT source.id, retained.id
                    FROM memories AS source
                    JOIN memories AS retained ON retained.id = source.merged_into
                    WHERE source.kind = 'episode' AND retained.kind = 'episode'
                      AND retained.merged_into IS NULL
                    """).fetchall()
                for removed_id, retained_id in archived:
                    self._absorb_episode(connection, retained_id, removed_id)
            connection.execute("""
                INSERT OR IGNORE INTO episode_progress (id, last_turn)
                SELECT 1, COALESCE(MAX(id), 0) FROM conversation_turns
                """)

    @staticmethod
    def _initialize_profile(connection: sqlite3.Connection) -> None:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)")}
        if "profile_subject_id" not in columns:
            connection.execute(
                "ALTER TABLE memories ADD COLUMN profile_subject_id INTEGER NOT NULL DEFAULT 1"
            )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_subjects (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                UNIQUE (normalized_name, kind)
            )
            """)
        connection.execute(
            "INSERT OR IGNORE INTO memory_subjects VALUES (?, ?, ?, ?)",
            (USER_SUBJECT.id, USER_SUBJECT.name, USER_SUBJECT.name, USER_SUBJECT.kind),
        )
        MemoryStore._migrate_profile_summaries(connection, columns)
        for memory_id, text in connection.execute("""
            SELECT id, text FROM memories
            WHERE kind IN ('fact', 'preference', 'impression') AND instr(text, ' — ') > 0
            """).fetchall():
            summary = re.sub(
                r"^([A-Z0-9][a-z0-9 ]{0,63}) — ", r"\1: ", text, flags=re.MULTILINE
            )
            if summary != text:
                connection.execute(
                    "UPDATE memories SET text = ?, embedding_model = '', embedding = '[]' WHERE id = ?",
                    (summary, memory_id),
                )
                connection.execute(
                    "DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,)
                )
        MemoryStore._collapse_profile_categories(connection)
        migrate_links = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'episode_subjects'"
        ).fetchone()
        if migrate_links:
            connection.execute(
                "ALTER TABLE episode_subjects RENAME TO memory_subject_links"
            )
            connection.execute("DROP TRIGGER IF EXISTS delete_episode_subjects")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS memory_subject_links (
                subject_id INTEGER NOT NULL REFERENCES memory_subjects(id),
                memory_id INTEGER NOT NULL REFERENCES memories(id),
                PRIMARY KEY (subject_id, memory_id)
            )
            """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS memory_subject_links_by_memory
            ON memory_subject_links (memory_id)
            """)
        connection.execute("""
            CREATE TRIGGER IF NOT EXISTS delete_memory_subject_links AFTER DELETE ON memories
            BEGIN
                DELETE FROM memory_subject_links WHERE memory_id = OLD.id;
            END
            """)
        if migrate_links:
            for memory_id, text in connection.execute(
                "SELECT id, text FROM memories WHERE kind = 'source'"
            ):
                MemoryStore._link_subjects(connection, memory_id, text)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS profile_progress (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_turn INTEGER NOT NULL
            )
            """)
        connection.execute("""
            INSERT OR IGNORE INTO profile_progress (id, last_turn)
            SELECT 1, COALESCE(MAX(id), 0) FROM conversation_turns
            """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS episode_candidates (
                turn_id INTEGER PRIMARY KEY,
                excerpt TEXT NOT NULL
            )
            """)

    @staticmethod
    def _migrate_profile_summaries(
        connection: sqlite3.Connection, columns: set[str]
    ) -> None:
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name IN ('memory_subject_profile_category', 'memory_subject_profile')"
        ).fetchone():
            return
        if "profile_key" in columns:
            connection.execute("DROP INDEX IF EXISTS memory_profile_key")
            connection.execute("DROP INDEX IF EXISTS memory_subject_profile_key")
            related_name = "NULL"
            related_join = ""
            if "related_subject_id" in columns:
                related_name = "related.name"
                related_join = "LEFT JOIN memory_subjects AS related ON related.id = m.related_subject_id"
            rows = connection.execute(f"""
                SELECT m.id, m.profile_subject_id, m.kind, m.profile_key, m.text, {related_name}
                FROM memories AS m
                {related_join}
                WHERE m.profile_key IS NOT NULL
                ORDER BY m.spoken_at DESC, m.id DESC
                """).fetchall()
            groups: dict[tuple[int, str], list[tuple[int, str]]] = {}
            for memory_id, subject_id, kind, key, text, related in rows:
                label = key.replace("_", " ").capitalize()
                description = f"{label}: {text}"
                if related:
                    description += f" ({related})"
                groups.setdefault((subject_id, kind), []).append(
                    (memory_id, description)
                )
            for entries in groups.values():
                retained_id = entries[0][0]
                summary = "\n".join(description for _, description in entries)
                connection.execute(
                    """
                    UPDATE memories SET profile_key = NULL, text = ?,
                                        embedding_model = '', embedding = '[]'
                    WHERE id = ?
                    """,
                    (summary, retained_id),
                )
                connection.execute(
                    "DELETE FROM memory_vectors WHERE memory_id = ?", (retained_id,)
                )
                connection.executemany(
                    "DELETE FROM memories WHERE id = ?",
                    ((memory_id,) for memory_id, _ in entries[1:]),
                )
        connection.execute("""
            CREATE UNIQUE INDEX memory_subject_profile_category
            ON memories(profile_subject_id, kind)
            WHERE kind IN ('fact', 'preference', 'impression')
            """)

    @staticmethod
    def _collapse_profile_categories(connection: sqlite3.Connection) -> None:
        has_legacy = connection.execute(
            "SELECT 1 FROM memories WHERE kind IN ('fact', 'preference', 'impression') LIMIT 1"
        ).fetchone()
        if not has_legacy:
            connection.execute("DROP INDEX IF EXISTS memory_subject_profile_category")
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS memory_subject_profile
                ON memories(profile_subject_id) WHERE kind = 'profile'
                """)
            return

        rows = connection.execute("""
            SELECT id, profile_subject_id, text, spoken_at
            FROM memories WHERE kind IN ('fact', 'preference', 'impression', 'profile')
            ORDER BY profile_subject_id, (kind = 'profile') DESC, id
            """).fetchall()
        groups: dict[int, list[tuple[int, str, str]]] = {}
        for memory_id, subject_id, body, spoken_at in rows:
            groups.setdefault(subject_id, []).append((memory_id, body, spoken_at))
        evidence_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'profile_evidence'"
        ).fetchone()
        for entries in groups.values():
            retained_id = entries[0][0]
            body = "\n".join(
                dict.fromkeys(
                    line for _, text, _ in entries for line in text.splitlines() if line
                )
            )
            newest = max(spoken_at for _, _, spoken_at in entries)
            if evidence_exists:
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO profile_evidence (memory_id, turn_id, excerpt)
                    SELECT ?, turn_id, excerpt FROM profile_evidence WHERE memory_id = ?
                    """,
                    ((retained_id, memory_id) for memory_id, _, _ in entries[1:]),
                )
            connection.executemany(
                "DELETE FROM memories WHERE id = ?",
                ((memory_id,) for memory_id, _, _ in entries[1:]),
            )
            updated = connection.execute(
                """
                UPDATE memories SET kind = 'profile', text = ?, spoken_at = ?,
                    embedding_model = '', embedding = '[]'
                WHERE id = ? AND (kind != 'profile' OR text != ?)
                """,
                (body, newest, retained_id, body),
            )
            if updated.rowcount:
                connection.execute(
                    "DELETE FROM memory_vectors WHERE memory_id = ?", (retained_id,)
                )
        connection.execute("DROP INDEX IF EXISTS memory_subject_profile_category")
        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS memory_subject_profile
            ON memories(profile_subject_id) WHERE kind = 'profile'
            """)

    @staticmethod
    def _profile_memories(connection: sqlite3.Connection) -> list[ProfileMemory]:
        rows = connection.execute("""
            SELECT kind, text, profile_subject_id FROM memories
            WHERE kind = 'profile'
            ORDER BY spoken_at DESC, id DESC
            """)
        return [ProfileMemory(*row) for row in rows]

    def profile_memories(self) -> list[ProfileMemory]:
        with closing(sqlite3.connect(self.database)) as connection:
            return self._profile_memories(connection)

    def memory_subjects(self) -> list[MemorySubject]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                MemorySubject(*row)
                for row in connection.execute(
                    "SELECT id, name, kind FROM memory_subjects ORDER BY id"
                )
            ]

    def subject_episodes(self, subject_id: int) -> list[Memory]:
        return self._subject_records(subject_id, "episode")

    def subject_sources(self, subject_id: int) -> list[Memory]:
        return self._subject_records(subject_id, "source")

    def recent_sources(self) -> list[Memory]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                Memory(*row)
                for row in connection.execute("""
                    SELECT id, speaker, spoken_at, text, event_date, event_time, event_timezone
                    FROM memories WHERE kind = 'source' ORDER BY id DESC
                    """)
            ]

    def _subject_records(self, subject_id: int, kind: str) -> list[Memory]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                Memory(*row)
                for row in connection.execute(
                    """
                    SELECT id, speaker, spoken_at, text, event_date, event_time, event_timezone
                    FROM memories
                    WHERE kind = ? AND (
                        ? = 1 OR id IN (SELECT memory_id FROM memory_subject_links WHERE subject_id = ?)
                    ) ORDER BY spoken_at DESC, id DESC
                    """,
                    (kind, subject_id, subject_id),
                )
            ]

    def pending_profile_batch(
        self,
    ) -> tuple[int, list[SourceTurn], list[SourceTurn]]:
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("BEGIN")
            cursor = int(
                connection.execute(
                    "SELECT last_turn FROM profile_progress WHERE id = 1"
                ).fetchone()[0]
            )
            batch = [
                SourceTurn(*row)
                for row in connection.execute(
                    """
                    SELECT id, user_text, spoken_at FROM conversation_turns
                    WHERE id > ? AND id <= COALESCE(
                        (SELECT MIN(last_turn) FROM conversation_boundaries WHERE last_turn > ?),
                        id
                    ) ORDER BY id LIMIT ?
                    """,
                    (cursor, cursor, PROFILE_BATCH_SIZE),
                )
            ]
            if not batch:
                return cursor, [], []
            recent = [
                SourceTurn(*row)
                for row in connection.execute(
                    """
                    SELECT id, user_text, spoken_at FROM conversation_turns
                    WHERE id <= ? AND id > COALESCE(
                        (SELECT MAX(last_turn) FROM conversation_boundaries WHERE last_turn <= ?),
                        0
                    ) ORDER BY id DESC LIMIT 3
                    """,
                    (cursor, cursor),
                )
            ]
        return cursor, recent[::-1], batch

    def finish_profile_batch(
        self,
        cursor: int,
        last_turn: SourceTurn,
        existing: list[ProfileMemory],
        changes: list[ProfileChange],
        events: Sequence[SourceTurn] = (),
        *,
        consumed_turn_ids: frozenset[int] = frozenset(),
    ) -> bool:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if changes and self._profile_memories(connection) != existing:
                return False
            result = connection.execute(
                "UPDATE profile_progress SET last_turn = ? WHERE id = 1 AND last_turn = ?",
                (last_turn.id, cursor),
            )
            if result.rowcount == 0:
                return False
            connection.executemany(
                """
                INSERT OR IGNORE INTO episode_candidates (turn_id, excerpt)
                SELECT ?, ? WHERE ? > (SELECT last_turn FROM episode_progress WHERE id = 1)
                """,
                ((event.id, event.text, event.id) for event in events),
            )
            for change in changes:
                memory = change.memory
                subject_id = memory.subject_id
                subject = change.new_subject
                if subject is not None:
                    created = connection.execute(
                        "INSERT OR IGNORE INTO memory_subjects (name, normalized_name, kind) VALUES (?, ?, ?)",
                        (subject.name, subject.name.casefold(), subject.kind),
                    )
                    subject_id = int(
                        connection.execute(
                            "SELECT id FROM memory_subjects WHERE normalized_name = ? AND kind = ?",
                            (subject.name.casefold(), subject.kind),
                        ).fetchone()[0]
                    )
                    if created.rowcount:
                        connection.executemany(
                            "INSERT OR IGNORE INTO memory_subject_links VALUES (?, ?)",
                            (
                                (subject_id, memory_id)
                                for memory_id, text in connection.execute(
                                    "SELECT id, text FROM memories WHERE kind IN ('episode', 'source')"
                                )
                                if mentions_subject(text, subject.name)
                            ),
                        )
                if change.action == "remove":
                    connection.execute(
                        "DELETE FROM memories WHERE profile_subject_id = ? AND kind = ?",
                        (subject_id, memory.kind),
                    )
                    continue
                existing_row = connection.execute(
                    "SELECT id, text FROM memories WHERE profile_subject_id = ? AND kind = ?",
                    (subject_id, memory.kind),
                ).fetchone()
                if existing_row is not None:
                    memory_id = int(existing_row[0])
                    if existing_row[1] != memory.text:
                        connection.execute(
                            "UPDATE memories SET text = ?, spoken_at = ? WHERE id = ?",
                            (memory.text, last_turn.spoken_at, memory_id),
                        )
                        connection.execute(
                            "DELETE FROM memory_vectors WHERE memory_id = ?",
                            (memory_id,),
                        )
                else:
                    memory_id = self._next_memory_id(connection)
                    connection.execute(
                        """
                        INSERT INTO memories (
                            id, speaker, spoken_at, text, embedding_model, embedding,
                            kind, profile_subject_id, consolidation_pending
                        )
                        VALUES (?, 'user', ?, ?, '', '[]', ?, ?, 0)
                        """,
                        (
                            memory_id,
                            last_turn.spoken_at,
                            memory.text,
                            memory.kind,
                            subject_id,
                        ),
                    )
            self._consume_sources(connection, set(consumed_turn_ids))
            return True

    @staticmethod
    def _initialize_episode_history(connection: sqlite3.Connection) -> None:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS episode_mentions (
                memory_id INTEGER NOT NULL,
                spoken_at TEXT NOT NULL,
                PRIMARY KEY (memory_id, spoken_at)
            )
            """)
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'episode_revisions'"
        ).fetchone():
            connection.execute("""
                INSERT OR IGNORE INTO episode_mentions (memory_id, spoken_at)
                SELECT revision.memory_id, turn.spoken_at
                FROM episode_revisions AS revision
                JOIN conversation_turns AS turn ON turn.id = revision.source_turn
                WHERE turn.spoken_at IS NOT NULL
                """)
            connection.execute("DROP TRIGGER IF EXISTS delete_episode_revisions")
            connection.execute("DROP TRIGGER IF EXISTS delete_episode_metadata")
            connection.execute("DROP TABLE episode_revisions")
        connection.execute("""
            CREATE TRIGGER IF NOT EXISTS delete_episode_metadata
            AFTER DELETE ON memories
            BEGIN
                DELETE FROM episode_mentions WHERE memory_id = OLD.id;
                DELETE FROM memory_vectors WHERE memory_id = OLD.id;
                DELETE FROM episode_pair_reviews WHERE first_id = OLD.id OR second_id = OLD.id;
            END
            """)

    @staticmethod
    def _next_memory_id(connection: sqlite3.Connection) -> int:
        connection.execute("""
            UPDATE memory_id_sequence
            SET last_id = MAX(last_id, (SELECT COALESCE(MAX(id), 0) FROM memories)) + 1
            WHERE id = 1
            """)
        return int(
            connection.execute(
                "SELECT last_id FROM memory_id_sequence WHERE id = 1"
            ).fetchone()[0]
        )

    def memory_inventory(self) -> dict[str, int]:
        with closing(sqlite3.connect(self.database)) as connection:
            return {
                kind: count
                for kind, count in connection.execute(
                    "SELECT kind, COUNT(*) FROM memories GROUP BY kind"
                )
            }

    def delete_memory(self, memory_id: int) -> bool:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            result = connection.execute(
                "DELETE FROM memories WHERE id = ?", (memory_id,)
            )
            return result.rowcount == 1

    def memory_records(self) -> list[dict[str, object]]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                {
                    "id": memory_id,
                    "kind": kind,
                    "speaker": speaker,
                    "spoken_at": spoken_at,
                    "text": text,
                    "event_date": event_date,
                    "event_time": event_time,
                    "event_timezone": event_timezone,
                    "subject": subject,
                    "subject_id": subject_id,
                    "subject_kind": subject_kind,
                    "reference": f"{subject}.{kind}" if subject else None,
                }
                for (
                    memory_id,
                    kind,
                    speaker,
                    spoken_at,
                    text,
                    event_date,
                    event_time,
                    event_timezone,
                    subject,
                    subject_id,
                    subject_kind,
                ) in connection.execute("""
                    SELECT m.id, m.kind, m.speaker, m.spoken_at, m.text,
                           m.event_date, m.event_time, m.event_timezone,
                           subject.name, subject.id, subject.kind
                    FROM memories AS m
                    LEFT JOIN memory_subjects AS subject
                        ON m.kind = 'profile' AND subject.id = m.profile_subject_id
                    ORDER BY m.spoken_at DESC, m.id DESC
                """)
            ]

    def start_conversation(self) -> None:
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("""
                INSERT INTO conversation_boundary (id, last_turn)
                VALUES (1, (SELECT COALESCE(MAX(id), 0) FROM conversation_turns))
                ON CONFLICT(id) DO UPDATE SET last_turn = excluded.last_turn
                """)
            connection.execute("""
                INSERT OR IGNORE INTO conversation_boundaries (last_turn)
                SELECT last_turn FROM conversation_boundary WHERE id = 1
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

    @staticmethod
    def _link_subjects(
        connection: sqlite3.Connection, memory_id: int, text: str
    ) -> None:
        connection.executemany(
            "INSERT OR IGNORE INTO memory_subject_links VALUES (?, ?)",
            (
                (subject_id, memory_id)
                for subject_id, name in connection.execute(
                    "SELECT id, name FROM memory_subjects WHERE id != ?",
                    (USER_SUBJECT.id,),
                )
                if mentions_subject(text, name)
            ),
        )

    @staticmethod
    def _consume_sources(connection: sqlite3.Connection, turn_ids: set[int]) -> None:
        connection.executemany(
            """
            DELETE FROM memories WHERE kind = 'source' AND (spoken_at, text) = (
                SELECT spoken_at, user_text FROM conversation_turns WHERE id = ?
            )
            """,
            ((turn_id,) for turn_id in turn_ids),
        )

    def save_turn(
        self, user_text: str, assistant_text: str, *, recalled: bool = False
    ) -> None:
        spoken_at = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "INSERT INTO conversation_turns (user_text, assistant_text, spoken_at, recalled) VALUES (?, ?, ?, ?)",
                (
                    user_text,
                    assistant_text,
                    spoken_at,
                    recalled,
                ),
            )
            memory_id = self._next_memory_id(connection)
            connection.execute(
                """
                INSERT INTO memories (
                    id, speaker, spoken_at, text, embedding_model, embedding,
                    kind, consolidation_pending
                ) VALUES (?, 'user', ?, ?, '', '[]', 'source', 0)
                """,
                (memory_id, spoken_at, user_text),
            )
            self._link_subjects(connection, memory_id, user_text)

    def pending_episode_batch(
        self, batch_size: int, *, routed_only: bool = False
    ) -> tuple[int, list[SourceTurn]]:
        with closing(sqlite3.connect(self.database)) as connection:
            cursor = int(
                connection.execute(
                    "SELECT last_turn FROM episode_progress WHERE id = 1"
                ).fetchone()[0]
            )
            rows = connection.execute(
                """
                SELECT turn.id, COALESCE(candidate.excerpt, turn.user_text), turn.spoken_at
                FROM conversation_turns AS turn
                LEFT JOIN episode_candidates AS candidate ON candidate.turn_id = turn.id
                WHERE turn.id > ? AND (NOT ? OR candidate.turn_id IS NOT NULL)
                ORDER BY turn.id LIMIT ?
                """,
                (cursor, routed_only, batch_size),
            ).fetchall()
        return cursor, [SourceTurn(*row) for row in rows]

    def recent_episodes(self) -> list[Memory]:
        with closing(sqlite3.connect(self.database)) as connection:
            return [
                Memory(*row)
                for row in connection.execute("""
                SELECT id, speaker, spoken_at, text,
                       event_date, event_time, event_timezone FROM memories
                WHERE kind = 'episode'
                ORDER BY spoken_at DESC, id DESC LIMIT 5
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
        schedule: EventTime | None = None,
        consume_source: bool = False,
    ) -> bool:
        text = summary if summary is not None or previous is not None else excerpt
        encoded = None
        timing = EventTime()
        prior_timing = previous.schedule if previous else EventTime()
        reinforced = False
        if source is not None:
            if not text or not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
                raise ValueError("Invalid episode text")
            timing = schedule or event_time_from_excerpt(
                excerpt, source.spoken_at, self.zone, prior_timing
            )
            reinforced = (
                previous is not None
                and text == previous.text
                and timing == previous.schedule
            )
            if not reinforced:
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
            connection.execute(
                "DELETE FROM episode_candidates WHERE turn_id <= ?", (last_turn,)
            )
            if source is None:
                return True
            memory_id = previous.id if previous else self._next_memory_id(connection)
            if reinforced and previous is not None:
                current = connection.execute(
                    """
                    SELECT id, speaker, spoken_at, text, event_date, event_time, event_timezone
                    FROM memories WHERE id = ? AND kind = 'episode'
                    """,
                    (previous.id,),
                ).fetchone()
                if current is None or Memory(*current) != previous:
                    connection.rollback()
                    return False
                if source.spoken_at != previous.spoken_at:
                    connection.execute(
                        "INSERT OR IGNORE INTO episode_mentions VALUES (?, ?)",
                        (previous.id, source.spoken_at),
                    )
                if consume_source:
                    self._consume_sources(connection, {source.id})
                return True
            if previous is not None:
                updated = connection.execute(
                    """
                    UPDATE memories SET spoken_at = ?, text = ?, embedding_model = ?,
                        embedding = ?, event_date = ?, event_time = ?, event_timezone = ?,
                        consolidation_pending = 1
                    WHERE id = ? AND kind = 'episode' AND text = ? AND spoken_at = ?
                      AND event_date IS ? AND event_time IS ? AND event_timezone IS ?
                    """,
                    (
                        source.spoken_at,
                        text,
                        ollama.embedding_model,
                        json.dumps(encoded),
                        timing.event_date,
                        timing.event_time,
                        timing.event_timezone,
                        previous.id,
                        previous.text,
                        previous.spoken_at,
                        previous.event_date,
                        previous.event_time,
                        previous.event_timezone,
                    ),
                )
                if updated.rowcount == 0:
                    connection.rollback()
                    return False
                self._invalidate_episode_reviews(connection, previous.id)
                connection.execute(
                    "DELETE FROM memory_vectors WHERE memory_id = ?", (previous.id,)
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO episode_mentions (memory_id, spoken_at)
                    VALUES (?, ?)
                    """,
                    (previous.id, previous.spoken_at),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO memories (
                        id, speaker, spoken_at, text, embedding_model, embedding, kind,
                        event_date, event_time, event_timezone
                    )
                    VALUES (?, 'user', ?, ?, ?, ?, 'episode', ?, ?, ?)
                    """,
                    (
                        memory_id,
                        source.spoken_at,
                        text,
                        ollama.embedding_model,
                        json.dumps(encoded),
                        timing.event_date,
                        timing.event_time,
                        timing.event_timezone,
                    ),
                )
            if text is not None:
                self._link_subjects(connection, memory_id, text)
            if consume_source:
                self._consume_sources(connection, {source.id})
        return True

    def pending_consolidation(self) -> Memory | None:
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute("""
                SELECT id, speaker, spoken_at, text, event_date, event_time, event_timezone
                FROM memories
                WHERE kind = 'episode' AND consolidation_pending = 1
                ORDER BY id LIMIT 1
                """).fetchone()
        return Memory(*row) if row else None

    @staticmethod
    def _invalidate_episode_reviews(
        connection: sqlite3.Connection, memory_id: int
    ) -> None:
        connection.execute(
            """
            DELETE FROM episode_pair_reviews
            WHERE (first_id = ? OR second_id = ?)
            """,
            (memory_id, memory_id),
        )

    def finish_consolidation(
        self, ollama: Ollama, anchor: Memory, reviews: Sequence[EpisodeReview]
    ) -> bool:
        merge = reviews[-1] if reviews else None
        summary = merge.summary if merge else None
        combined = None
        if merge is not None and summary is not None:
            first, second = sorted((anchor, merge.peer), key=lambda memory: memory.id)
            timing = merge.schedule or combine_event_times(
                first.schedule, second.schedule
            )
            if (
                timing is None
                or not summary.strip()
                or len(summary.encode()) > MAX_MEMORY_BYTES
            ):
                raise ValueError("Invalid episode consolidation")
            embedding = (
                None
                if first.text == summary
                else self._encode_document(ollama, summary)
            )
            spoken_at = (
                later_mention(first.spoken_at, second.spoken_at) or first.spoken_at
            )
            combined = first, second, timing, embedding, spoken_at

        snapshots = [anchor, *(review.peer for review in reviews)]
        placeholders = ", ".join("?" for _ in snapshots)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            current = {
                row[0]: Memory(*row)
                for row in connection.execute(
                    f"""
                    SELECT id, speaker, spoken_at, text, event_date, event_time, event_timezone
                    FROM memories
                    WHERE kind = 'episode' AND id IN ({placeholders})
                    """,
                    [memory.id for memory in snapshots],
                )
            }
            if any(current.get(memory.id) != memory for memory in snapshots):
                return False
            claimed = connection.execute(
                """
                UPDATE memories SET consolidation_pending = 0
                WHERE id = ? AND consolidation_pending = 1
                """,
                (anchor.id,),
            )
            if claimed.rowcount == 0:
                return False
            recorded = connection.executemany(
                """
                INSERT OR IGNORE INTO episode_pair_reviews (first_id, second_id, relationship)
                VALUES (?, ?, ?)
                """,
                [
                    (
                        min(anchor.id, review.peer.id),
                        max(anchor.id, review.peer.id),
                        review.relationship,
                    )
                    for review in reviews
                ],
            )
            if recorded.rowcount != len(reviews):
                connection.rollback()
                return False
            if combined is not None:
                first, second, timing, embedding, spoken_at = combined
                if spoken_at != first.spoken_at:
                    connection.execute(
                        "INSERT OR IGNORE INTO episode_mentions (memory_id, spoken_at) VALUES (?, ?)",
                        (first.id, first.spoken_at),
                    )
                self._absorb_episode(connection, first.id, second.id)
                connection.execute(
                    """
                    UPDATE memories SET consolidation_pending = 1, text = ?, spoken_at = ?,
                        event_date = ?, event_time = ?, event_timezone = ?
                    WHERE id = ?
                    """,
                    (
                        summary,
                        spoken_at,
                        timing.event_date,
                        timing.event_time,
                        timing.event_timezone,
                        first.id,
                    ),
                )
                connection.execute(
                    "DELETE FROM episode_mentions WHERE memory_id = ? AND spoken_at = ?",
                    (first.id, spoken_at),
                )
                if (
                    summary != first.text
                    or spoken_at != first.spoken_at
                    or timing != first.schedule
                ):
                    self._invalidate_episode_reviews(connection, first.id)
                if embedding is not None:
                    connection.execute(
                        """
                        UPDATE memories SET embedding_model = ?, embedding = ?
                        WHERE id = ?
                        """,
                        (
                            ollama.embedding_model,
                            json.dumps(embedding),
                            first.id,
                        ),
                    )
                    connection.execute(
                        "DELETE FROM memory_vectors WHERE memory_id = ?", (first.id,)
                    )
        return True

    @staticmethod
    def _absorb_episode(
        connection: sqlite3.Connection, retained_id: int, removed_id: int
    ) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_subject_links (subject_id, memory_id)
            SELECT subject_id, ? FROM memory_subject_links WHERE memory_id = ?
            """,
            (retained_id, removed_id),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO episode_mentions (memory_id, spoken_at)
            SELECT ?, spoken_at FROM memories WHERE id = ?
            UNION ALL
            SELECT ?, spoken_at FROM episode_mentions WHERE memory_id = ?
            """,
            (retained_id, removed_id, retained_id, removed_id),
        )
        connection.execute("DELETE FROM memories WHERE id = ?", (removed_id,))

    @staticmethod
    def _encode_document(
        ollama: Ollama, text: str, *, truncate: bool = False
    ) -> tuple[float, ...]:
        if ollama.embedding_model.split(":", 1)[0] == "embeddinggemma":
            text = f"title: none | text: {text}"
        elif "lfm2.5-embedding-350m" in ollama.embedding_model.casefold():
            text = f"document: {text}"
        return ollama.embed(text, truncate=True) if truncate else ollama.embed(text)

    def remember(
        self, ollama: Ollama, speaker: str, spoken_at: str, text: str
    ) -> Memory:
        if not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
            raise ValueError(
                f"Memory text must have 1 to {MAX_MEMORY_BYTES} UTF-8 bytes"
            )
        embedding = self._encode_document(ollama, text)
        timing = event_time_from_excerpt(text, spoken_at, self.zone)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            memory_id = self._next_memory_id(connection)
            connection.execute(
                """
                INSERT INTO memories (
                    id, speaker, spoken_at, text, embedding_model, embedding, kind,
                    event_date, event_time, event_timezone
                )
                VALUES (?, ?, ?, ?, ?, ?, 'manual', ?, ?, ?)
                """,
                (
                    memory_id,
                    speaker,
                    spoken_at,
                    text,
                    ollama.embedding_model,
                    json.dumps(embedding),
                    timing.event_date,
                    timing.event_time,
                    timing.event_timezone,
                ),
            )
        return Memory(
            memory_id,
            speaker,
            spoken_at,
            text,
            timing.event_date,
            timing.event_time,
            timing.event_timezone,
        )

    def search(
        self,
        ollama: Ollama,
        query: str,
        *,
        episodes_only: bool = False,
        date_filter: DateFilter | None = None,
        consolidation_anchor: int | None = None,
        include_profile: bool = False,
        sources_only: bool = False,
    ) -> list[Match]:
        constraints = ""
        parameters: list[str | bool | int] = [
            ollama.embedding_model,
            ollama.embedding_model,
            episodes_only,
            include_profile,
            sources_only,
            sources_only,
        ]
        if date_filter is not None and date_filter.basis == "event":
            constraints = "AND m.event_date = ?"
            parameters.append(date_filter.day.isoformat())
        elif date_filter is not None:
            constraints = """
                AND (
                    julianday(m.spoken_at) >= julianday(?)
                    AND julianday(m.spoken_at) < julianday(?)
                    OR EXISTS (
                        SELECT 1 FROM episode_mentions AS mention
                        WHERE mention.memory_id = m.id
                          AND julianday(mention.spoken_at) >= julianday(?)
                          AND julianday(mention.spoken_at) < julianday(?)
                    )
                )
                """
            try:
                bounds = date_filter.utc_bounds()
            except OverflowError:
                return []
            parameters.extend((*bounds, *bounds))
        if consolidation_anchor is not None:
            constraints += """
                AND m.id != ? AND NOT EXISTS (
                    SELECT 1 FROM episode_pair_reviews AS review
                    WHERE review.first_id = MIN(m.id, ?) AND review.second_id = MAX(m.id, ?)
                )
                """
            parameters.extend([consolidation_anchor] * 3)
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                f"""
                SELECT m.id, m.speaker, m.spoken_at, m.text,
                       m.event_date, m.event_time, m.event_timezone,
                       CASE WHEN m.embedding_model = ? THEN m.embedding ELSE v.embedding END,
                       m.kind, subject.name, subject.id
                FROM memories AS m
                LEFT JOIN memory_vectors AS v ON v.memory_id = m.id AND v.embedding_model = ?
                LEFT JOIN memory_subjects AS subject ON m.kind = 'profile' AND subject.id = m.profile_subject_id
                WHERE (? = 0 OR m.kind = 'episode')
                  AND (
                    ((m.kind IN ('manual', 'episode') OR (? AND m.kind = 'profile')) AND NOT ?)
                    OR (m.kind = 'source' AND ?)
                  )
                {constraints}
                ORDER BY m.id
                """,
                parameters,
            ).fetchall()
        if not rows:
            return []
        if ollama.embedding_model.split(":", 1)[0] == "embeddinggemma":
            query = f"task: search result | query: {query}"
        elif "lfm2.5-embedding-350m" in ollama.embedding_model.casefold():
            query = f"query: {query}"
        vector = ollama.embed(query)
        matches = []
        for (
            memory_id,
            speaker,
            spoken_at,
            text,
            event_date,
            event_time,
            event_timezone,
            embedding,
            kind,
            subject_name,
            subject_id,
        ) in rows:
            document = (
                f"{subject_name} ({kind})\n{text}" if subject_id is not None else text
            )
            if embedding is None:
                stored = self._encode_document(
                    ollama, document, truncate=subject_id is not None
                )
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
            memory = Memory(
                memory_id,
                speaker,
                spoken_at,
                document,
                event_date,
                event_time,
                event_timezone,
            )
            reference = f"{subject_name}.{kind}" if subject_id is not None else None
            matches.append(Match(memory, score, reference, subject_id))
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches
