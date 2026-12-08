from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone

from memory.types import USER_ENTITY, entity_key

_LEGACY_TABLES = (
    "memory_vectors",
    "episode_pair_reviews",
    "episode_mentions",
    "episode_candidates",
    "episode_progress",
    "profile_evidence",
    "profile_revisions",
    "profile_progress",
    "memory_subject_links",
    "episode_subjects",
    "memory_id_sequence",
    "memories",
    "memory_subjects",
    "conversation_boundaries",
    "conversation_boundary",
)


def migrate_memories(connection: sqlite3.Connection, history_limit: int) -> None:
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    history_columns = _columns(connection, "conversation_turns")
    if "spoken_at" not in history_columns:
        connection.execute("ALTER TABLE conversation_turns ADD COLUMN spoken_at TEXT")
    if "recalled" not in history_columns:
        connection.execute(
            "ALTER TABLE conversation_turns ADD COLUMN recalled INTEGER NOT NULL DEFAULT 0"
        )
    if "memories" not in tables:
        return

    subjects = (
        dict(connection.execute("SELECT id, name FROM memory_subjects"))
        if "memory_subjects" in tables
        else {}
    )
    names_by_note: dict[int, list[str]] = {}
    for table in ("memory_subject_links", "episode_subjects"):
        if table in tables:
            for subject_id, note_id in connection.execute(f"SELECT * FROM {table}"):
                if subject_id in subjects:
                    names_by_note.setdefault(note_id, []).append(subjects[subject_id])
    _copy_notes(connection, subjects, names_by_note)
    _copy_mentions(connection, tables)
    _queue_pending(connection, tables, history_limit)
    for table in _LEGACY_TABLES:
        if table in tables:
            connection.execute(f"DROP TABLE {table}")


def _copy_mentions(connection: sqlite3.Connection, tables: set[str]) -> None:
    if "episode_mentions" in tables:
        connection.execute(
            """INSERT OR IGNORE INTO note_mentions
            SELECT mention.memory_id, mention.spoken_at FROM episode_mentions AS mention
            JOIN memory_notes AS note ON note.id = mention.memory_id"""
        )
    if "merged_into" in _columns(connection, "memories"):
        connection.execute(
            """INSERT OR IGNORE INTO note_mentions
            SELECT retained.id, old.spoken_at FROM memories AS old
            JOIN memory_notes AS retained ON retained.id = old.merged_into
            WHERE old.spoken_at IS NOT NULL"""
        )
        if "episode_mentions" in tables:
            connection.execute(
                """INSERT OR IGNORE INTO note_mentions
                SELECT retained.id, mention.spoken_at FROM episode_mentions AS mention
                JOIN memories AS old ON old.id = mention.memory_id
                JOIN memory_notes AS retained ON retained.id = old.merged_into"""
            )


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _copy_notes(
    connection: sqlite3.Connection,
    subjects: dict[int, str],
    names_by_note: dict[int, list[str]],
) -> None:
    columns = _columns(connection, "memories")
    select = ", ".join(
        name if name in columns else "NULL"
        for name in (
            "kind",
            "profile_subject_id",
            "merged_into",
            "profile_key",
            "related_subject_id",
            "event_date",
            "event_time",
            "event_timezone",
        )
    )
    for (
        note_id,
        speaker,
        spoken_at,
        text,
        kind,
        subject_id,
        merged,
        profile_key,
        related_subject_id,
        day,
        time,
        zone,
    ) in connection.execute(
        f"SELECT id, speaker, spoken_at, text, {select} FROM memories ORDER BY id"
    ):
        if kind == "source" or merged is not None:
            continue
        names = names_by_note.get(note_id, []).copy()
        if (
            kind in ("profile", "fact", "preference", "impression")
            and subject_id in subjects
        ):
            names.append(subjects[subject_id])
        if related_subject_id in subjects:
            names.append(subjects[related_subject_id])
        if not names:
            names = [
                name
                for name in subjects.values()
                if entity_key(name) != entity_key(USER_ENTITY)
                and re.search(
                    r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE
                )
            ]
        if profile_key:
            text = f"{profile_key.replace('_', ' ').capitalize()}: {text}"
        connection.execute(
            "INSERT INTO memory_notes VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                note_id,
                speaker,
                spoken_at or datetime.now(timezone.utc).isoformat(),
                text,
                day,
                time,
                zone,
            ),
        )
        for name in names or [USER_ENTITY]:
            key = entity_key(name)
            connection.execute(
                "INSERT OR IGNORE INTO entities VALUES (?, ?)",
                (key, USER_ENTITY if key == entity_key(USER_ENTITY) else name),
            )
            connection.execute(
                "INSERT OR IGNORE INTO entity_notes VALUES (?, ?)", (key, note_id)
            )


def _queue_pending(
    connection: sqlite3.Connection, tables: set[str], history_limit: int
) -> None:
    boundary = 0
    if "conversation_boundary" in tables:
        row = connection.execute(
            "SELECT last_turn FROM conversation_boundary WHERE id = 1"
        ).fetchone()
        if row:
            boundary = int(row[0])
    cursor = 0
    if "profile_progress" in tables:
        row = connection.execute(
            "SELECT last_turn FROM profile_progress WHERE id = 1"
        ).fetchone()
        if row:
            cursor = int(row[0])
    pending = "turn.id > ?"
    if "episode_candidates" in tables:
        pending += " OR turn.id IN (SELECT turn_id FROM episode_candidates)"
    boundaries = (
        [
            row[0]
            for row in connection.execute(
                "SELECT last_turn FROM conversation_boundaries"
            )
        ]
        if "conversation_boundaries" in tables
        else [boundary]
    )
    for turn_id, text, spoken_at in connection.execute(
        f"SELECT id, user_text, spoken_at FROM conversation_turns AS turn WHERE {pending} ORDER BY id",
        (cursor,),
    ):
        preceding_boundary = max(
            (end for end in boundaries if end < turn_id), default=0
        )
        earlier = connection.execute(
            """SELECT id, user_text, spoken_at FROM conversation_turns
               WHERE id < ? AND id > ? AND spoken_at IS NOT NULL ORDER BY id DESC LIMIT ?""",
            (turn_id, preceding_boundary, history_limit),
        ).fetchall()
        connection.execute(
            "INSERT INTO memory_queue VALUES (?, ?, ?, ?)",
            (
                turn_id,
                text,
                spoken_at or datetime.now(timezone.utc).isoformat(),
                json.dumps(earlier[::-1]),
            ),
        )
    last_id = connection.execute(
        "SELECT COALESCE(MAX(id), 0) FROM conversation_turns"
    ).fetchone()[0]
    if last_id:
        updated = connection.execute(
            "UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = 'memory_queue'",
            (last_id,),
        )
        if not updated.rowcount:
            connection.execute(
                "INSERT INTO sqlite_sequence VALUES ('memory_queue', ?)", (last_id,)
            )
    connection.execute("DELETE FROM conversation_turns WHERE id <= ?", (boundary,))
