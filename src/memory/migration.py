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
    connection.execute("""CREATE TABLE IF NOT EXISTS archived_turns (
        id INTEGER PRIMARY KEY, text TEXT NOT NULL, spoken_at TEXT NOT NULL,
        assistant_text TEXT)""")
    if "assistant_spoken_at" not in _columns(connection, "archived_turns"):
        connection.execute(
            "ALTER TABLE archived_turns ADD COLUMN assistant_spoken_at TEXT"
        )
    connection.execute("""INSERT OR IGNORE INTO archived_turns(id,text,spoken_at,assistant_text)
        SELECT id, user_text, spoken_at, assistant_text FROM conversation_turns
        WHERE spoken_at IS NOT NULL""")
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
            "INSERT INTO memory_queue (id, text, spoken_at, context) VALUES (?, ?, ?, ?)",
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


def consolidate_entity_records(connection: sqlite3.Connection) -> None:
    """Rebuild the old many-to-many links once, preserving each entity's text."""
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'one_record_per_entity'"
    ).fetchone():
        return

    rows = connection.execute(
        """SELECT link.entity_key, note.id, note.speaker, note.spoken_at, note.text,
                  note.event_date, note.event_time, note.event_timezone
        FROM entity_notes AS link JOIN memory_notes AS note ON note.id = link.note_id
        ORDER BY link.entity_key, note.id"""
    ).fetchall()
    by_entity: dict[str, list[int]] = {}
    text_by_id: dict[int, str] = {}
    for key, note_id, _, _, text, *_ in rows:
        by_entity.setdefault(key, []).append(note_id)
        text_by_id[note_id] = text
    details = {row[1]: row[2:] for row in rows}
    mentions: dict[int, list[str]] = {}
    for note_id, spoken_at in connection.execute(
        "SELECT note_id, spoken_at FROM note_mentions"
    ):
        mentions.setdefault(note_id, []).append(spoken_at)

    connection.execute("DELETE FROM entity_notes")
    used: set[int] = set()
    for key, ids in by_entity.items():
        primary = next((note_id for note_id in ids if note_id not in used), None)
        latest = max(ids, key=lambda note_id: (details[note_id][1], note_id))
        speaker, spoken_at, _, day, time, zone = details[latest]
        parts = []
        for note_id in ids:
            text = text_by_id[note_id]
            event_day, event_time = details[note_id][3:5]
            if len(ids) > 1 and event_day and event_day not in text:
                text += f" ({event_day}{' ' + event_time if event_time else ''})"
            parts.append(text)
        combined = "\n".join(dict.fromkeys(parts))
        if primary is None:
            inserted = connection.execute(
                """INSERT INTO memory_notes (speaker, spoken_at, text, event_date, event_time, event_timezone)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (speaker, spoken_at, combined, day, time, zone),
            )
            assert inserted.lastrowid is not None
            primary = inserted.lastrowid
        else:
            connection.execute(
                """UPDATE memory_notes SET speaker = ?, spoken_at = ?, text = ?,
                    event_date = ?, event_time = ?, event_timezone = ? WHERE id = ?""",
                (speaker, spoken_at, combined, day, time, zone, primary),
            )
            if combined != text_by_id[primary]:
                connection.execute(
                    "DELETE FROM note_vectors WHERE note_id = ?", (primary,)
                )
        used.add(primary)
        connection.execute("INSERT INTO entity_notes VALUES (?, ?)", (key, primary))
        connection.executemany(
            "INSERT OR IGNORE INTO note_mentions VALUES (?, ?)",
            (
                (primary, stamp)
                for note_id in ids
                for stamp in [details[note_id][1], *mentions.get(note_id, ())]
            ),
        )

    connection.execute(
        "DELETE FROM memory_notes WHERE id NOT IN (SELECT note_id FROM entity_notes)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX one_record_per_entity ON entity_notes(entity_key)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX one_entity_per_record ON entity_notes(note_id)"
    )


def migrate_passages(connection: sqlite3.Connection) -> None:
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='passage_schema'"
    ).fetchone():
        return
    connection.execute("DROP TRIGGER IF EXISTS one_memory_document")
    connection.execute("""CREATE TABLE IF NOT EXISTS passage_origin(
        note_id INTEGER PRIMARY KEY REFERENCES memory_notes(id) ON DELETE CASCADE,
        document_id INTEGER NOT NULL)""")
    connection.execute("""CREATE TABLE IF NOT EXISTS excluded_passages(
        turn_id INTEGER REFERENCES memory_queue(id) ON DELETE CASCADE,
        digest BLOB NOT NULL, PRIMARY KEY(turn_id, digest))""")
    connection.execute("CREATE TABLE passage_schema(version INTEGER NOT NULL)")
    connection.execute("INSERT INTO passage_schema VALUES(0)")
    connection.execute("CREATE INDEX IF NOT EXISTS memory_text ON memory_notes(text)")
    connection.execute("""CREATE TABLE IF NOT EXISTS memory_terms(
        term TEXT NOT NULL, note_id INTEGER REFERENCES memory_notes(id) ON DELETE CASCADE,
        PRIMARY KEY(term, note_id))""")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS terms_by_note ON memory_terms(note_id)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS pending_terms(id INTEGER PRIMARY KEY)"
    )
    for action in ("INSERT", "UPDATE", "DELETE"):
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS version_{action}
            AFTER {action} ON memory_notes BEGIN
            UPDATE passage_schema SET version=version+1;
            END""")
    for action in ("INSERT", "UPDATE"):
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS terms_{action}
            AFTER {action} ON memory_notes BEGIN
            INSERT OR IGNORE INTO pending_terms VALUES(new.id);
            END""")
    connection.execute(
        "INSERT OR IGNORE INTO pending_terms SELECT id FROM memory_notes"
    )
    documents = connection.execute("SELECT id, text FROM memory_notes").fetchall()
    for key, text in documents:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or lines == [text]:
            continue
        connection.execute("UPDATE memory_notes SET text=? WHERE id=?", (lines[0], key))
        for table in ("note_vectors", "passage_vectors"):
            connection.execute(f"DELETE FROM {table} WHERE note_id=?", (key,))
        for line in lines[1:]:
            child = connection.execute(
                """INSERT INTO memory_notes(speaker, spoken_at, text, event_date,
                   event_time, event_timezone)
                   SELECT speaker, spoken_at, ?, event_date, event_time, event_timezone
                   FROM memory_notes WHERE id=?""",
                (line, key),
            ).lastrowid
            connection.execute("INSERT INTO passage_origin VALUES(?,?)", (child, key))
            for table, column in (
                ("note_sources", "turn_id"),
                ("note_mentions", "spoken_at"),
            ):
                connection.execute(
                    f"INSERT INTO {table} SELECT ?, {column} FROM {table} WHERE note_id=?",
                    (child, key),
                )
