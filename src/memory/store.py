from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Literal

from conversation.context import RECALLED_MEMORY_PREFIX, RECENT_TURNS
from memory.migration import (
    consolidate_entity_records,
    copy_passage,
    migrate_memories,
    migrate_passages,
    retire_memory_sources,
)
from memory.temporal import (
    DATE_PATTERN,
    DateFilter,
    date_from_match,
    event_time_from_excerpt,
    memory_timezone,
    mentioned_weekdays,
)
from memory.types import (
    MAX_MEMORY_BYTES,
    USER_ENTITY,
    Match,
    Memory,
    MemoryEdit,
    SourceTurn,
    entity_key,
)
from ollama_client import Message, Ollama

_COLUMNS = "id, speaker, spoken_at, text, event_date, event_time, event_timezone"


class MemoryStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        self.zone = memory_timezone()
        database.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as connection:
            for statement in (
                """CREATE TABLE IF NOT EXISTS memory_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, speaker TEXT NOT NULL,
                    spoken_at TEXT NOT NULL, text TEXT NOT NULL,
                    event_date TEXT, event_time TEXT, event_timezone TEXT
                )""",
                """CREATE TABLE IF NOT EXISTS entities (
                    name_key TEXT PRIMARY KEY, name TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS entity_notes (
                    entity_key TEXT NOT NULL REFERENCES entities(name_key),
                    note_id INTEGER NOT NULL REFERENCES memory_notes(id) ON DELETE CASCADE,
                    PRIMARY KEY (entity_key, note_id)
                )""",
                """CREATE INDEX IF NOT EXISTS entity_notes_by_note ON entity_notes(note_id)""",
                """CREATE TABLE IF NOT EXISTS note_vectors (
                    note_id INTEGER NOT NULL REFERENCES memory_notes(id) ON DELETE CASCADE,
                    model TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY (note_id, model)
                )""",
                """CREATE TABLE IF NOT EXISTS passage_vectors (
                    note_id INTEGER NOT NULL REFERENCES memory_notes(id) ON DELETE CASCADE,
                    model TEXT NOT NULL, text TEXT NOT NULL, vector TEXT NOT NULL,
                    PRIMARY KEY (note_id, model, text)
                )""",
                """CREATE TABLE IF NOT EXISTS memory_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
                    spoken_at TEXT NOT NULL, context TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY, user_text TEXT NOT NULL, assistant_text TEXT NOT NULL,
                    spoken_at TEXT, recalled INTEGER NOT NULL DEFAULT 0
                )""",
            ):
                connection.execute(statement)
            connection.execute("DROP TRIGGER IF EXISTS clear_passage_vectors")
            connection.execute(
                """CREATE TRIGGER IF NOT EXISTS clear_rewritten_passage_vectors
                   AFTER UPDATE OF text ON memory_notes
                   WHEN old.text != new.text AND instr(new.text, old.text) = 0
                   BEGIN DELETE FROM passage_vectors WHERE note_id = old.id; END"""
            )
            migrate_memories(connection, RECENT_TURNS)
            queue_columns = {
                column[1]
                for column in connection.execute("PRAGMA table_info(memory_queue)")
            }
            if "recalled_context" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN recalled_context TEXT NOT NULL DEFAULT '[]'"
                )
            if "assistant_used_memory" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN assistant_used_memory INTEGER NOT NULL DEFAULT 0"
                )
            if "ready" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN ready INTEGER NOT NULL DEFAULT 1"
                )
            if "assistant_text" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN assistant_text TEXT"
                )
                connection.execute(
                    """UPDATE memory_queue SET assistant_text = (
                        SELECT assistant_text FROM conversation_turns
                        WHERE conversation_turns.id = memory_queue.id
                    ) WHERE ready = 0"""
                )
            if "conversation_id" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN conversation_id INTEGER"
                )
            if "consolidation_held" not in queue_columns:
                connection.execute(
                    "ALTER TABLE memory_queue ADD COLUMN consolidation_held INTEGER NOT NULL DEFAULT 0"
                )
            retire_memory_sources(connection)
            consolidate_entity_records(connection)
            self._fts = self._init_search(connection)
            migrate_passages(connection)
            self._prune_history(connection)

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _prune_history(connection: sqlite3.Connection) -> None:
        connection.execute(
            """DELETE FROM conversation_turns WHERE id IN (
                SELECT id FROM conversation_turns ORDER BY id DESC LIMIT -1 OFFSET ?
            )""",
            (RECENT_TURNS,),
        )

    def save_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        recalled: bool = False,
        recalled_context: Sequence[Message] = (),
        recalled_ids: Sequence[int] = (),
        assistant_used_memory: bool = False,
        spoken_at: str | None = None,
    ) -> int:
        if recalled_ids and len(recalled_ids) != len(recalled_context):
            raise ValueError("Each recalled message requires a source ID")
        # Keep source identity in the queue only, never in model messages.
        context = [
            {**message, "source_id": recalled_ids[i]} if recalled_ids else message
            for i, message in enumerate(recalled_context)
        ]
        answered_at = datetime.now(timezone.utc).isoformat()
        spoken_at = spoken_at or answered_at
        with self._connection(write=True) as connection:
            earlier = connection.execute(
                """SELECT id, user_text, spoken_at FROM conversation_turns
                WHERE spoken_at IS NOT NULL ORDER BY id DESC LIMIT ?""",
                (RECENT_TURNS,),
            ).fetchall()
            queued = connection.execute(
                """INSERT INTO memory_queue
                (text, spoken_at, context, ready, assistant_text, assistant_spoken_at,
                 assistant_used_memory, recalled_context)
                VALUES (?, ?, ?, 0, ?, ?, ?, ?)""",
                (
                    user_text,
                    spoken_at,
                    json.dumps(earlier[::-1]),
                    assistant_text,
                    answered_at,
                    assistant_used_memory,
                    json.dumps(context, ensure_ascii=False),
                ),
            )
            connection.execute(
                """INSERT INTO conversation_turns (user_text, assistant_text, spoken_at, recalled)
                VALUES (?, ?, ?, ?)""",
                (user_text, assistant_text, spoken_at, recalled),
            )
            self._prune_history(connection)
            assert queued.lastrowid is not None
            return queued.lastrowid

    def start_conversation(self) -> None:
        with self._connection(write=True) as connection:
            (conversation_id,) = connection.execute(
                "SELECT MIN(id) FROM memory_queue WHERE ready = 0"
            ).fetchone()
            connection.execute(
                "UPDATE memory_queue SET ready = 1, conversation_id = ? WHERE ready = 0",
                (conversation_id,),
            )
            connection.execute("DELETE FROM conversation_turns")

    def prepare_consolidation(
        self,
        conversation_id: int | None = None,
        turns: int | None = None,
        *,
        discard: bool = False,
    ) -> int | None:
        # Check the selection and act under one lock so new turns cannot be discarded.
        with self._connection(write=True) as db:
            first, count = db.execute(
                "SELECT MIN(id), COUNT(*) FROM memory_queue WHERE ready = 0"
            ).fetchone()
            if first is None or (
                conversation_id is not None and (first, count) != (conversation_id, turns)
            ):
                return None
            if discard:
                if conversation_id is None:
                    return None
                db.execute("DELETE FROM memory_queue WHERE ready = 0")
            else:
                db.execute(
                    "UPDATE memory_queue SET ready = 1, conversation_id = ? WHERE ready = 0",
                    (first,),
                )
            return int(first)

    def load_recent_messages(self, turn_limit: int) -> list[Message]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT user_text, assistant_text, recalled FROM conversation_turns
                ORDER BY id DESC LIMIT ?""",
                (turn_limit,),
            ).fetchall()
        return [
            {"role": role, "content": text}
            for user, assistant, recalled in reversed(rows)
            if not recalled
            for role, text in (("user", user), ("assistant", assistant))
        ]

    def pending_turn(self) -> tuple[list[SourceTurn], SourceTurn | None]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, text, spoken_at, context FROM memory_queue WHERE ready = 1 ORDER BY id LIMIT 1"
            ).fetchone()
        if row is None:
            return [], None
        return [SourceTurn(*turn) for turn in json.loads(row[3])], SourceTurn(*row[:3])

    def pending_conversation(
        self, *, include_held: bool = False, conversation_id: int | None = None,
    ) -> tuple[list[tuple[SourceTurn, str | None]], list[SourceTurn] | None]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT id, text, spoken_at, assistant_text, conversation_id, context,
                assistant_spoken_at, assistant_used_memory, recalled_context
                FROM memory_queue
                WHERE ready = 1 AND COALESCE(conversation_id, id) = (
                    SELECT COALESCE(conversation_id, id) FROM memory_queue
                    WHERE ready = 1 AND (consolidation_held = 0 OR ?)
                      AND (? IS NULL OR COALESCE(conversation_id, id) = ?)
                    ORDER BY id LIMIT 1
                )
                ORDER BY id""",
                (include_held, conversation_id, conversation_id),
            ).fetchall()
        earlier = None
        if rows and rows[0][4] is None:
            earlier = [SourceTurn(*turn) for turn in json.loads(rows[0][5])]
        return [
            (
                SourceTurn(
                    row[0], row[1], row[2], row[6], bool(row[7]), tuple(
                        Message(role=m["role"], content=m["content"])
                        for m in json.loads(row[8])
                    )
                ),
                row[3],
            )
            for row in rows
        ], earlier

    def consolidation_queue(self) -> list[dict[str, object]]:
        with self._connection() as db:
            rows = db.execute(
                """WITH jobs AS (
                   SELECT MIN(id) AS first_id, COUNT(*) AS turns, MIN(spoken_at) AS at,
                          MAX(consolidation_held) AS held, ready, MAX(id) AS last_id,
                          SUM(json_array_length(recalled_context)) AS recall
                   FROM memory_queue
                   GROUP BY ready, CASE WHEN ready = 0 THEN 0 ELSE COALESCE(conversation_id, id) END
                   )
                   SELECT first_id, turns, at, held, jobs.ready, recall,
                          substr(first.text, 1, 64), substr(last.text, 1, 240)
                   FROM jobs JOIN memory_queue first ON first.id = jobs.first_id
                   JOIN memory_queue last ON last.id = jobs.last_id
                   ORDER BY first_id"""
            ).fetchall()
        return [
            {"id": key, "turns": count, "recall_messages": recall, "spoken_at": at,
             "title": title, "preview": preview,
             "status": "collecting" if not ready else "held" if held else "queued"}
            for key, count, at, held, ready, recall, title, preview in rows
        ]

    def hold_conversation(self, conversation_id: int) -> bool:
        with self._connection(write=True) as db:
            result = db.execute(
                """UPDATE memory_queue SET consolidation_held = 1
                   WHERE ready = 1 AND COALESCE(conversation_id, id) = ?""",
                (conversation_id,),
            )
            return result.rowcount > 0

    def control_consolidation(self, conversation_id: int, action: str) -> bool:
        if action not in ("discard", "retry", "run"):
            raise ValueError("Invalid consolidation action")
        if action == "run":
            with self._connection() as db:
                return db.execute(
                    """SELECT 1 FROM memory_queue WHERE ready = 1 AND consolidation_held = 0
                       AND COALESCE(conversation_id, id) = ? LIMIT 1""",
                    (conversation_id,),
                ).fetchone() is not None
        statement = (
            "DELETE FROM memory_queue" if action == "discard"
            else "UPDATE memory_queue SET consolidation_held = 0"
        )
        with self._connection(write=True) as db:
            result = db.execute(
                statement + " WHERE ready = 1 AND COALESCE(conversation_id, id) = ?"
                + (" AND consolidation_held = 1" if action == "retry" else ""),
                (conversation_id,),
            )
            return result.rowcount > 0

    def notes(self, entity: str | None = None) -> list[Memory]:
        with self._connection() as connection:
            connection.execute("BEGIN")
            return self._notes(connection, entity)

    @staticmethod
    def _notes(
        connection: sqlite3.Connection, entity: str | None = None
    ) -> list[Memory]:
        associations: dict[int, list[str]] = {}
        for note_id, name in connection.execute(
            """SELECT link.note_id, entity.name FROM entity_notes AS link
            JOIN entities AS entity ON entity.name_key = link.entity_key
            ORDER BY entity.name_key"""
        ):
            associations.setdefault(note_id, []).append(name)
        rows = connection.execute(
            f"""SELECT {_COLUMNS} FROM memory_notes
                WHERE ? IS NULL OR id IN (SELECT note_id FROM entity_notes WHERE entity_key = ?)
                ORDER BY spoken_at DESC, id DESC""",
            (entity, entity_key(entity) if entity else None),
        )
        return [
            Memory(
                note_id,
                speaker,
                spoken_at,
                text,
                day,
                time,
                zone,
                tuple(associations.get(note_id, ())),
            )
            for note_id, speaker, spoken_at, text, day, time, zone in rows
        ]

    @staticmethod
    def _link(connection: sqlite3.Connection, note_id: int, name: str) -> None:
        key = entity_key(name)
        connection.execute(
            "INSERT OR IGNORE INTO entities VALUES (?, ?)",
            (
                key,
                USER_ENTITY
                if key == entity_key(USER_ENTITY)
                else " ".join(name.split()),
            ),
        )
        connection.execute("INSERT INTO entity_notes VALUES (?, ?)", (key, note_id))

    def memory_version(self) -> int:
        with self._connection() as db:
            return int(db.execute("SELECT version FROM passage_schema").fetchone()[0])

    def finish_passages(
        self,
        batch: Sequence[SourceTurn],
        version: int,
        edits: Sequence[MemoryEdit],
        *,
        saved: list[dict[str, object]] | None = None,
    ) -> bool:
        return self.finish_turns(batch, version, edits, saved=saved)

    def finish_turns(
        self,
        batch: Sequence[SourceTurn],
        existing: Sequence[Memory] | int,
        edits: Sequence[MemoryEdit],
        *,
        saved: list[dict[str, object]] | None = None,
    ) -> bool:
        applied = []
        turns = {turn.id: turn for turn in batch}
        with self._connection(write=True) as connection:
            queued = connection.execute(
                """SELECT id FROM memory_queue WHERE ready = 1 AND consolidation_held = 0
                   AND id IN (SELECT value FROM json_each(?)) ORDER BY id""",
                (json.dumps(list(turns)),),
            ).fetchall()
            if [row[0] for row in queued] != list(turns):
                return False
            if isinstance(existing, int):
                version = connection.execute(
                    "SELECT version FROM passage_schema"
                ).fetchone()[0]
                if version != existing:
                    return False
                targets = {key for edit in edits for key in edit.replaced_ids}
                targets.update(edit.memory_id for edit in edits if edit.memory_id)
                rows = connection.execute(
                    f"SELECT {_COLUMNS} FROM memory_notes WHERE id IN (SELECT value FROM json_each(?))",
                    (json.dumps(sorted(targets)),),
                )
                snapshots = {row[0]: Memory(*row) for row in rows}
            else:
                if list(existing) != self._notes(connection):
                    return False
                snapshots = {note.id: note for note in existing}
            for edit in edits:
                key = self._apply_edit(connection, turns[edit.turn_id], edit, snapshots)
                if saved is not None:
                    applied.append({**edit.describe(), "id": key})
            if isinstance(existing, int) and any(
                edit.action == "add" and edit.text.strip() for edit in edits
            ):
                # Match both identity and snapshot. Legacy messages have no source ID.
                connection.execute(
                    """DELETE FROM memory_notes WHERE id IN (
                        SELECT n.id FROM memory_queue AS q
                        JOIN json_each(q.recalled_context) AS m
                        JOIN memory_notes AS n ON n.id = json_extract(m.value, '$.source_id')
                        WHERE q.id IN (SELECT value FROM json_each(?))
                          AND json_extract(m.value, '$.role') = 'system'
                          AND json_extract(m.value, '$.content') = ? || n.text
                    )""",
                    (json.dumps(list(turns)), RECALLED_MEMORY_PREFIX),
                )
            connection.executemany(
                "DELETE FROM memory_queue WHERE id = ?", ((id_,) for id_ in turns)
            )
            connection.execute(
                "DELETE FROM entities WHERE name_key NOT IN (SELECT entity_key FROM entity_notes)"
            )
        if saved is not None:
            saved.extend(applied)
        return True

    def _apply_edit(
        self,
        connection: sqlite3.Connection,
        turn: SourceTurn,
        edit: MemoryEdit,
        snapshots: dict[int, Memory],
    ) -> int:
        if edit.action == "remove":
            connection.execute(
                "DELETE FROM memory_notes WHERE id = ?", (edit.memory_id,)
            )
            return edit.memory_id
        entity = edit.entities[0] if edit.entities else None
        prior = edit.memory_id if edit.action == "replace" else None
        if prior is None and entity:
            link = connection.execute(
                "SELECT note_id FROM entity_notes WHERE entity_key = ?",
                (entity_key(entity),),
            ).fetchone()
            if link is not None:
                raise ValueError("An existing entity must be updated in place")
        fields = (
            turn.spoken_at,
            edit.text,
            edit.schedule.event_date,
            edit.schedule.event_time,
            edit.schedule.event_timezone,
        )
        if prior is not None:
            previous = snapshots[prior]
            for line in edit.split_off:
                child = copy_passage(connection, prior, line)
                timing = event_time_from_excerpt(line, previous.spoken_at, self.zone)
                connection.execute(
                    "UPDATE memory_notes SET event_date=?, event_time=?, event_timezone=? WHERE id=?",
                    (
                        timing.event_date,
                        timing.event_time,
                        timing.event_timezone,
                        child,
                    ),
                )
            for other in edit.replaced_ids:
                if other == prior:
                    continue
                connection.execute(
                    "INSERT OR IGNORE INTO entity_notes SELECT entity_key, ? FROM entity_notes WHERE note_id = ?",
                    (prior, other),
                )
                connection.execute("DELETE FROM memory_notes WHERE id=?", (other,))
            if entity and edit.entities != previous.entities:
                raise ValueError("An entity record cannot be reassigned")
            connection.execute(
                """UPDATE memory_notes SET spoken_at = ?, text = ?, event_date = ?,
                    event_time = ?, event_timezone = ? WHERE id = ?""",
                (*fields, prior),
            )
            if previous.text != edit.text:
                connection.execute(
                    "DELETE FROM note_vectors WHERE note_id = ?", (prior,)
                )
            return prior
        inserted = connection.execute(
            """INSERT INTO memory_notes (speaker, spoken_at, text, event_date, event_time, event_timezone)
            VALUES ('user', ?, ?, ?, ?, ?)""",
            fields,
        )
        assert inserted.lastrowid is not None
        if entity:
            self._link(connection, inserted.lastrowid, entity)
        return inserted.lastrowid

    def memory_inventory(self) -> dict[str, int]:
        with self._connection() as connection:
            return dict(
                connection.execute(
                    """SELECT entity.name, COUNT(*) FROM entities AS entity
                JOIN entity_notes AS link ON link.entity_key = entity.name_key GROUP BY entity.name_key"""
                )
            )

    def memory_records(self) -> list[dict[str, object]]:
        return [asdict(note) for note in self.notes()]

    @staticmethod
    def _exclude_pending(db: sqlite3.Connection, text: str) -> None:
        # Do not restore a manually changed passage on a stale batch retry.
        db.execute(
            """INSERT OR IGNORE INTO excluded_passages
               SELECT max(id), ? FROM memory_queue WHERE ready=1
               GROUP BY coalesce(conversation_id,id)""",
            (sha256(text.encode()).digest(),),
        )

    def filter_pending(self, turn_id: int, passages: list[str]) -> list[str]:
        with self._connection() as db:
            blocked = {
                row[0]
                for row in db.execute(
                    "SELECT digest FROM excluded_passages WHERE turn_id=?", (turn_id,)
                )
            }
        if not blocked:
            return passages
        return [
            text for text in passages if sha256(text.encode()).digest() not in blocked
        ]

    def edit_memory(
        self, memory_id: int, text: str, original: str
    ) -> Memory | Literal["missing", "conflict"]:
        text = text.strip()
        if not text:
            raise ValueError("Memory text cannot be empty.")
        with self._connection(write=True) as connection:
            row = connection.execute(
                "SELECT text, spoken_at FROM memory_notes WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return "missing"
            if row[0] != original:
                return "conflict"
            if row[0] != text:
                self._exclude_pending(connection, row[0])
                timing = event_time_from_excerpt(text, row[1], self.zone)
                connection.execute(
                    """UPDATE memory_notes SET text = ?, event_date = ?, event_time = ?,
                        event_timezone = ? WHERE id = ?""",
                    (
                        text,
                        timing.event_date,
                        timing.event_time,
                        timing.event_timezone,
                        memory_id,
                    ),
                )
                connection.execute(
                    "DELETE FROM note_vectors WHERE note_id = ?", (memory_id,)
                )
            return next(
                note for note in self._notes(connection) if note.id == memory_id
            )

    def delete_memory(self, memory_id: int) -> bool:
        with self._connection(write=True) as connection:
            row = connection.execute(
                "SELECT text FROM memory_notes WHERE id=?", (memory_id,)
            ).fetchone()
            if row is None:
                return False
            self._exclude_pending(connection, row[0])
            result = connection.execute(
                "DELETE FROM memory_notes WHERE id = ?", (memory_id,)
            )
            connection.execute(
                "DELETE FROM entities WHERE name_key NOT IN (SELECT entity_key FROM entity_notes)"
            )
            return result.rowcount == 1

    @staticmethod
    def _document_input(model: str, text: str) -> str:
        if model.split(":", 1)[0] == "embeddinggemma":
            return f"title: none | text: {text}"
        if "lfm2.5-embedding-350m" in model.casefold():
            return f"document: {text}"
        return text

    def _encode_document(self, ollama: Ollama, text: str) -> tuple[float, ...]:
        return ollama.embed(self._document_input(ollama.embedding_model, text))

    @staticmethod
    def _query_input(model: str, query: str) -> str:
        if model.split(":", 1)[0] == "embeddinggemma":
            return f"task: search result | query: {query}"
        if "lfm2.5-embedding-350m" in model.casefold():
            return f"query: {query}"
        return query

    def score_passages(
        self, ollama: Ollama, query: str, passages: Sequence[tuple[Memory, str]]
    ) -> list[float]:
        model = ollama.embedding_model
        with self._connection() as connection:
            cached = {
                (note_id, text): json.loads(vector)
                for note_id, text, vector in connection.execute(
                    "SELECT note_id, text, vector FROM passage_vectors WHERE model = ?",
                    (model,),
                )
            }
        missing = {
            (note.id, text): note.text
            for note, text in passages
            if (note.id, text) not in cached
        }
        query_vector = ollama.embed(self._query_input(model, query))
        items = list(missing.items())
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            vectors = ollama.embed_many(
                [self._document_input(model, text) for (_, text), _ in batch]
            )
            with self._connection(write=True) as connection:
                for ((note_id, text), original), vector in zip(
                    batch, vectors, strict=True
                ):
                    cached[note_id, text] = vector
                    connection.execute(
                        """INSERT OR IGNORE INTO passage_vectors
                           SELECT id, ?, ?, ? FROM memory_notes WHERE id = ? AND text = ?""",
                        (model, text, json.dumps(vector), note_id, original),
                    )
        return [
            math.fsum(
                a * b for a, b in zip(cached[note.id, text], query_vector, strict=True)
            )
            for note, text in passages
        ]

    def remember(
        self,
        ollama: Ollama,
        speaker: str,
        spoken_at: str,
        text: str,
        *,
        entities: Sequence[str] = (USER_ENTITY,),
    ) -> Memory:
        if not text.strip() or len(text.encode()) > MAX_MEMORY_BYTES:
            raise ValueError("Invalid memory text")
        names = {entity_key(name): name for name in entities if entity_key(name)} or {
            "user": USER_ENTITY
        }
        with self._connection(write=True) as connection:
            output = []
            turn = SourceTurn(0, text, spoken_at)
            for entity in names.values():
                notes = self._notes(connection, entity)
                previous = notes[0] if notes else None
                combined = "\n".join(
                    dict.fromkeys(
                        [*(previous.text.splitlines() if previous else []), text]
                    )
                )
                timing = event_time_from_excerpt(combined, spoken_at, self.zone)
                edit = MemoryEdit(
                    "replace" if previous else "add",
                    0,
                    previous.id if previous else 0,
                    combined,
                    (entity,),
                    timing,
                )
                self._apply_edit(
                    connection, turn, edit, {previous.id: previous} if previous else {}
                )
                note = self._notes(connection, entity)[0]
                if not previous and speaker != "user":
                    connection.execute(
                        "UPDATE memory_notes SET speaker = ? WHERE id = ?",
                        (speaker, note.id),
                    )
                    note = self._notes(connection, entity)[0]
                embedding = self._encode_document(ollama, note.text)
                connection.execute(
                    "INSERT OR REPLACE INTO note_vectors VALUES (?, ?, ?)",
                    (note.id, ollama.embedding_model, json.dumps(embedding)),
                )
                output.append(note)
            return output[0]

    @staticmethod
    def _init_search(connection: sqlite3.Connection) -> bool:
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='note_fts'"
        ).fetchone():
            return True
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE note_fts USING fts5(text, tokenize='trigram')"
            )
        except sqlite3.OperationalError as error:
            if "tokenizer" in str(error) or "no such module" in str(error):
                return False
            raise
        connection.execute(
            "INSERT INTO note_fts(rowid,text) SELECT id,text FROM memory_notes"
        )
        for action, body in (
            ("INSERT", "INSERT INTO note_fts(rowid,text) VALUES(new.id,new.text)"),
            ("UPDATE OF text", "UPDATE note_fts SET text=new.text WHERE rowid=old.id"),
            ("DELETE", "DELETE FROM note_fts WHERE rowid=old.id"),
        ):
            connection.execute(
                f"CREATE TRIGGER note_fts_{action.split()[0]} AFTER {action} ON memory_notes BEGIN {body}; END"
            )
        return True

    def text_matches(self, query: str) -> list[Memory]:
        if not query.strip():
            return []
        with self._connection() as db:
            if self._fts and len(query) >= 3:
                literal = '"' + query.replace('"', '""') + '"'
                rows = db.execute(
                    f"SELECT {_COLUMNS} FROM memory_notes WHERE id IN (SELECT rowid FROM note_fts WHERE note_fts MATCH ?) ORDER BY spoken_at DESC,id DESC",
                    (literal,),
                )
            else:
                rows = db.execute(
                    f"SELECT {_COLUMNS} FROM memory_notes WHERE instr(lower(text),lower(?)) ORDER BY spoken_at DESC,id DESC",
                    (query,),
                )
            return [Memory(*row) for row in rows]

    def search(
        self,
        ollama: Ollama,
        query: str,
        *,
        date_filter: DateFilter | None = None,
        entity: str | None = None,
        weekdays: set[str] | None = None,
    ) -> list[Match]:
        notes = self.notes(entity)
        if date_filter is not None:
            key = date_filter.day.isoformat()
            if date_filter.basis == "event":
                notes = [
                    note
                    for note in notes
                    if note.event_date == key
                    or any(
                        date_from_match(match, None) == date_filter.day
                        for match in DATE_PATTERN.finditer(note.text)
                    )
                ]
            else:
                notes = [
                    note
                    for note in notes
                    if datetime.fromisoformat(note.spoken_at)
                    .astimezone(date_filter.zone)
                    .date()
                    == date_filter.day
                ]
        if weekdays:
            notes = [note for note in notes if weekdays & mentioned_weekdays(note.text)]
        if not notes:
            return []
        with self._connection() as connection:
            embeddings = dict(
                connection.execute(
                    "SELECT note_id, vector FROM note_vectors WHERE model = ?",
                    (ollama.embedding_model,),
                )
            )
        query_vector = ollama.embed(self._query_input(ollama.embedding_model, query))
        matches = []
        for note in notes:
            cached = embeddings.get(note.id)
            stored = (
                json.loads(cached)
                if cached is not None
                else self._encode_document(ollama, note.text)
            )
            if cached is None:
                with self._connection(write=True) as connection:
                    connection.execute(
                        """INSERT OR IGNORE INTO note_vectors
                        SELECT id, ?, ? FROM memory_notes WHERE id = ? AND text = ?""",
                        (
                            ollama.embedding_model,
                            json.dumps(stored),
                            note.id,
                            note.text,
                        ),
                    )
            score = math.fsum(a * b for a, b in zip(stored, query_vector, strict=True))
            matches.append(Match(note, score, ", ".join(note.entities) or None))
        return sorted(matches, key=lambda match: (-match.score, match.memory.id))
