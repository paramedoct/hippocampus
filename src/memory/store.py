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

from conversation.context import RECENT_TURNS
from memory.migration import (
    consolidate_entity_records,
    migrate_memories,
    migrate_passages,
)
from memory.revision import _words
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
                """CREATE TABLE IF NOT EXISTS note_mentions (
                    note_id INTEGER NOT NULL REFERENCES memory_notes(id) ON DELETE CASCADE,
                    spoken_at TEXT NOT NULL, PRIMARY KEY (note_id, spoken_at)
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
            connection.execute("""INSERT OR IGNORE INTO archived_turns(id,text,spoken_at,assistant_text)
                SELECT id, text, spoken_at, assistant_text FROM memory_queue""")
            consolidate_entity_records(connection)
            self._fts = self._init_search(connection)
            connection.execute("""CREATE TABLE IF NOT EXISTS note_sources (
                note_id INTEGER NOT NULL REFERENCES memory_notes(id) ON DELETE CASCADE,
                turn_id INTEGER NOT NULL REFERENCES archived_turns(id),
                PRIMARY KEY(note_id, turn_id))""")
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
                if (
                    write
                    and connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='pending_terms'"
                    ).fetchone()
                ):
                    self._index_changes(connection)
        finally:
            connection.close()

    @staticmethod
    def _index_changes(db: sqlite3.Connection) -> None:
        for key, text in db.execute(
            "SELECT id,text FROM memory_notes WHERE id IN (SELECT id FROM pending_terms)"
        ):
            db.execute("DELETE FROM memory_terms WHERE note_id=?", (key,))
            db.executemany(
                "INSERT INTO memory_terms VALUES (?,?)",
                ((word, key) for word in _words(text)),
            )
        db.execute("DELETE FROM pending_terms")

    def passage_candidates(self, text: str) -> list[Memory]:
        with self._connection() as db:
            rows = db.execute(
                f"""SELECT {_COLUMNS} FROM memory_notes WHERE id IN (
                    SELECT id FROM memory_notes WHERE text=?
                    UNION SELECT note_id FROM memory_terms
                    WHERE term IN (SELECT value FROM json_each(?))
                    GROUP BY note_id HAVING count(*) >= 2)
                    ORDER BY spoken_at DESC, id DESC""",
                (text, json.dumps(sorted(_words(text)))),
            )
            return [Memory(*row) for row in rows]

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
        spoken_at: str | None = None,
    ) -> None:
        answered_at = datetime.now(timezone.utc).isoformat()
        spoken_at = spoken_at or answered_at
        with self._connection(write=True) as connection:
            earlier = connection.execute(
                """SELECT id, user_text, spoken_at FROM conversation_turns
                WHERE spoken_at IS NOT NULL ORDER BY id DESC LIMIT ?""",
                (RECENT_TURNS,),
            ).fetchall()
            queued = connection.execute(
                """INSERT INTO memory_queue (text, spoken_at, context, ready, assistant_text)
                VALUES (?, ?, ?, 0, ?)""",
                (user_text, spoken_at, json.dumps(earlier[::-1]), assistant_text),
            )
            connection.execute(
                """INSERT INTO conversation_turns (id, user_text, assistant_text, spoken_at, recalled)
                VALUES (?, ?, ?, ?, ?)""",
                (queued.lastrowid, user_text, assistant_text, spoken_at, recalled),
            )
            connection.execute(
                "INSERT INTO archived_turns VALUES (?, ?, ?, ?, ?)",
                (queued.lastrowid, user_text, spoken_at, assistant_text, answered_at),
            )
            self._prune_history(connection)

    def archived_turns(self, ids: Sequence[int]) -> list[tuple[SourceTurn, str | None]]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT id, text, spoken_at, assistant_text,assistant_spoken_at
                FROM archived_turns WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id""",
                (json.dumps(list(ids)),),
            )
            return [
                (SourceTurn(row[0], row[1], row[2], row[-1]), row[3]) for row in rows
            ]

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
        self,
    ) -> tuple[list[tuple[SourceTurn, str | None]], list[SourceTurn] | None]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT id, text, spoken_at, assistant_text, conversation_id, context,
                (SELECT assistant_spoken_at FROM archived_turns WHERE id=memory_queue.id)
                FROM memory_queue
                WHERE ready = 1 AND COALESCE(conversation_id, id) = (
                    SELECT COALESCE(conversation_id, id) FROM memory_queue
                    WHERE ready = 1 ORDER BY id LIMIT 1
                )
                ORDER BY id"""
            ).fetchall()
        earlier = None
        if rows and rows[0][4] is None:
            earlier = [SourceTurn(*turn) for turn in json.loads(rows[0][5])]
        return [
            (SourceTurn(row[0], row[1], row[2], row[-1]), row[3]) for row in rows
        ], earlier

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
                LEFT JOIN passage_origin ON note_id=id
                WHERE ? IS NULL OR id IN (SELECT note_id FROM entity_notes WHERE entity_key = ?)
                ORDER BY spoken_at DESC, coalesce(document_id,id) DESC, id ASC""",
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

    def source_ids(self, note_id: int) -> tuple[int, ...]:
        with self._connection() as connection:
            return tuple(
                row[0]
                for row in connection.execute(
                    "SELECT turn_id FROM note_sources WHERE note_id=? ORDER BY turn_id",
                    (note_id,),
                )
            )

    def memory_version(self) -> int:
        with self._connection() as db:
            return int(db.execute("SELECT version FROM passage_schema").fetchone()[0])

    def finish_passages(
        self, batch: Sequence[SourceTurn], version: int, edits: Sequence[MemoryEdit]
    ) -> bool:
        return self.finish_turns(batch, version, edits)

    def finish_turns(
        self,
        batch: Sequence[SourceTurn],
        existing: Sequence[Memory] | int,
        edits: Sequence[MemoryEdit],
    ) -> bool:
        turns = {turn.id: turn for turn in batch}
        with self._connection(write=True) as connection:
            queued = connection.execute(
                "SELECT id FROM memory_queue WHERE ready = 1 ORDER BY id LIMIT ?",
                (len(batch),),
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
            connection.executemany(
                """INSERT OR IGNORE INTO archived_turns(id,text,spoken_at,assistant_text)
                SELECT id, text, spoken_at, assistant_text FROM memory_queue WHERE id=?""",
                ((i,) for i in turns),
            )
            for edit in edits:
                note_id = self._apply_edit(
                    connection, turns[edit.turn_id], edit, snapshots
                )
                if note_id is not None:
                    connection.executemany(
                        "INSERT OR IGNORE INTO note_sources VALUES (?, ?)",
                        ((note_id, turn_id) for turn_id in turns),
                    )
            connection.executemany(
                "DELETE FROM memory_queue WHERE id = ?", ((id_,) for id_ in turns)
            )
            connection.execute(
                "DELETE FROM entities WHERE name_key NOT IN (SELECT entity_key FROM entity_notes)"
            )
        return True

    def _apply_edit(
        self,
        connection: sqlite3.Connection,
        turn: SourceTurn,
        edit: MemoryEdit,
        snapshots: dict[int, Memory],
    ) -> int | None:
        if edit.action == "link":
            return snapshots[edit.memory_id].id
        if edit.action == "remove":
            connection.execute(
                "DELETE FROM memory_notes WHERE id = ?", (edit.memory_id,)
            )
            return None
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
            for other in edit.replaced_ids:
                if other == prior:
                    continue
                connection.execute(
                    "INSERT OR IGNORE INTO note_sources SELECT ?, turn_id FROM note_sources WHERE note_id=?",
                    (prior, other),
                )
                connection.execute(
                    "INSERT OR IGNORE INTO note_mentions SELECT ?, spoken_at FROM note_mentions WHERE note_id=?",
                    (prior, other),
                )
                connection.execute(
                    "INSERT OR IGNORE INTO note_mentions VALUES (?, ?)",
                    (prior, snapshots[other].spoken_at),
                )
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
            connection.execute(
                "INSERT OR IGNORE INTO note_mentions VALUES (?, ?)",
                (prior, previous.spoken_at),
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
                with self._connection() as connection:
                    start, end = date_filter.utc_bounds()
                    mentioned = {
                        row[0]
                        for row in connection.execute(
                            """SELECT note_id FROM note_mentions WHERE julianday(spoken_at) >= julianday(?)
                        AND julianday(spoken_at) < julianday(?)""",
                            (start, end),
                        )
                    }
                notes = [
                    note
                    for note in notes
                    if note.id in mentioned
                    or datetime.fromisoformat(note.spoken_at)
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
