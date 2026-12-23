from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory import MemoryStore
from memory.recall.service import respond_with_memory
from ollama_client import Ollama, Reply


class EntityMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "memory.sqlite3"
        self.store = MemoryStore(self.path)
        self.ollama = Ollama("http://localhost", "chat", "embed", 1)

    def test_queue_survives_restart_and_is_consumed_even_when_nothing_learned(
        self,
    ) -> None:
        self.store.save_turn("I was talking to my friend John.", "Okay.")
        self.store.save_turn("He'll visit to my house, in suwon.", "Okay.")
        self.store.start_conversation()
        self.store.save_turn("Hello.", "Hi.")
        store = MemoryStore(self.path)
        earlier, first = store.pending_turn()
        assert first is not None
        self.assertEqual(earlier, [])
        self.assertTrue(store.finish_turns([first], [], []))
        earlier, second = store.pending_turn()
        assert second is not None
        self.assertEqual(earlier, [first])
        self.assertTrue(store.finish_turns([second], [], []))
        self.assertEqual(store.pending_turn(), ([], None))
        self.assertEqual(store.notes(), [])
        self.assertEqual(
            [message["content"] for message in store.load_recent_messages(3)],
            ["Hello.", "Hi."],
        )

    def test_entity_overview_only_includes_notes_linked_to_that_entity(self) -> None:
        facts = {
            "Mira": "Mira works as a vet.",
            "Felix": "Felix works as a photographer.",
            "Hana": "Hana works as a baker.",
            "Orchid": "Orchid has 32 GB of memory.",
            "Raspberry Pi": "The Raspberry Pi is beside the router.",
            "VPN Server": "The VPN Server is hosted in Seoul.",
        }
        with patch.object(Ollama, "embed", return_value=(1.0, 0.0)):
            for entity, text in facts.items():
                self.store.remember(
                    self.ollama, "user", "2026-01-01", text, entities=(entity,)
                )
        for entity, text in facts.items():
            with (
                self.subTest(entity=entity),
                patch.object(Ollama, "chat", return_value=Reply(text, None)) as chat,
            ):
                reply, used_memory = respond_with_memory(
                    self.ollama,
                    self.store,
                    [],
                    f"What do you remember about {entity}?",
                    0.5,
                    0.05,
                )
                self.assertTrue(used_memory)
                self.assertEqual(reply.text, text)
                self.assertTrue(chat.call_args.args[0][0]["content"].endswith(text))
                self.assertNotIn("tool_result", chat.call_args.kwargs)

    def test_trimmed_dialogue_is_queued_only_after_new_chat(self) -> None:
        for index in range(6):
            self.store.save_turn(f"Turn {index}", "Okay.")
        self.assertEqual(self.store.pending_turn(), ([], None))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM memory_queue").fetchone()[0], 6
            )
            self.assertEqual(
                db.execute(
                    "SELECT user_text FROM conversation_turns ORDER BY id"
                ).fetchall(),
                [("Turn 3",), ("Turn 4",), ("Turn 5",)],
            )

        self.store.start_conversation()
        self.store.save_turn("Another conversation", "Another reply")
        self.store.start_conversation()
        store = MemoryStore(self.path)
        first, legacy_context = store.pending_conversation()
        self.assertIsNone(legacy_context)
        self.assertEqual(
            [(turn.text, reply) for turn, reply in first],
            [(f"Turn {index}", "Okay.") for index in range(6)],
        )
        self.assertTrue(store.finish_turns([turn for turn, _ in first], [], []))
        second, legacy_context = store.pending_conversation()
        self.assertIsNone(legacy_context)
        self.assertEqual(
            [(turn.text, reply) for turn, reply in second],
            [("Another conversation", "Another reply")],
        )
        self.assertTrue(store.finish_turns([turn for turn, _ in second], [], []))
        self.assertEqual(store.pending_conversation(), ([], None))

    def test_migrates_accumulated_notes_to_one_record_per_entity(self) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                DROP INDEX one_record_per_entity;
                DROP INDEX one_entity_per_record;
                INSERT INTO entities VALUES ('john', 'John'), ('user', 'User');
                INSERT INTO memory_notes (id, speaker, spoken_at, text) VALUES
                    (1, 'user', '2026-12-01', 'John enjoys chess.'),
                    (2, 'user', '2026-12-02', 'John plans to visit the user.'),
                    (3, 'user', '2026-12-03', 'The user lives in Suwon.');
                INSERT INTO entity_notes VALUES ('john', 1), ('john', 2), ('user', 2), ('user', 3);
            """)
        reopened = MemoryStore(self.path)
        (john,) = reopened.notes("John")
        (user,) = reopened.notes("User")
        self.assertEqual(john.id, 1)
        self.assertEqual(
            set(john.text.splitlines()),
            {"John enjoys chess.", "John plans to visit the user."},
        )
        self.assertEqual(
            set(user.text.splitlines()),
            {"John plans to visit the user.", "The user lives in Suwon."},
        )
        self.assertEqual(reopened.notes(), MemoryStore(self.path).notes())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO memory_notes (id, speaker, spoken_at, text) VALUES (99, 'user', '2026-12-04', 'Extra')"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO entity_notes VALUES ('john', 99)")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO entity_notes VALUES ('extra', ?)", (john.id,))

    def test_migrates_prior_types_and_queues_only_unprocessed_turns(self) -> None:
        legacy = self.path.with_name("legacy.sqlite3")
        stamp = "2026-12-01T00:00:00+00:00"
        with closing(sqlite3.connect(legacy)) as db, db:
            db.executescript("""
                CREATE TABLE memories (id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                    kind TEXT, profile_subject_id INTEGER, event_date TEXT);
                CREATE TABLE memory_subjects (id INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE memory_subject_links (subject_id INTEGER, memory_id INTEGER);
                CREATE TABLE conversation_boundary (id INTEGER, last_turn INTEGER);
                INSERT INTO conversation_boundary VALUES (1, 2);
                CREATE TABLE profile_progress (id INTEGER, last_turn INTEGER);
                CREATE TABLE episode_candidates (turn_id INTEGER);
                CREATE TABLE conversation_turns (id INTEGER PRIMARY KEY, user_text TEXT, assistant_text TEXT, spoken_at TEXT);
                INSERT INTO memory_subjects VALUES (1, 'user'), (2, 'John');
                INSERT INTO memory_subject_links VALUES (2, 3), (1, 3);
                INSERT INTO profile_progress VALUES (1, 3);
                INSERT INTO episode_candidates VALUES (3);
            """)
            db.executemany(
                "INSERT INTO memories VALUES (?, 'user', ?, ?, ?, ?, ?)",
                [
                    (1, stamp, "The user lives in Suwon.", "profile", 1, None),
                    (2, stamp, "John enjoys chess.", "preference", 2, None),
                    (
                        3,
                        stamp,
                        "John will visit the user's house.",
                        "episode",
                        1,
                        "2026-12-10",
                    ),
                    (4, stamp, "Unprocessed source", "source", 1, None),
                ],
            )
            db.executemany(
                "INSERT INTO conversation_turns VALUES (?, ?, '', ?)",
                [(i, f"Turn {i}", stamp) for i in range(1, 5)],
            )
        store = MemoryStore(legacy)
        self.assertEqual(store.memory_inventory(), {"John": 1, "User": 1})
        self.assertEqual(store.notes("John")[0].event_date, "2026-12-10")
        self.assertTrue({1, 2}.issubset({note.id for note in store.notes()}))
        self.assertEqual(
            {note.text for note in store.notes()},
            {
                "The user lives in Suwon.",
                "John enjoys chess.",
                "John will visit the user's house. (2026-12-10)",
            },
        )
        with closing(sqlite3.connect(legacy)) as db:
            self.assertEqual(
                db.execute("SELECT id FROM memory_queue ORDER BY id").fetchall(),
                [(3,), (4,)],
            )
            self.assertIsNone(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'memories'"
                ).fetchone()
            )
        self.assertEqual(MemoryStore(legacy).notes(), store.notes())

    def test_invalid_review_rolls_back(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import OllamaError

        store = self.store
        store.save_turn("Change meeting", "Done")
        self.assertFalse(store.pending_conversation()[0])
        store.start_conversation()
        pending, _ = store.pending_conversation()
        before = store.notes()
        model = Mock()
        model.chat.side_effect = [
            Reply(
                '{"passages":[{"subject":"User","description":"Meeting at four."},{"subject":"User","description":"Meeting at six."}]}',
                None,
            ),
            Reply("[99]", None),
        ]
        with self.assertRaises(OllamaError):
            consolidate_conversation(model, pending, store)
        self.assertEqual(store.notes(), before)
        self.assertEqual(store.pending_conversation()[0], pending)
