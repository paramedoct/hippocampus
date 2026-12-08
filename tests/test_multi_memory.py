from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory import MemoryStore
from memory.extraction import extract_memories
from memory.recall.service import respond_with_memory
from memory.types import Memory, MemoryEdit
from ollama_client import Ollama, OllamaError, Reply, ToolCall


class EntityMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "memory.sqlite3"
        self.store = MemoryStore(self.path)
        self.ollama = Ollama("http://localhost", "chat", "embed", 1)

    def extract_and_save(
        self, text: str, proposals: list[dict[str, object]]
    ) -> list[Memory]:
        self.store.save_turn(text, "Okay.")
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        existing = self.store.notes()
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps({"edits": proposals}), None)
        ):
            edits = extract_memories(
                self.ollama, turn, earlier, existing, self.store.zone
            )
        self.assertTrue(self.store.finish_turns([turn], existing, edits))
        return self.store.notes()

    @staticmethod
    def proposal(text: str, *entities: str) -> dict[str, object]:
        return {"action": "add", "memory_id": 0, "text": text, "entities": entities}

    def test_saves_and_recalls_ten_independent_details_from_one_turn(self) -> None:
        residence = "The user lives in Suwon."
        visit = "John plans to visit the user's home."
        detail_names = [
            "weaving",
            "cycling",
            "chess",
            "music",
            "woodwork",
            "tennis",
            "reading",
            "cooking",
        ]
        details = [residence, visit, *[f"John enjoys {name}." for name in detail_names]]
        rows = self.extract_and_save(
            "I live in Suwon. John will visit me. He enjoys " + ", ".join(detail_names),
            [self.proposal(residence, "User"), self.proposal(visit, "John", "User")]
            + [self.proposal(text, "john") for text in details[2:]],
        )
        self.assertEqual(len(rows), 10)
        self.assertEqual(self.store.memory_inventory(), {"John": 9, "User": 2})
        self.assertEqual(len(self.store.notes("jOhN")), 9)
        self.assertEqual(self.store.pending_turn(), ([], None))
        self.assertTrue(
            all("kind" not in record for record in self.store.memory_records())
        )

        vectors = {
            text: tuple(float(i == j) for j in range(len(details)))
            for i, text in enumerate(details)
        }
        route = Reply(
            "",
            None,
            ToolCall("search_memories", {"query": residence, "entity": "User"}),
            additional_tool_calls=(
                ToolCall(
                    "search_memories",
                    {
                        "lookups": [
                            {"query": text, "entity": "John"} for text in details[1:]
                        ]
                    },
                ),
            ),
        )
        with (
            patch.object(Ollama, "embed", side_effect=vectors.__getitem__),
            patch.object(
                Ollama, "chat", side_effect=[route, Reply("Answer", None)]
            ) as chat,
        ):
            reply, recalled = respond_with_memory(
                self.ollama,
                self.store,
                [],
                "Where do I live and what do I know about John?",
                0.5,
                0.05,
            )
        self.assertTrue(recalled)
        self.assertEqual(reply.text, "Answer")
        evidence = json.loads(chat.call_args.kwargs["tool_result"][1])["lookups"]
        self.assertEqual(
            [result["past_excerpt"]["text"] for result in evidence], details
        )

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
        earlier, third = store.pending_turn()
        assert third is not None
        self.assertEqual(earlier, [])
        self.assertTrue(store.finish_turns([third], [], []))
        self.assertEqual(store.pending_turn(), ([], None))
        self.assertEqual(store.notes(), [])
        self.assertEqual(
            [message["content"] for message in store.load_recent_messages(3)],
            ["Hello.", "Hi."],
        )

    def test_updates_and_forgets_an_exact_note_without_erasing_other_entity_details(
        self,
    ) -> None:
        first = "Raspberry Pi runs a VPN server."
        other = "Raspberry Pi sits beside the router."
        rows = self.extract_and_save(
            "My Raspberry Pi runs the VPN server and is beside the router.",
            [
                self.proposal(first, "Raspberry Pi", "VPN Server"),
                self.proposal(other, "Raspberry Pi"),
            ],
        )
        target = next(note for note in rows if note.text == first)
        revised = "The VPN Server runs on a mini PC."
        rows = self.extract_and_save(
            "I moved the VPN Server to a mini PC.",
            [
                {
                    "action": "replace",
                    "memory_id": target.id,
                    "text": revised,
                    "entities": ["VPN Server", "Mini PC"],
                }
            ],
        )
        self.assertEqual(self.store.notes("vpn server")[0].id, target.id)
        self.assertEqual(
            [note.text for note in self.store.notes("Raspberry Pi")], [other]
        )
        self.assertEqual(len(rows), 2)
        rows = self.extract_and_save(
            "Forget where the VPN server runs.",
            [{"action": "remove", "memory_id": target.id, "text": "", "entities": []}],
        )
        self.assertEqual([note.text for note in rows], [other])

    def test_mixed_residence_and_visit_rejects_an_unsupported_entity(self) -> None:
        self.extract_and_save("I was just talking to my friend John.", [])
        notes = self.extract_and_save(
            "Yes. So he'll visit to my house, in suwon.",
            [
                self.proposal("The user lives in Bristol.", "User", "Bristol"),
                self.proposal("He will visit my house in Suwon.", "he", "Suwon"),
            ],
        )
        self.assertEqual(
            {note.text for note in notes},
            {
                "The user lives in Suwon.",
                "John plans to visit the user's house in Suwon.",
            },
        )
        self.assertEqual(self.store.memory_inventory(), {"John": 1, "User": 2})

    def test_entity_overview_only_includes_notes_linked_to_that_entity(self) -> None:
        facts = {
            "Mira": "Mira works as a vet.",
            "Felix": "Felix works as a photographer.",
            "Hana": "Hana works as a baker.",
            "Orchid": "Orchid has 32 GB of memory.",
            "Raspberry Pi": "The Raspberry Pi is beside the router.",
            "VPN Server": "The VPN Server is hosted in Seoul.",
        }
        self.extract_and_save(
            " ".join(facts.values()),
            [self.proposal(text, entity) for entity, text in facts.items()],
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
                notes = json.loads(chat.call_args.kwargs["tool_result"][1])
                self.assertEqual([note["text"] for note in notes], [text])

    def test_processed_dialogue_is_bounded_to_recent_context(self) -> None:
        for index in range(6):
            self.extract_and_save(f"Turn {index}", [])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM memory_queue").fetchone()[0], 0
            )
            self.assertEqual(
                db.execute(
                    "SELECT user_text FROM conversation_turns ORDER BY id"
                ).fetchall(),
                [("Turn 3",), ("Turn 4",), ("Turn 5",)],
            )

    def test_invalid_extraction_and_stale_worker_cannot_discard_queued_input(
        self,
    ) -> None:
        self.store.save_turn("I moved to Suwon.", "Okay.")
        _, turn = self.store.pending_turn()
        assert turn is not None
        with (
            patch.object(
                Ollama,
                "chat",
                return_value=Reply(
                    '{"edits":[{"action":"remove","memory_id":99}]}', None
                ),
            ),
            self.assertRaises(OllamaError),
        ):
            extract_memories(self.ollama, turn, [], [], self.store.zone)
        self.assertEqual(self.store.pending_turn()[1], turn)
        proposal = MemoryEdit(
            "add", turn.id, text="The user lives in Suwon.", entities=("User",)
        )
        self.assertTrue(self.store.finish_turns([turn], [], [proposal]))
        self.assertFalse(self.store.finish_turns([turn], [], [proposal]))
        self.assertEqual(len(self.store.notes()), 1)

    def test_migrates_prior_types_and_queues_only_unprocessed_turns(self) -> None:
        legacy = self.path.with_name("legacy.sqlite3")
        stamp = "2026-12-01T00:00:00+00:00"
        with closing(sqlite3.connect(legacy)) as db, db:
            db.executescript("""
                CREATE TABLE memories (id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                    kind TEXT, profile_subject_id INTEGER, event_date TEXT);
                CREATE TABLE memory_subjects (id INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE memory_subject_links (subject_id INTEGER, memory_id INTEGER);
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
        self.assertEqual(store.memory_inventory(), {"John": 2, "User": 2})
        self.assertEqual(store.notes("John")[0].event_date, "2026-12-10")
        self.assertEqual({note.id for note in store.notes()}, {1, 2, 3})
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
        self.assertEqual(len(MemoryStore(legacy).notes()), 3)
