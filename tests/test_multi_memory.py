from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory import MemoryStore
from memory.extraction import consolidate_conversation, extract_memories
from memory.recall.service import respond_with_memory
from memory.types import Memory, MemoryEdit, SourceTurn
from ollama_client import Ollama, OllamaError, Reply, ToolCall


class EntityMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "memory.sqlite3"
        self.store = MemoryStore(self.path)
        self.ollama = Ollama("http://localhost", "chat", "embed", 1)

    def extract_and_save(
        self,
        text: str,
        proposals: list[dict[str, object]],
        *,
        compacted: str | None = None,
    ) -> list[Memory]:
        self.store.save_turn(text, "Okay.")
        self.store.start_conversation()
        return self.extract_pending(proposals, compacted=compacted)

    def extract_pending(
        self,
        proposals: list[dict[str, object]],
        *,
        compacted: str | None = None,
    ) -> list[Memory]:
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        existing = self.store.notes()
        replies = [Reply(json.dumps({"memories": proposals}), None)]
        if compacted is not None:
            replies.append(Reply(json.dumps({"text": compacted}), None))
        with patch.object(Ollama, "chat", side_effect=replies):
            edits = extract_memories(
                self.ollama, turn, earlier, existing, self.store.zone
            )
        self.assertTrue(self.store.finish_turns([turn], existing, edits))
        return self.store.notes()

    @staticmethod
    def update(entity: str, *texts: str) -> dict[str, object]:
        return {"entity": entity, "text": "\n".join(texts)}

    def test_new_record_preserves_summary_wording_and_order(self) -> None:
        facts = [
            "사용자는 기차 여행을 계획하고 있다.",
            "사용자는 일정이 변경될 수 있어 아직 표를 사지 않았다.",
            "지현은 주말에 부산으로 이사한다.",
        ]
        turn = SourceTurn(
            1, "기차 여행을 계획 중이야. 지현은 주말에 부산으로 이사해.", "2026-12-21T10:00:00+09:00"
        )
        proposal = {
            "3": {"kind": "person", "name": "지현"},
            "1": {"kind": "User", "name": "User"},
            "2": {"kind": "User", "name": "User"},
        }
        replies = [
            Reply(json.dumps({"1": facts}), None),
            Reply(json.dumps(proposal), None),
        ]
        with patch.object(Ollama, "chat", side_effect=replies):
            edits = consolidate_conversation(
                self.ollama, [(turn, None)], [], self.store.zone
            )
        self.assertEqual(
            [(edit.entities, edit.text) for edit in edits],
            [(("User",), "\n".join(facts[:2])), (("지현",), facts[2])],
        )

    def test_source_dates_are_independent_of_conversation_end(self) -> None:
        turns = [
            (SourceTurn(1, "오늘 공연을 봤어.", "2026-12-21T10:00:00+09:00"), "I live in Paris."),
            (SourceTurn(2, "안녕", "2026-12-22T10:00:00+09:00"), None),
        ]
        replies = [
            Reply(json.dumps({"1": ["사용자는 오늘 공연을 봤다."], "2": []}), None),
            Reply(json.dumps({"1": {"kind": "User", "name": "User"}}), None),
        ]
        with patch.object(Ollama, "chat", side_effect=replies) as chat:
            edits = consolidate_conversation(self.ollama, turns, [], self.store.zone)
        self.assertEqual(edits[0].text, "사용자는 2026-12-21 공연을 봤다.")
        self.assertNotIn("Paris", str(chat.call_args_list))

    def test_time_expressions_cannot_be_entity_names(self) -> None:
        for name in ("내일", "2026-12-21", "월요일", "오후 3시"):
            fact = f"{name} 공연이 열린다."
            turn = SourceTurn(1, fact, "2026-12-21T10:00:00+09:00")
            replies = [
                Reply(json.dumps({"1": [fact]}), None),
                Reply(json.dumps({"1": {"kind": "object", "name": name}}), None),
            ]
            with self.subTest(name=name), patch.object(
                Ollama, "chat", side_effect=replies
            ):
                with self.assertRaisesRegex(OllamaError, "Invalid memory entity"):
                    consolidate_conversation(
                        self.ollama, [(turn, None)], [], self.store.zone
                    )

    def test_empty_facts_do_not_trigger_classification(self) -> None:
        turn = SourceTurn(1, "Hello!", "2026-12-21T10:00:00+09:00")
        with patch.object(Ollama, "chat", return_value=Reply('{"1": []}', None)) as chat:
            edits = consolidate_conversation(
                self.ollama, [(turn, None)], [], self.store.zone
            )
        self.assertEqual(edits, [])
        chat.assert_called_once()

    def test_protocol_fields_are_not_memory_prose(self) -> None:
        turn = SourceTurn(1, "I like pottery.", "2026-12-21T10:00:00+09:00")
        for field in ("other_output", "trace", "debug_info"):
            fact = f"The user enjoys pottery.{field}: unrelated data"
            reply = Reply(json.dumps({"1": [fact]}), None)
            with patch.object(Ollama, "chat", return_value=reply):
                with self.assertRaisesRegex(OllamaError, "Structured data"):
                    consolidate_conversation(
                        self.ollama, [(turn, None)], [], self.store.zone
                    )

    def test_invalid_selection_cannot_remove_an_existing_record(self) -> None:
        turn = SourceTurn(1, "I like tea.", "2026-12-21T10:00:00+09:00")
        prior = Memory(7, "user", turn.spoken_at, "The user likes tea.", entities=("User",))
        name = {"kind": "User", "name": "User"}
        for proposal in (
            {},
            {"2": name},
            {"1": name, "2": name},
            {"1": {"kind": "person", "name": "Nobody"}},
            {"1": {"entity": "User", "forget": "false"}},
        ):
            replies = [
                Reply(json.dumps({"1": [prior.text]}), None),
                Reply(json.dumps(proposal), None),
            ]
            with self.subTest(proposal=proposal), patch.object(
                Ollama, "chat", side_effect=replies
            ):
                with self.assertRaises(OllamaError):
                    consolidate_conversation(
                        self.ollama, [(turn, None)], [prior], self.store.zone
                    )

    def test_ten_details_update_only_one_record_per_entity(self) -> None:
        residence = "The user lives in Suwon."
        visit = "John plans to visit the user's home."
        hobbies = [
            "weaving",
            "cycling",
            "chess",
            "music",
            "woodwork",
            "tennis",
            "reading",
            "cooking",
        ]
        details = [f"John enjoys {name}." for name in hobbies]
        (prior,) = self.extract_and_save(
            "John likes playing chess.", [self.update("John", details[2])]
        )
        rows = self.extract_and_save(
            "I live in Suwon. John will visit me. He enjoys " + ", ".join(hobbies),
            [
                self.update("User", residence, visit),
                self.update("John", visit, *details[:4]),
                self.update("john", *details[4:]),
            ],
            compacted="\n".join([visit, *details]),
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.store.memory_inventory(), {"John": 1, "User": 1})
        (john,) = self.store.notes("jOhN")
        self.assertEqual(john.id, prior.id)
        self.assertEqual(set(john.text.splitlines()), {visit, *details})
        self.assertEqual(john.text.count(details[2]), 1)
        self.assertEqual(self.store.pending_turn(), ([], None))

        route = Reply(
            "",
            None,
            ToolCall(
                "search_memories",
                {
                    "lookups": [
                        {"query": residence, "entity": "User"},
                        {"query": visit, "entity": "John"},
                    ]
                },
            ),
        )
        with (
            patch.object(Ollama, "embed", return_value=(1.0,)),
            patch.object(
                Ollama, "chat", side_effect=[route, Reply("Answer", None)]
            ) as chat,
        ):
            _, recalled = respond_with_memory(
                self.ollama,
                self.store,
                [],
                "Where do I live and who is visiting?",
                0.5,
                0.05,
            )
        self.assertTrue(recalled)
        evidence = json.loads(chat.call_args.kwargs["tool_result"][1])["lookups"]
        self.assertIn(residence, evidence[0]["past_excerpt"]["text"])
        self.assertEqual(evidence[1]["past_excerpt"]["id"], prior.id)
        self.assertIn(visit, evidence[1]["past_excerpt"]["text"])

    def test_rewrites_copied_sentences_and_rejects_a_repeated_echo(self) -> None:
        utterance = "John lives in Suwon. 나는 재택근무를 해."
        self.store.save_turn(utterance, "Okay.")
        self.store.start_conversation()
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        updates = {
            "memories": [
                self.update("John", "john lives in suwon!"),
                self.update("User", "나는 재택근무를 해."),
            ],
        }
        paraphrase = "Suwon is where John lives."
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps(updates), None),
                Reply(
                    json.dumps({"text": "It is known that John lives in Suwon."}), None
                ),
                Reply(json.dumps({"text": paraphrase}), None),
                Reply(json.dumps({"text": "나는 재택근무를 해."}), None),
                Reply(json.dumps({"text": "나는 재택근무를 해."}), None),
            ],
        ) as chat:
            edits = extract_memories(self.ollama, turn, earlier, [], self.store.zone)
        self.assertEqual(chat.call_count, 5)
        self.assertTrue(self.store.finish_turns([turn], [], edits))
        self.assertEqual([note.text for note in self.store.notes()], [paraphrase])

    def test_rewrites_a_clause_copied_from_a_longer_utterance(self) -> None:
        self.store.save_turn(
            "John lives in Suwon and takes the train to work.", "Okay."
        )
        self.store.start_conversation()
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        paraphrase = "Suwon is where John lives."
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(
                    json.dumps(
                        {"memories": [self.update("John", "John lives in Suwon.")]}
                    ),
                    None,
                ),
                Reply(json.dumps({"text": paraphrase}), None),
            ],
        ):
            (edit,) = extract_memories(self.ollama, turn, earlier, [], self.store.zone)
        self.assertEqual(edit.text, paraphrase)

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

    def test_compaction_receives_the_complete_old_record_and_paraphrased_update(
        self,
    ) -> None:
        original = "John is a civil engineer. John lives in Suwon."
        (prior,) = self.extract_and_save(
            "John is based in Suwon and works in civil engineering.",
            [self.update("John", original)],
        )
        self.store.save_turn("John also plays chess.", "Okay.")
        self.store.start_conversation()
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        new = "Chess is one of John's hobbies."
        combined = f"{original} {new}"
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps({"memories": [self.update("John", new)]}), None),
                Reply(json.dumps({"text": combined}), None),
            ],
        ) as chat:
            edits = extract_memories(
                self.ollama, turn, earlier, [prior], self.store.zone
            )
        self.assertEqual(
            json.loads(chat.call_args.args[0][-1]["content"]),
            {
                "entity": "John",
                "existing_record": prior.text,
                "new_memory": new,
            },
        )
        self.assertTrue(self.store.finish_turns([turn], [prior], edits))
        (current,) = self.store.notes()
        self.assertEqual(current.id, prior.id)
        self.assertEqual(current.text, combined)

    def test_failed_compaction_leaves_the_existing_record_and_turn_in_place(
        self,
    ) -> None:
        (prior,) = self.extract_and_save(
            "John works in civil engineering.",
            [self.update("John", "John is a civil engineer.")],
        )
        self.store.save_turn("John also plays chess.", "Okay.")
        self.store.start_conversation()
        earlier, turn = self.store.pending_turn()
        assert turn is not None
        with (
            patch.object(
                Ollama,
                "chat",
                side_effect=[
                    Reply(
                        json.dumps(
                            {
                                "memories": [
                                    self.update(
                                        "John", "Chess is one of John's hobbies."
                                    )
                                ]
                            }
                        ),
                        None,
                    ),
                    Reply('{"text":null}', None),
                ],
            ),
            self.assertRaises(OllamaError),
        ):
            extract_memories(self.ollama, turn, earlier, [prior], self.store.zone)
        self.assertEqual(self.store.notes(), [prior])
        self.assertEqual(self.store.pending_turn()[1], turn)

    def test_compaction_can_keep_unaffected_facts_and_apply_a_correction(self) -> None:
        other = "Raspberry Pi sits beside the router."
        (original,) = self.extract_and_save(
            "My Raspberry Pi runs the VPN server and is beside the router.",
            [self.update("Raspberry Pi", "Raspberry Pi runs a VPN server.", other)],
        )
        revised = "Raspberry Pi runs the backup server."
        (current,) = self.extract_and_save(
            "Raspberry Pi now runs the backup server.",
            [self.update("Raspberry Pi", revised)],
            compacted=f"{revised}\n{other}",
        )
        self.assertEqual(current.id, original.id)
        self.assertEqual(current.text, f"{revised}\n{other}")
        (current,) = self.extract_and_save(
            "Forget what server Raspberry Pi runs.",
            [
                self.update(
                    "Raspberry Pi",
                    "The user requests removal of the Raspberry Pi server role.",
                )
            ],
            compacted=other,
        )
        self.assertEqual(current.id, original.id)
        self.assertEqual(current.text, other)
        self.assertEqual(
            self.extract_and_save(
                "Forget where the Raspberry Pi is sitting.",
                [
                    self.update(
                        "Raspberry Pi",
                        "The user requests forgetting the Raspberry Pi placement.",
                    )
                ],
                compacted="",
            ),
            [],
        )

    def test_mixed_residence_and_visit_rejects_an_unsupported_entity(self) -> None:
        self.store.save_turn("I was just talking to my friend John.", "Okay.")
        self.store.save_turn("Yes. So he'll visit to my house, in suwon.", "Okay.")
        self.store.start_conversation()
        _, first = self.store.pending_turn()
        assert first is not None
        self.assertTrue(self.store.finish_turns([first], [], []))
        visit = "John plans to visit the user's house in Suwon."
        self.extract_pending(
            [
                self.update("Bristol", "The user lives in Bristol."),
                self.update("John", visit),
                self.update("User", "The user lives in Suwon.", visit),
            ],
        )
        self.assertEqual(
            set(self.store.notes("User")[0].text.splitlines()),
            {
                "The user lives in Suwon.",
                visit,
            },
        )
        self.assertEqual(self.store.memory_inventory(), {"John": 1, "User": 1})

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
            "Mira treats animals for a living, and Felix takes professional photos. "
            "Hana makes bread at her job. Orchid is equipped with 32 GB RAM. "
            "I placed the Raspberry Pi next to the router. Seoul is where the VPN Server is hosted.",
            [self.update(entity, text) for entity, text in facts.items()],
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

    def test_invalid_extraction_and_stale_worker_cannot_discard_queued_input(
        self,
    ) -> None:
        self.store.save_turn("I moved to Suwon.", "Okay.")
        self.store.start_conversation()
        _, turn = self.store.pending_turn()
        assert turn is not None
        with (
            patch.object(
                Ollama,
                "chat",
                return_value=Reply(
                    '{"updates":[{"entity":"User","changes":null}]}', None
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
        self.assertEqual({note.id for note in store.notes()}, {1, 2})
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
        self.assertEqual(len(MemoryStore(legacy).notes()), 2)
