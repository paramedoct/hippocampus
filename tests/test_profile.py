import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from events import Trace
from memory import MemoryStore, SourceTurn
from memory.episodes.classifier import EpisodeDecision
from memory.episodes.worker import MemoryWorker
from memory.profile import (
    MemorySubject,
    ProfileChange,
    ProfileMemory,
    consolidate_profile,
)
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply, ToolCall


class ProfileMemoryTest(unittest.TestCase):
    def test_only_explicit_event_candidates_enter_episode_processing(self) -> None:
        description = "Mistral is an archivist."
        device_description = "Sparrow has a bronze case."
        occurrence = "Mistral unlocked the reading room yesterday."
        changes = {
            "changes": [
                {
                    "subject_name": "Mistral",
                    "subject_kind": "person",
                    "key": "occupation",
                    "text": "archivist",
                },
                {
                    "subject_name": "Sparrow",
                    "subject_kind": "device",
                    "key": "case_material",
                    "text": "bronze",
                },
            ],
            "events": [{"turn_id": 3, "excerpt": occurrence}],
        }
        finished = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "episode.finished" and record["action"] == "saved":
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            store.save_turn(description, "Okay.")
            store.save_turn(device_description, "Okay.")
            store.save_turn(occurrence, "Okay.")
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            with (
                patch.object(
                    Ollama, "chat", return_value=Reply(json.dumps(changes), None)
                ),
                patch.object(Ollama, "embed", return_value=(1.0,)),
            ):
                classifier = Mock(
                    return_value=EpisodeDecision("add", turn_id=1, excerpt=occurrence)
                )
                worker = MemoryWorker(
                    store,
                    ollama,
                    classifier=classifier,
                )
                try:
                    worker.resume()
                    self.assertTrue(finished.wait(6))
                    classifier.assert_called_once()
                    self.assertEqual(classifier.call_args.args[0][1].text, occurrence)
                    (person,) = [
                        subject
                        for subject in store.memory_subjects()
                        if subject.name == "Mistral"
                    ]
                    self.assertEqual(
                        [source.text for source in store.subject_sources(person.id)],
                        [occurrence, description],
                    )
                    self.assertEqual(
                        [episode.text for episode in store.subject_episodes(person.id)],
                        [occurrence],
                    )
                    self.assertEqual(
                        {
                            (memory.key, memory.text)
                            for memory in store.profile_memories()
                        },
                        {("occupation", "archivist"), ("case_material", "bronze")},
                    )
                finally:
                    worker.close()

    def test_source_is_linked_to_an_existing_subject_without_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            turn = SourceTurn(1, "I know Lark.", "2025-04-09T12:00:00Z")
            self.assertTrue(
                store.finish_profile_batch(
                    0,
                    turn,
                    [],
                    [
                        ProfileChange(
                            "set",
                            ProfileMemory("hobby", "fact", "Weaving", 0),
                            MemorySubject(0, "Lark", "person"),
                        )
                    ],
                )
            )
            store.save_turn("Lark repairs harps.", "Okay.")
            store.save_turn("A meadowlark is a bird.", "Okay.")
            store = MemoryStore(database)
            subject = next(
                subject for subject in store.memory_subjects() if subject.name == "Lark"
            )
            (source,) = store.subject_sources(subject.id)
            self.assertEqual(source.text, "Lark repairs harps.")
            record = next(
                record for record in store.memory_records() if record["id"] == source.id
            )
            self.assertEqual(record["mentioned_subjects"], ["Lark"])
            self.assertTrue(store.delete_memory(source.id))
            self.assertEqual(store.subject_sources(subject.id), [])

    def test_raw_source_survives_empty_extraction_and_can_answer_a_later_question(
        self,
    ) -> None:
        source = "Indigo restores antique clocks."
        question = "What does Indigo restore?"
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            store.save_turn(source, "Interesting.")
            cursor, recent, turns = store.pending_profile_batch()
            with patch.object(
                Ollama, "chat", return_value=Reply('{"changes": []}', None)
            ):
                changes = consolidate_profile(ollama, [], recent, turns).changes
            self.assertTrue(store.finish_profile_batch(cursor, turns[-1], [], changes))
            store.start_conversation()
            reopened = MemoryStore(database)
            self.assertEqual(reopened.load_recent_messages(5), [])
            (record,) = reopened.memory_records()
            self.assertEqual((record["kind"], record["text"]), ("source", source))

            lookup = ToolCall(
                "search_memories", {"query": "Indigo restores", "evidence": question}
            )
            with (
                patch.object(
                    Ollama,
                    "chat",
                    side_effect=[
                        Reply("", None, lookup),
                        Reply("Antique clocks.", None),
                    ],
                ) as chat,
                patch.object(Ollama, "embed", return_value=(1.0,)),
            ):
                reply, recalled = respond_with_memory(
                    ollama, reopened, [], question, 0.55, 0.04
                )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "Antique clocks.")
            _, payload = chat.call_args.kwargs["tool_result"]
            excerpt = json.loads(payload)["past_excerpt"]
            self.assertEqual(
                (excerpt["source"], excerpt["text"]), ("user_message", source)
            )

    def test_first_location_creates_subject_by_name(self) -> None:
        turn = SourceTurn(1, "Aster lives in Mapleford.", "2025-04-09T12:00:00Z")
        reply = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            "action": "set",
                            "key": "location",
                            "kind": "fact",
                            "text": "Mapleford",
                            "subject_name": "Aster",
                        }
                    ]
                }
            ),
            None,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "chat", return_value=reply) as chat,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            changes = consolidate_profile(
                ollama, [], [], [turn], store.memory_subjects()
            ).changes
            self.assertTrue(store.finish_profile_batch(0, turn, [], changes))
            (record,) = store.memory_records()
            self.assertEqual(
                (
                    record["subject"],
                    record["key"],
                    record["text"],
                    record["related_subject"],
                ),
                ("Aster", "location", "Mapleford", None),
            )
            self.assertEqual(chat.call_count, 1)
            messages = chat.call_args.args[0]
            data = json.loads(messages[1]["content"])
            self.assertEqual(data["subjects"], [{"name": "user", "kind": "person"}])
            self.assertNotIn(
                "subject_id", json.dumps(chat.call_args.kwargs["response_format"])
            )

    def test_conflicting_subject_fields_cannot_overwrite_or_remove_a_memory(
        self,
    ) -> None:
        user = MemorySubject(1, "user", "person")
        neighbor = MemorySubject(2, "Morgan", "person")
        sibling = MemorySubject(3, "Sidney", "person")
        existing = [
            ProfileMemory("location", "fact", "Birchwood"),
            ProfileMemory(
                "sibling_of", "fact", "Morgan and Sidney are siblings.", 2, 3
            ),
        ]
        location = {
            "action": "set",
            "kind": "fact",
            "key": "location",
            "text": "Pinecrest",
        }
        invalid = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            **location,
                            "action": "remove",
                            "text": "",
                            "subject_name": "user",
                            "related_subject_name": "Morgan",
                        },
                        {
                            **location,
                            "subject_name": "user",
                            "related_subject_name": "Morgan",
                        },
                        {
                            **location,
                            "key": "friend_of",
                            "text": "Morgan is my friend.",
                            "subject_name": "user",
                            "related_subject_name": "Sidney",
                        },
                        {
                            **location,
                            "action": "remove",
                            "key": "sibling_of",
                            "text": "",
                            "subject_name": "Morgan",
                            "related_subject_name": "user",
                        },
                        {**location, "subject_name": "Morgan"},
                    ]
                }
            ),
            None,
        )
        turn = SourceTurn(1, "Morgan lives in Pinecrest.", "2025-04-09T12:00:00Z")
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(Ollama, "chat", return_value=invalid):
            changes = consolidate_profile(
                ollama, existing, [], [turn], [user, neighbor, sibling]
            ).changes
        self.assertEqual(
            changes,
            [ProfileChange("set", ProfileMemory("location", "fact", "Pinecrest", 2))],
        )

    def test_pending_profile_batches_stay_within_each_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            for number in range(6):
                store.save_turn(f"First conversation, turn {number}.", "Okay.")
            store.start_conversation()
            store.save_turn("Second conversation.", "Okay.")
            store.start_conversation()
            store.save_turn("Third conversation.", "Okay.")

            store = MemoryStore(database)
            for expected_recent, expected_batch in (
                ([], [1, 2, 3, 4]),
                ([2, 3, 4], [5, 6]),
                ([], [7]),
                ([], [8]),
            ):
                cursor, recent, batch = store.pending_profile_batch()
                self.assertEqual([turn.id for turn in recent], expected_recent)
                self.assertEqual([turn.id for turn in batch], expected_batch)
                self.assertTrue(store.finish_profile_batch(cursor, batch[-1], [], []))

    def test_invalid_profile_response_does_not_block_later_batches(self) -> None:
        rejected = {
            "action": "set",
            "subject_name": "user",
            "related_subject_name": "user",
            "key": "friend_of",
            "kind": "fact",
            "text": "A relationship with the same subject at both ends.",
        }
        valid = {
            "action": "set",
            "subject_name": "user",
            "key": "hobby",
            "kind": "preference",
            "text": "Woodworking",
        }
        later = {**valid, "key": "drink", "text": "Mint tea"}
        mixed = Reply(json.dumps({"changes": [rejected, valid]}), None)
        rejected_logged = Event()
        finished = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "profile.changes_rejected":
                rejected_logged.set()
            if (
                record["event"] == "profile.consolidated"
                and rejected_logged.is_set()
                and {memory.key for memory in store.profile_memories()}
                == {"hobby", "drink"}
            ):
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            for text in (
                "Hi.",
                "I enjoy woodworking.",
                "I made a shelf.",
                "It turned out well.",
                "I like mint tea.",
            ):
                store.save_turn(text, "Okay.")
            with patch.object(
                Ollama,
                "chat",
                side_effect=[
                    mixed,
                    Reply(json.dumps({"changes": [later]}), None),
                ],
            ) as chat:
                worker = MemoryWorker(
                    store, ollama, classifier=lambda *_: EpisodeDecision("skip")
                )
                try:
                    worker.resume()
                    self.assertTrue(finished.wait(6))
                    self.assertEqual(chat.call_count, 2)
                    self.assertEqual(store.pending_profile_batch(), (5, [], []))
                finally:
                    worker.close()

    def test_self_relationship_is_skipped_without_a_second_request(self) -> None:
        turn = SourceTurn(1, "My friend Rowan lives in Dublin.", "2026-12-06T09:44:04Z")
        relationship = {
            "action": "set",
            "key": "friend_of",
            "kind": "fact",
            "text": "Rowan is my friend.",
            "subject_name": "user",
            "related_subject_name": "user",
        }
        invalid = Reply(
            json.dumps(
                {"changes": [{**relationship, "action": "remove"}, relationship]}
            ),
            None,
        )
        rowan = {"subject_name": "Rowan", "subject_kind": "person"}
        corrected = Reply(
            json.dumps(
                {
                    "changes": [
                        relationship,
                        {**relationship, **rowan},
                        {
                            **rowan,
                            "action": "set",
                            "key": "location",
                            "kind": "fact",
                            "text": "Dublin",
                        },
                    ]
                }
            ),
            None,
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(Ollama, "chat", return_value=invalid):
            self.assertEqual(consolidate_profile(ollama, [], [], [turn]).changes, [])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "chat", return_value=corrected) as chat,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            parsed = consolidate_profile(ollama, [], [], [turn]).changes
            assert parsed is not None
            chat.assert_called_once()
            self.assertTrue(store.finish_profile_batch(0, turn, [], parsed))
            self.assertEqual(
                {
                    (record["subject"], record["key"], record["related_subject"])
                    for record in store.memory_records()
                },
                {("Rowan", "friend_of", "user"), ("Rowan", "location", None)},
            )

    def test_new_subject_name_must_appear_in_the_new_turns(self) -> None:
        turn = SourceTurn(1, "Hazel lives in Fairhaven.", "2025-04-09T12:00:00Z")
        reply = Reply(
            json.dumps(
                {
                    "changes": [
                        {
                            "action": "set",
                            "subject_name": "Hazle",
                            "key": "location",
                            "kind": "fact",
                            "text": "Fairhaven",
                        }
                    ]
                }
            ),
            None,
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(Ollama, "chat", return_value=reply) as chat:
            self.assertEqual(consolidate_profile(ollama, [], [], [turn]).changes, [])
            chat.assert_called_once()

    def test_existing_profile_keys_are_migrated_to_the_user(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("""
                    CREATE TABLE memories (
                        id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                        embedding_model TEXT, embedding TEXT, kind TEXT, profile_key TEXT
                    )
                    """)
                connection.execute("""
                    CREATE UNIQUE INDEX memory_profile_key ON memories(profile_key)
                    WHERE profile_key IS NOT NULL
                    """)
                connection.execute("""
                    INSERT INTO memories VALUES (
                        9, 'user', '2026-12-01', 'Giheung', '', '[]', 'fact', 'friend_location'
                    )
                    """)
            store = MemoryStore(database)
            self.assertEqual(
                store.profile_memories(),
                [ProfileMemory("friend_location", "fact", "Giheung")],
            )
            (record,) = store.memory_records()
            self.assertEqual((record["id"], record["subject"]), (9, "user"))

    def test_subject_overview_preserves_scoped_facts_and_shared_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            date = "2026-12-01T12:00:00+00:00"
            text = "Mina brought the Atlas laptop to my studio."
            turn = SourceTurn(1, text, date)
            with patch.object(Ollama, "embed", return_value=(1.0,)):
                self.assertTrue(
                    store.finish_episode_batch(ollama, 0, 1, turn, text, None)
                )
            changes = [
                {
                    "action": "set",
                    "key": "location",
                    "kind": "fact",
                    "text": location,
                    "subject_name": name,
                    "subject_kind": kind,
                }
                for name, kind, location in (
                    ("Mina", "person", "Giheung"),
                    ("Atlas", "device", "Studio"),
                )
            ]
            with patch.object(
                Ollama,
                "chat",
                return_value=Reply(json.dumps({"changes": changes}), None),
            ):
                parsed = consolidate_profile(ollama, [], [], [turn]).changes
            assert parsed is not None
            self.assertTrue(store.finish_profile_batch(0, turn, [], parsed))

            store = MemoryStore(database)
            subjects = {subject.name: subject.id for subject in store.memory_subjects()}
            mina, atlas = subjects["Mina"], subjects["Atlas"]
            self.assertEqual(
                store.subject_episodes(mina), store.subject_episodes(atlas)
            )
            self.assertEqual(
                [memory.text for memory in store.subject_episodes(mina)], [text]
            )
            bulk = [
                ProfileChange(
                    "set",
                    ProfileMemory(f"interest_{index}", "fact", f"Interest {index}"),
                )
                for index in range(17)
            ]
            bulk.append(
                ProfileChange(
                    "set",
                    ProfileMemory(
                        "friend_of",
                        "fact",
                        "Mina is my friend.",
                        mina,
                        subjects["user"],
                    ),
                )
            )
            bulk.append(
                ProfileChange("set", ProfileMemory("location", "fact", "Suwon", mina))
            )
            self.assertTrue(
                store.finish_profile_batch(
                    1,
                    SourceTurn(2, "Mina moved to Suwon.", date),
                    store.profile_memories(),
                    bulk,
                )
            )
            locations = {
                memory.subject_id: memory.text
                for memory in store.profile_memories()
                if memory.key == "location"
            }
            self.assertEqual(locations, {mina: "Suwon", atlas: "Studio"})
            references = {
                record["reference"]
                for record in store.memory_records()
                if record["key"] == "location"
            }
            self.assertEqual(references, {"Mina.location", "Atlas.location"})
            with patch.object(Ollama, "embed", return_value=(1.0,)):
                matches = store.search(ollama, "location", include_profile=True)
            self.assertTrue(references <= {match.reference for match in matches})
            question = "What do you remember about me?"

            def chat(messages: list[Message], **options: object) -> Reply:
                if "tools" in options:
                    return Reply(
                        "",
                        None,
                        ToolCall(
                            "search_memories",
                            {
                                "query": "user profile",
                                "evidence": question,
                                "subject": "user",
                            },
                        ),
                    )
                tool_result = options["tool_result"]
                assert isinstance(tool_result, tuple)
                overview = json.loads(tool_result[1])
                self.assertEqual(len(overview["facts"]), 18)
                self.assertTrue(
                    any(fact["key"] == "interest_0" for fact in overview["facts"])
                )
                self.assertTrue(
                    any(fact["subject"] == "Mina" for fact in overview["facts"])
                )
                return Reply("Overview", None)

            with patch.object(Ollama, "chat", side_effect=chat):
                reply, recalled = respond_with_memory(
                    ollama, store, [], question, 0.5, 0.05
                )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "Overview")

    def test_profile_survives_reset_and_is_rewritten_after_correction(self) -> None:
        consolidated = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "profile.consolidated":
                consolidated.set()

        initial = {
            "changes": [
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noname",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "They often take riverside walks after work.",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "Suwon",
                },
            ]
        }
        correction_text = (
            "My name is Noma, but call me No. The detour was temporary. "
            "My friend lives in Giheung now."
        )
        correction = {
            "changes": [
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "user_name",
                    "kind": "fact",
                    "text": "No",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noma",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "No",
                },
                {
                    "action": "remove",
                    "subject_name": "user",
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "remove",
                    "subject_name": "user",
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "set",
                    "subject_name": "user",
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "Giheung",
                },
            ]
        }

        def chat(messages: list[Message], **options: object) -> Reply:
            if options.get("response_format"):
                data = json.loads(messages[-1]["content"])
                self.assertNotIn("memories", data)
                if data["new_turns"][0]["text"] == correction_text:
                    self.assertEqual(
                        data["new_turns"][0]["text"],
                        correction_text,
                    )
                    return Reply(json.dumps(correction), None)
                self.assertEqual(len(data["new_turns"]), 2)
                return Reply(json.dumps(initial), None)
            prompt = messages[0]["content"]
            self.assertIn("Noma", prompt)
            self.assertNotIn("Noname", prompt)
            self.assertIn('"text": "No"', prompt)
            self.assertNotIn("riverside walks", prompt)
            return Reply("Hey, No!", None)

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            store.save_turn(
                "My name is Noname. I walked by the river today. My friend lives in Suwon.",
                "Hi!",
            )
            store.save_turn("I took the same walk after work again.", "Nice.")
            with patch.object(Ollama, "chat", side_effect=chat):
                worker = MemoryWorker(
                    store, ollama, classifier=lambda *_: EpisodeDecision("skip")
                )
                try:
                    worker.resume()
                    self.assertTrue(consolidated.wait(3))
                    records = store.memory_records()
                    self.assertEqual(
                        {record["kind"] for record in records},
                        {"fact", "impression", "source"},
                    )
                    name_id = next(
                        record["id"] for record in records if record["kind"] == "fact"
                    )
                    consolidated.clear()
                    store.start_conversation()
                    store.save_turn(correction_text, "Okay.")
                    worker.resume()
                    self.assertTrue(consolidated.wait(3))
                finally:
                    worker.close()

                reopened = MemoryStore(database)
                reopened.start_conversation()
                reply, recalled = respond_with_memory(
                    ollama, reopened, [], "Hey!", 0.5, 0.05
                )
                self.assertEqual(reply.text, "Hey, No!")
                self.assertEqual(
                    next(
                        record["id"]
                        for record in reopened.memory_records()
                        if record["kind"] == "fact"
                    ),
                    name_id,
                )
                self.assertFalse(recalled)
                self.assertEqual(
                    {
                        record["key"]: record["text"]
                        for record in reopened.memory_records()
                        if record["key"] is not None
                    },
                    {
                        "user_name": "Noma",
                        "preferred_address": "No",
                        "friend_location": "Giheung",
                    },
                )
                self.assertEqual(
                    reopened.memory_inventory(),
                    {"fact": 1, "preference": 1, "impression": 1, "source": 3},
                )
