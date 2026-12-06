import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch

from events import Trace
from memory import MemoryStore, SourceTurn
from memory.episodes.classifier import EpisodeDecision
from memory.episodes.worker import MemoryWorker
from memory.profile import ProfileChange, ProfileMemory, consolidate_profile
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply, ToolCall


class ProfileMemoryTest(unittest.TestCase):
    def test_third_party_location_requires_an_explicit_subject(self) -> None:
        turn = SourceTurn(1, "ckc is living in pyeongtaek.", "2026-12-06T09:44:04Z")
        changes = [
            {
                "action": "set",
                "key": "location_ckc",
                "kind": "fact",
                "text": turn.text,
            },
            {
                "action": "set",
                "subject_id": None,
                "subject_name": "ckc",
                "subject_kind": "person",
                "key": "location",
                "kind": "fact",
                "text": "pyeongtaek",
            },
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                Ollama,
                "chat",
                return_value=Reply(json.dumps({"changes": changes}), None),
            ),
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            parsed = consolidate_profile(ollama, [], [], [turn])
            assert parsed is not None
            self.assertTrue(store.finish_profile_batch(0, turn, [], parsed))
            (record,) = store.memory_records()
            self.assertEqual(
                (record["subject"], record["key"], record["text"]),
                ("ckc", "location", "pyeongtaek"),
            )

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
                    "subject_id": None,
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
                parsed = consolidate_profile(ollama, [], [], [turn])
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
                    "subject_id": 1,
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noname",
                },
                {
                    "action": "set",
                    "subject_id": 1,
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "",
                },
                {
                    "action": "set",
                    "subject_id": 1,
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "They often take riverside walks after work.",
                },
                {
                    "action": "set",
                    "subject_id": 1,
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
                    "subject_id": 1,
                    "key": "user_name",
                    "kind": "fact",
                    "text": "No",
                },
                {
                    "action": "set",
                    "subject_id": 1,
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noma",
                },
                {
                    "action": "set",
                    "subject_id": 1,
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "No",
                },
                {
                    "action": "remove",
                    "subject_id": 1,
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "remove",
                    "subject_id": 1,
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "set",
                    "subject_id": 1,
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "Giheung",
                },
            ]
        }

        def chat(messages: list[Message], **options: object) -> Reply:
            if options.get("response_format"):
                data = json.loads(messages[-1]["content"])
                if data["memories"]:
                    self.assertIn("riverside_walks", str(data["memories"]))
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
                        {record["kind"] for record in records}, {"fact", "impression"}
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
                    },
                    {
                        "user_name": "Noma",
                        "preferred_address": "No",
                        "friend_location": "Giheung",
                    },
                )
                self.assertEqual(
                    reopened.memory_inventory(),
                    {"fact": 1, "preference": 1, "impression": 1},
                )
