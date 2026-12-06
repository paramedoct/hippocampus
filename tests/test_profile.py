import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from events import Trace
from memory import MemoryStore
from memory.episodes.classifier import EpisodeDecision
from memory.episodes.worker import MemoryWorker
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply


class ProfileMemoryTest(unittest.TestCase):
    def test_profile_survives_reset_and_is_rewritten_after_correction(self) -> None:
        consolidated = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "profile.consolidated":
                consolidated.set()

        initial = {
            "changes": [
                {
                    "action": "set",
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noname",
                },
                {
                    "action": "set",
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "",
                },
                {
                    "action": "set",
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "They often take riverside walks after work.",
                },
                {
                    "action": "set",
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
                    "key": "user_name",
                    "kind": "fact",
                    "text": "No",
                },
                {
                    "action": "set",
                    "key": "user_name",
                    "kind": "fact",
                    "text": "Noma",
                },
                {
                    "action": "set",
                    "key": "preferred_address",
                    "kind": "preference",
                    "text": "No",
                },
                {
                    "action": "remove",
                    "key": "riverside_walks",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "remove",
                    "key": "friend_location",
                    "kind": "impression",
                    "text": "",
                },
                {
                    "action": "set",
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
