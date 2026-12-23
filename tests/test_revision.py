import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from memory.extraction import consolidate_conversation
from memory.recall.search import recall_passages
from memory.revision import plan_passages
from memory.store import MemoryStore
from memory.types import Memory, MemoryEdit
from ollama_client import OllamaError, Reply, ToolCall


def call(name: str, **args: object) -> Reply:
    return Reply("", None, ToolCall(name + "_memory", args))


class RevisionTests(unittest.TestCase):
    def test_one_experience_survives_extraction_and_storage(self) -> None:
        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "notes.db")
            for text in (
                "I went to Cedar Bakery.",
                "The bread was warm.",
                "I will return on Monday.",
            ):
                store.save_turn(text, "Okay.")
            store.start_conversation()
            turns, _ = store.pending_conversation()
            passage = "The user enjoyed warm bread at Cedar Bakery. They plan to return on Monday."
            self.model.chat.side_effect = [
                Reply(
                    json.dumps({"text": passage}),
                    None,
                ),
                Reply(
                    json.dumps({"memories": [{"entity": "User", "text": passage}]}),
                    None,
                ),
                Reply(
                    json.dumps(
                        {"name": "add_memory", "arguments": {"passage": passage}}
                    ),
                    None,
                ),
            ]
            version = store.memory_version()
            edits = consolidate_conversation(self.model, turns, store)
            self.assertTrue(
                store.finish_passages([turn for turn, _ in turns], version, edits)
            )
            self.assertEqual([note.text for note in store.notes()], [passage])
            self.assertEqual(self.model.chat.call_count, 3)

    def setUp(self) -> None:
        self.model = Mock(embedding_model="offline")
        self.store = Mock()
        self.store.notes.return_value = []
        self.store.score_passages.side_effect = lambda model, query, parts: (
            [0.0] * len(parts)
        )

    def test_recall_limits_passages_by_byte_budget(self) -> None:
        passages = ["key A", "key B", "key C", "key D"]
        store = Mock()
        store.notes.return_value = [Mock(id=1, text="\n".join(passages))]
        store.score_passages.return_value = [0.9, 0.8, 0.7, 0.6]

        self.assertEqual(
            recall_passages(store, Mock(), "key", 0.2, budget=27),
            passages[:3],
        )

    def test_rank_and_scope_full_candidates(self) -> None:
        self.store.notes.return_value = [
            Memory(i, "user", "", f"Record {i}. Extra.") for i in range(1, 1001)
        ]
        self.store.score_passages.side_effect = lambda model, q, parts: list(
            range(len(parts))
        )
        self.model.chat.return_value = call("update", id="m1", passage="Corrected.")
        edits = plan_passages(self.model, self.store, ["Unrelated wording"], 1)
        self.assertEqual(
            edits, [MemoryEdit("replace", 1, 1000, "Corrected.", replaced_ids=(1000,))]
        )
        data = json.loads(self.model.chat.call_args.args[0][-1]["content"])
        self.assertEqual(data["candidates"]["m1"], "Record 1000. Extra.")
        self.assertLess(len(data["candidates"]), 1000)
        self.model.chat.assert_called_once()

    def test_merge_correct_repeat_and_separate_date(self) -> None:
        self.model.chat.side_effect = [
            call("add", passage="Monday 2 PM"),
            call("merge", id="m1", passage="Monday 2 PM at school"),
            call("update", id="m1", passage="Monday 3 PM at school"),
            call("ignore"),
            call("ignore"),
            call("add", passage="Tuesday 2 PM"),
        ]
        edits = plan_passages(
            self.model,
            self.store,
            ["Monday 2 PM", "School", "3 PM", "3 PM", "Three", "Tuesday 2 PM"],
            1,
        )
        self.assertEqual(
            edits,
            [
                MemoryEdit("add", 1, text="Monday 3 PM at school"),
                MemoryEdit("add", 1, text="Tuesday 2 PM"),
            ],
        )
        self.assertIn("Monday 2 PM at school", str(self.model.chat.call_args_list[2]))
        self.assertEqual(self.model.chat.call_count, 6)

    def test_invalid_decisions(self) -> None:
        self.store.notes.return_value = [Memory(42, "user", "", "Old")]
        valid = ToolCall("ignore_memory", {})
        for reply in [
            Reply("ignore_memory", None),
            Reply("", None, valid, "length"),
            Reply("", None, valid, additional_tool_calls=(valid,)),
            call("delete"),
            call("ignore", extra=True),
            call("add", passage=" "),
            call("update", id="42", passage="New"),
            call("split", id="m1", passages=["one"]),
            call("split", id="m1", passages=["one", 1]),
            call("merge", id="m1", passage=["wrong"]),
        ]:
            self.model.chat.return_value = reply
            with self.assertRaises(OllamaError):
                plan_passages(self.model, self.store, ["New"], 1)

    def test_context_overflow_defers_without_truncation(self) -> None:
        self.store.notes.return_value = [Memory(1, "user", "", "a" * 9000)]
        with self.assertRaises(OllamaError):
            plan_passages(self.model, self.store, ["New"], 1)
        self.model.chat.assert_not_called()

    def test_split_then_correct_child_in_same_batch(self) -> None:
        self.store.notes.return_value = [Memory(1, "user", "", "A and B")]
        self.model.chat.side_effect = [
            call("split", id="m1", passages=["A", "B"]),
            call("update", id="m2", passage="Updated B"),
        ]
        self.assertEqual(
            plan_passages(self.model, self.store, ["A", "New B"], 1),
            [
                MemoryEdit(
                    "replace", 1, 1, "A", replaced_ids=(1,), split_off=("Updated B",)
                )
            ],
        )

    def test_split_preserves_passage_and_refreshes_time(self) -> None:
        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "notes.db")
            old = "독서 모임은 오후 3시에 열린다."
            other = "사용자는 수영을 배운다."
            fresh = "독서 모임은 오후 5시에 열린다."
            store.save_turn("First", "")
            store.start_conversation()
            turns, _ = store.pending_conversation()
            first = turns[0][0]
            store.finish_turns(
                [first], [], [MemoryEdit("add", first.id, text=old + " " + other)]
            )
            key = store.notes()[0].id
            store.save_turn("Second", "")
            store.start_conversation()
            turns, _ = store.pending_conversation()
            model = Mock(embedding_model="offline")
            model.embed.return_value = (1.0,)
            model.embed_many.return_value = [(1.0,), (1.0,)]
            model.chat.side_effect = [
                Reply(
                    json.dumps({"text": fresh}),
                    None,
                ),
                Reply(
                    json.dumps({"memories": [{"entity": "User", "text": fresh}]}), None
                ),
                call("split", id="m1", passages=[fresh, other]),
            ]
            edits = consolidate_conversation(model, turns, store)
            self.assertTrue(
                store.finish_passages([turns[0][0]], store.memory_version(), edits)
            )
            rows = {note.text: note for note in MemoryStore(store.database).notes()}
            self.assertEqual(set(rows), {fresh, other})
            self.assertEqual(rows[fresh].id, key)
            self.assertEqual(rows[fresh].event_time, "17:00")
            self.assertEqual(rows[other].spoken_at, first.spoken_at)
