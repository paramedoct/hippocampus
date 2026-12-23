import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from memory.extraction import consolidate_conversation
from memory.recall.search import recall_passages
from memory.revision import plan_passages
from memory.store import MemoryStore
from memory.types import Memory, MemoryEdit
from ollama_client import OllamaError, Reply


def selection(*ids: int) -> Reply:
    return Reply(json.dumps({"reason": "Comparison", "ids": ids}), None)


def covered(*ids: int) -> Reply:
    return Reply(
        json.dumps({str(key): {"topic": "Topic", "covered": True} for key in ids}), None
    )


def decision(action: str, ids: list[int], text: str = "") -> Reply:
    return Reply(json.dumps({"action": action, "ids": ids, "text": text}), None)


class RevisionTests(unittest.TestCase):
    def test_saves_fixed_summary_and_updates_only_confirmed_passage(self) -> None:
        original = "우편함 열쇠는 신발장 윗칸에 있다.\n독서 모임은 은하서점에서 열린다."
        fresh = "우편함 열쇠는 식탁 옆 파란 서랍에 있다.\n서희는 여수로 이사한다."
        ollama = Mock(embedding_model="offline")

        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.db")
            store.save_turn("Old input", "")
            store.start_conversation()
            queued, _ = store.pending_conversation()
            old = queued[0][0]
            self.assertTrue(
                store.finish_turns(
                    [old],
                    [],
                    [
                        MemoryEdit("add", old.id, text=line)
                        for line in original.splitlines()
                    ],
                )
            )
            other, document = store.notes()
            ollama.chat.side_effect = [
                selection(document.id),
                decision("correct", [document.id], fresh.splitlines()[0]),
                covered(document.id),
                selection(),
                decision("add", [], fresh.splitlines()[1]),
            ]
            store.save_turn("New input", "")
            store.start_conversation()
            queued, _ = store.pending_conversation()
            version = store.memory_version()
            with patch(
                "memory.extraction.compact_passages", return_value=fresh.splitlines()
            ):
                edits = consolidate_conversation(ollama, queued, store)
            self.assertTrue(
                store.finish_passages([item[0] for item in queued], version, edits)
            )
            rows = {note.text: note.id for note in store.notes()}
            self.assertEqual(rows[fresh.splitlines()[0]], document.id)
            self.assertIn(fresh.splitlines()[1], rows)
            self.assertEqual(rows[other.text], other.id)
            self.assertEqual(len(rows), 3)
            self.assertIn(
                "은하서점", ollama.chat.call_args_list[0].args[0][-1]["content"]
            )
            self.assertEqual(store.source_ids(document.id), (old.id, queued[0][0].id))
            ollama.embed.side_effect = OllamaError("offline")
            self.assertEqual(
                recall_passages(store, ollama, "우편함 열쇠는 어디 있어?", 0.2, 1200),
                ["우편함 열쇠는 식탁 옆 파란 서랍에 있다."],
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

    def test_full_review_and_model_authored_merge(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [
            Memory(i, "user", "", "x" * 500 + str(i)) for i in range(1, 9)
        ]
        model.chat.side_effect = [
            selection(1, 8),
            decision("merge", [1, 8], "Combined."),
            covered(1, 8),
        ]
        edits = plan_passages(model, store, ["Unrelated vocabulary."], 9)
        payload = model.chat.call_args_list[0].args[0][-1]["content"]
        for note in store.notes():
            self.assertIn(note.text, payload)
        self.assertEqual(
            edits, [MemoryEdit("replace", 9, 1, "Combined.", replaced_ids=(1, 8))]
        )

    def test_pending_correction_and_exact_repeat(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = []
        model.chat.side_effect = [
            decision("add", [], "Four."),
            selection(-1),
            decision("correct", [-1], "Five."),
            covered(-1),
            selection(-2),
            decision("link", [-2]),
        ]
        self.assertEqual(
            plan_passages(model, store, ["Four.", "Five.", "Five."], 1),
            [MemoryEdit("add", 1, text="Five.")],
        )

    def test_invalid_reference(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [Memory(1, "user", "", "Same.")]
        for replies in [
            [selection(2)],
            [selection(1), decision("merge", [2], "New")],
            [selection(1), decision("correct", [1], "")],
        ]:
            model.chat.side_effect = replies
            with self.assertRaises(OllamaError):
                plan_passages(model, store, ["Same."], 2)

    def test_all_pages_and_rolling_draft(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [
            Memory(i, "user", "", str(i) * 7000) for i in (1, 2, 3)
        ]
        model.chat.side_effect = [
            selection(1),
            selection(),
            selection(3),
            decision("merge", [1], "First draft."),
            decision("merge", [3], "Final draft."),
            covered(1),
            covered(3),
        ]
        edits = plan_passages(model, store, ["New."], 4)
        self.assertEqual(
            edits, [MemoryEdit("replace", 4, 1, "Final draft.", replaced_ids=(1, 3))]
        )
        self.assertIn(
            "First draft.", model.chat.call_args_list[4].args[0][-1]["content"]
        )

    def test_long_memory_and_keep(self) -> None:
        store, model = Mock(), Mock()
        text = "long" * 5000
        store.notes.return_value = [Memory(7, "user", "", text)]
        model.chat.side_effect = [
            selection(7),
            selection(7),
            decision("keep", []),
        ]
        self.assertEqual(plan_passages(model, store, ["New."], 2), [])
        parts = [
            json.loads(call.args[0][-1]["content"])["memories"][0]
            for call in model.chat.call_args_list[:-1]
        ]
        self.assertEqual([item["part"] for item in parts], [0, 1])
        self.assertEqual("".join(item["text"] for item in parts), text)

    def test_return_to_original_after_correction(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [Memory(1, "user", "", "Four.")]
        model.chat.side_effect = [
            selection(1),
            decision("correct", [1], "Five."),
            covered(1),
            selection(1, -1),
            decision("correct", [-1], "Four."),
            covered(-1),
        ]
        edits = plan_passages(model, store, ["Five.", "Four."], 2)
        self.assertEqual(
            edits, [MemoryEdit("replace", 2, 1, "Four.", replaced_ids=(1,))]
        )

    def test_model_protects_uncovered_candidate(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [
            Memory(1, "user", "", "Morning coffee."),
            Memory(2, "user", "", "Baseball."),
        ]
        model.chat.side_effect = [
            selection(1, 2),
            decision("merge", [1, 2], "Morning coffee, preferably Americano."),
            Reply(
                '{"1":{"topic":"Coffee","covered":true},"2":{"topic":"Baseball","covered":false}}',
                None,
            ),
        ]
        edits = plan_passages(model, store, ["Prefers Americano."], 3)
        self.assertEqual(edits[0].replaced_ids, (1,))

    def test_incomplete_source_verdict_is_rejected(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [Memory(i, "user", "", "Note.") for i in (1, 2)]
        model.chat.side_effect = [
            selection(1, 2),
            decision("merge", [1, 2], "Draft."),
            covered(1),
        ]
        with self.assertRaises(OllamaError):
            plan_passages(model, store, ["New."], 3)

    def test_no_approved_source_preserves_existing_memory(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [Memory(1, "user", "", "Morning coffee.")]
        model.chat.side_effect = [
            selection(1),
            decision("merge", [1], "New."),
            Reply('{"1":{"topic":"Coffee","covered":false}}', None),
            decision("add", [], "New."),
        ]
        self.assertEqual(
            plan_passages(model, store, ["New."], 3),
            [MemoryEdit("add", 3, text="New.")],
        )
