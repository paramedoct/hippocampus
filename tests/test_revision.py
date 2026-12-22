import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from memory.extraction import consolidate_conversation
from memory.recall.search import recall_passages
from memory.store import MemoryStore
from memory.types import MemoryEdit
from ollama_client import OllamaError, Reply, ToolCall


class RevisionTests(unittest.TestCase):
    def test_saves_fixed_summary_and_updates_only_confirmed_passage(self) -> None:
        original = "우편함 열쇠는 신발장 윗칸에 있다.\n독서 모임은 은하서점에서 열린다."
        fresh = "우편함 열쇠는 식탁 옆 파란 서랍에 있다.\n서희는 여수로 이사한다."
        ollama = Mock(embedding_model="offline")
        ollama.chat.return_value = Reply(
            "", None, ToolCall("replace_passages", {"ids": [0]})
        )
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
            self.assertNotIn("은하서점", ollama.chat.call_args.args[0][-1]["content"])
            self.assertNotIn("서희", ollama.chat.call_args.args[0][-1]["content"])
            ollama.chat.assert_called_once()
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

    def test_correction_chain(self) -> None:
        from memory.revision import plan_passages

        store = Mock()
        store.passage_candidates.return_value = []
        model = Mock()
        model.chat.return_value = Reply(
            "", None, ToolCall("replace_passages", {"ids": [0]})
        )
        edits = plan_passages(
            model,
            store,
            [
                "Meeting at four.",
                "Meeting at five.",
                "Meeting at six.",
                "Meeting at six.",
            ],
            1,
        )
        self.assertEqual(
            [(e.action, e.text) for e in edits], [("add", "Meeting at six.")]
        )
        self.assertEqual(model.chat.call_count, 2)
        model.chat.return_value = Reply(
            "", None, ToolCall("replace_passages", {"ids": []})
        )
        self.assertEqual(
            len(
                plan_passages(
                    model, store, ["Meeting at four and dinner.", "Meeting at six."], 1
                )
            ),
            2,
        )

    def test_return_to_original_after_pending_correction(self) -> None:
        from memory.revision import plan_passages
        from memory.types import Memory

        model = Mock()
        model.chat.side_effect = [
            Reply("", None, ToolCall("replace_passages", {"ids": ids}))
            for ids in ([], [0])
        ]
        store = Mock()
        store.passage_candidates.return_value = [
            Memory(1, "user", "2026-01-01", "Meeting at four.")
        ]
        edits = plan_passages(model, store, ["Meeting at five.", "Meeting at four."], 2)
        self.assertEqual([(e.action, e.memory_id) for e in edits], [("link", 1)])
