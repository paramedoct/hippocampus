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
from ollama_client import Reply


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
            self.model.chat.return_value = Reply(
                json.dumps({"기억": [passage]}), None
            )
            version = store.memory_version()
            edits = consolidate_conversation(self.model, turns, store)
            self.assertTrue(
                store.finish_passages([turn for turn, _ in turns], version, edits)
            )
            self.assertEqual([note.text for note in store.notes()], [passage])
            self.assertEqual(self.model.chat.call_count, 1)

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
        store.notes.return_value = [Mock(id=i, text=p) for i, p in enumerate(passages)]
        store.score_passages.return_value = [0.9, 0.8, 0.7, 0.6]

        self.assertEqual(
            recall_passages(store, Mock(), "key", 0.2, budget=27),
            passages[:3],
        )

    def test_similar_corrections_preserve_prior_notes(self):
        self.store.notes.return_value = [Memory(1, "user", "", "Monday")]
        edits = plan_passages(self.model, self.store, ["Tuesday", "Tuesday"], 2)
        self.assertEqual(edits, [MemoryEdit("add", 2, text="Tuesday")])
        self.model.chat.assert_not_called()

    def test_semantic_match_beats_literal(self):
        self.store.notes.return_value = [
            Mock(id=1, text="key"),
            Mock(id=2, text="related"),
        ]
        self.store.score_passages.side_effect = None
        self.store.score_passages.return_value = [0.1, 0.9]
        self.assertEqual(
            recall_passages(self.store, self.model, "key", 0.2, 100), ["related"]
        )
