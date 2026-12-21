import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from memory.store import MemoryStore
from memory.recall.search import recall


class SearchTests(unittest.TestCase):
    def test_hybrid_recall(self):
        with TemporaryDirectory() as d:
            store = MemoryStore(Path(d) / "test.db")
            o = Mock(embedding_model="model")
            o.embed.return_value = [1.0, 0.0]
            n = store.remember(o, "user", "2026-01-01", "지현은 은하서점에서 일한다.")
            self.assertEqual(recall(store, o, "은하서점", 0.2, 3000).count(n.text), 1)
            self.assertIn(n.text, recall(store, o, "다니는 직장", 0.2, 3000))
            o.embed.return_value = [0.0, 1.0]
            self.assertIn(n.text, recall(store, o, "지현", 0.2, 3000))
            self.assertIn(n.text, recall(store, o, "은하서점", 0.2, 3000))
            self.assertLessEqual(len(recall(store, o, "지현", 0.2, 38).encode()), 38)
            self.assertEqual(recall(store, o, "무관", 0.2, 3000), "")
            store.edit_memory(n.id, "다른 내용", n.text)
            self.assertFalse(store.text_matches("은하서점"))
            self.assertEqual(store.text_matches("다른 내용")[0].id, n.id)
            store.delete_memory(n.id)
            self.assertFalse(store.text_matches("다른 내용"))
