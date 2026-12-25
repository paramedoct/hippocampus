import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from memory.recall.search import recall
from memory.store import MemoryStore


class SearchTests(unittest.TestCase):
    def test_hybrid_recall(self) -> None:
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


class RecallTests(unittest.TestCase):
    def test_recall_passages_excludes_memory_already_in_context(self) -> None:
        from memory.recall.retrieval import recall_passages
        from ollama_client import Reply

        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "test.db")
            ollama = Mock(embedding_model="model")
            ollama.embed.return_value = (1.0, 0.0)
            ollama.embed_many.return_value = [(1.0, 0.0)]
            ollama.chat.return_value = Reply("answer", None)
            store.remember(
                ollama,
                "user",
                "2026-01-01",
                "Mira teaches music.",
            )

            passages = recall_passages(
                store,
                ollama,
                "What does Mira teach?",
                0.2,
                1200,
                excluded_texts={"Mira teaches music."},
            )

            self.assertEqual(passages, [])

    def test_direct_recall_uses_passages_and_no_tools(self) -> None:
        from memory.recall.retrieval import respond_with_retrieval
        from ollama_client import Reply

        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "test.db")
            ollama = Mock(embedding_model="model")
            ollama.embed.return_value = (1.0, 0.0)
            ollama.embed_many.return_value = [(1.0, 0.0), (0.0, 1.0)]
            ollama.chat.return_value = Reply("부산.", None)
            note = store.remember(
                ollama,
                "user",
                "2026-01-01",
                "지현은 부산으로 이사한다.",
            )

            store.remember(
                ollama,
                "user",
                "2025-01-01",
                "독서 모임은 은하서점에서 열린다.",
                entities=("Club",),
            )
            for _ in range(2):
                response = respond_with_retrieval(
                    ollama,
                    store,
                    [],
                    "지현은 어디로 이사해?",
                    min_score=0.2,
                    system_prompt="짧게 답하세요.",
                )
                self.assertEqual(response.text, "부산.")
                self.assertTrue(response.used_memory)
                messages = ollama.chat.call_args.args[0]
                self.assertIn("짧게 답하세요.", messages[0]["content"])
                self.assertTrue(
                    messages[0]["content"].endswith("\n지현은 부산으로 이사한다.")
                )
                self.assertNotIn("은하서점", messages[0]["content"])
                self.assertEqual(messages[-1]["role"], "user")
                self.assertEqual(
                    sum(message["content"].count(note.text) for message in messages), 1
                )
                self.assertNotIn("tools", ollama.chat.call_args.kwargs)
                self.assertNotIn("tool_result", ollama.chat.call_args.kwargs)
            self.assertEqual(ollama.chat.call_count, 2)
            ollama.embed_many.assert_called_once()

            updated = "지현은 서울로 이사한다."
            self.assertTrue(store.edit_memory(note.id, updated, note.text))
            ollama.embed_many.return_value = [(1.0, 0.0)]
            respond_with_retrieval(
                ollama,
                store,
                [],
                "지현은 어디로 이사해?",
                min_score=0.2,
                system_prompt="",
            )
            message = ollama.chat.call_args.args[0][0]["content"]
            self.assertIn(updated, message)
            self.assertNotIn("부산", message)

    def test_failed_search_answers_without_memory(self) -> None:
        import sqlite3

        from memory.recall.retrieval import respond_with_retrieval
        from ollama_client import Reply

        store = Mock()
        store.notes.side_effect = sqlite3.OperationalError("busy")
        ollama = Mock()
        ollama.chat.return_value = Reply("final", None)
        response = respond_with_retrieval(
            ollama, store, [], "hello", min_score=0.2, system_prompt=""
        )
        self.assertEqual(response.text, "final")
        self.assertFalse(response.used_memory)
        ollama.chat.assert_called_once_with(
            [{"role": "user", "content": "hello"}], temperature=0
        )
