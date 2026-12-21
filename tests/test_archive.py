import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.store import MemoryStore
from memory.types import MemoryEdit, SourceTurn


class ArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = MemoryStore(Path(temp.name) / "test.db")

    def queue(self, n: int = 1) -> list[tuple[SourceTurn, str | None]]:
        for i in range(n):
            self.db.save_turn(str(i), "answer")
        self.assertFalse(self.db.pending_conversation()[0])
        self.db.start_conversation()
        return self.db.pending_conversation()[0]

    def test_archive_survives_reset(self) -> None:
        turns = self.queue(12)
        ids = [t.id for t, _ in turns]
        self.assertTrue(self.db.finish_turns([t for t, _ in turns], [], []))
        self.assertEqual(self.db.archived_turns(ids), turns)
        self.assertEqual(MemoryStore(self.db.database).archived_turns(ids), turns)

    def test_entity_free_reopen(self) -> None:
        for i in range(2):
            turn = self.queue()[0][0]
            edit = MemoryEdit("add", turn.id, text=str(i))
            self.assertTrue(self.db.finish_turns([turn], self.db.notes(), [edit]))
            self.assertEqual(self.db.source_ids(self.db.notes()[0].id), (turn.id,))
        expected = self.db.notes()
        for _ in range(2):
            self.assertEqual(MemoryStore(self.db.database).notes(), expected)
        self.assertEqual(len(expected), 2)
        self.assertEqual(expected[0].entities, ())

    def test_retry_merge_once(self) -> None:
        for i in range(2):
            turn = self.queue()[0][0]
            self.db.finish_turns(
                [turn], self.db.notes(), [MemoryEdit("add", turn.id, text=str(i))]
            )
        turn = self.queue()[0][0]
        old = self.db.notes()
        ids = tuple(n.id for n in old)
        edit = MemoryEdit("replace", turn.id, ids[0], "merged", replaced_ids=ids)
        self.assertFalse(self.db.finish_turns([turn], [], [edit]))
        with self.assertRaises(KeyError):
            self.db.finish_turns(
                [turn], old, [edit, MemoryEdit("replace", turn.id, 999, "bad")]
            )
        self.db = MemoryStore(self.db.database)
        self.assertEqual(self.db.notes(), old)
        self.assertTrue(self.db.finish_turns([turn], old, [edit]))
        self.assertFalse(self.db.finish_turns([turn], old, [edit]))
        self.assertEqual(len(self.db.notes()), 1)
        self.assertEqual(self.db.source_ids(ids[0]), (1, 2, 3))

    def test_vector_failure_does_not_block_new_memory(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import OllamaError, Reply

        first = self.queue()[0][0]
        self.db.finish_turns([first], [], [MemoryEdit("add", first.id, text="old")])
        turns = self.queue()
        o = Mock(embedding_model="unavailable")
        o.chat.return_value = Reply("fresh", None)
        o.embed.side_effect = OllamaError("embedding service offline")
        edits = consolidate_conversation(o, turns, self.db)
        self.assertTrue(self.db.finish_turns([turns[0][0]], self.db.notes(), edits))
        self.assertEqual([n.text for n in self.db.notes()], ["fresh", "old"])
