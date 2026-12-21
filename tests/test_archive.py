import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.store import MemoryStore
from memory.types import MemoryEdit


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = MemoryStore(Path(temp.name) / "test.db")

    def queue(self, n=1):
        for i in range(n):
            self.db.save_turn(str(i), "answer")
        self.assertFalse(self.db.pending_conversation()[0])
        self.db.start_conversation()
        return self.db.pending_conversation()[0]

    def test_archive_survives_reset(self):
        turns = self.queue(12)
        ids = [t.id for t, _ in turns]
        self.assertTrue(self.db.finish_turns([t for t, _ in turns], [], []))
        self.assertEqual(self.db.archived_turns(ids), turns)
        self.assertEqual(MemoryStore(self.db.database).archived_turns(ids), turns)

    def test_entity_free_reopen(self):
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
