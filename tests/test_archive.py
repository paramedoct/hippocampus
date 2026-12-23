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
        o.chat.side_effect = [
            Reply(text, None)
            for text in (
                '{"summary":"fresh"}',
                '{"reason":"Comparison","ids":[]}',
                '{"action":"add","ids":[],"text":"fresh"}',
            )
        ]
        o.embed.side_effect = OllamaError("embedding service offline")
        edits = consolidate_conversation(o, turns, self.db)
        self.assertTrue(self.db.finish_turns([turns[0][0]], self.db.notes(), edits))
        self.assertEqual([n.text for n in self.db.notes()], ["fresh", "old"])
        o.embed.assert_not_called()

    def test_midnight_within_one_exchange(self) -> None:
        from datetime import datetime
        from unittest.mock import Mock, patch
        from zoneinfo import ZoneInfo

        from conversation.session import TurnInput, run_conversation
        from memory.compaction import compact_dialogue
        from ollama_client import Ollama, Reply

        start = datetime.fromisoformat("2026-12-21T14:59:00+00:00")
        end = datetime.fromisoformat("2026-12-21T15:01:00+00:00")
        with (
            patch("conversation.session.datetime", create=True) as clock,
            patch("memory.store.datetime") as done,
            patch.object(Ollama, "chat", return_value=Reply("내일", None)),
        ):
            clock.now.return_value = start
            done.now.return_value = end
            inputs = iter([TurnInput("내일", 0.2, 0.04)])
            run_conversation(
                self.db,
                Ollama("http://localhost", "test", "test", 1),
                lambda: next(inputs, None),
                (0.2, 0.04),
            )
        self.db.start_conversation()
        turns = MemoryStore(self.db.database).pending_conversation()[0]
        self.assertEqual(turns, self.db.archived_turns([1]))
        o = Mock()
        o.chat.return_value = Reply('{"summary": "result"}', None)
        compact_dialogue(o, turns, ZoneInfo("Asia/Seoul"))
        body = o.chat.call_args.args[0][-1]["content"]
        self.assertIn("2026-12-22", body)
        self.assertIn("2026-12-23", body)

    def test_migrate_twice(self) -> None:
        from memory.migration import migrate_passages

        turn = self.queue()[0][0]
        edit = MemoryEdit("add", turn.id, text="First.\n\nSecond.")
        self.db.finish_turns([turn], [], [edit])
        with self.db._connection(write=True) as db:
            db.execute("DROP TABLE IF EXISTS passage_schema")
            db.execute("""CREATE TRIGGER one_memory_document BEFORE INSERT ON memory_notes
                        BEGIN SELECT RAISE(ABORT, 'blocked'); END""")
            migrate_passages(db)
            migrate_passages(db)
        rows = [(n.text, self.db.source_ids(n.id)) for n in self.db.notes()]
        self.assertEqual(rows, [("First.", (turn.id,)), ("Second.", (turn.id,))])
        note = self.db.notes()[0]
        self.db.edit_memory(note.id, "Changed.", note.text)
        self.assertEqual(self.db.notes()[0].text, "Changed.")

    def test_delete_during_review(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import Reply

        turn = self.queue()[0][0]
        edit = MemoryEdit("add", turn.id, text="First.")
        self.db.finish_passages([turn], self.db.memory_version(), [edit])
        pending = self.queue()
        batch = [pending[0][0]]
        model = Mock()
        summary = '{"summary":"First.\\nIndependent."}'
        add = '{"action":"add","ids":[],"text":"Independent."}'
        model.chat.side_effect = [
            Reply(text, None)
            for text in (
                summary,
                '{"reason":"Comparison","ids":[1]}',
                '{"action":"link","ids":[1],"text":""}',
                '{"reason":"Comparison","ids":[]}',
                add,
                summary,
                add,
            )
        ]
        version = self.db.memory_version()
        edits = consolidate_conversation(model, pending, self.db)
        self.db.delete_memory(self.db.notes()[0].id)
        self.assertFalse(self.db.finish_passages(batch, version, edits))
        self.assertEqual(self.db.pending_conversation()[0], pending)
        self.db = MemoryStore(self.db.database)
        version = self.db.memory_version()
        edits = consolidate_conversation(model, pending, self.db)
        self.assertTrue(self.db.finish_passages(batch, version, edits))
        self.assertFalse(self.db.finish_passages(batch, version, edits))
        self.assertEqual([n.text for n in self.db.notes()], ["Independent."])

    def test_duplicate_links_sources_after_full_review(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import Reply

        model = Mock()
        model.chat.side_effect = [
            Reply(text, None)
            for text in (
                '{"summary":"Same."}',
                '{"action":"add","ids":[],"text":"Same."}',
                '{"summary":"Same."}',
                '{"reason":"Comparison","ids":[1]}',
                '{"action":"link","ids":[1],"text":""}',
                '{"summary": ""}',
            )
        ]
        for _ in range(3):
            turns = self.queue()
            version = self.db.memory_version()
            edits = consolidate_conversation(model, turns, self.db)
            self.assertTrue(self.db.finish_passages([turns[0][0]], version, edits))
        (note,) = self.db.notes()
        self.assertEqual(self.db.source_ids(note.id), (1, 2))
        self.assertEqual(self.db.pending_conversation(), ([], None))

    def test_partial_review_failure_keeps_queue_and_notes(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import OllamaError, Reply

        turn = self.queue()[0][0]
        self.db.finish_turns([turn], [], [MemoryEdit("add", turn.id, text="Old.")])
        pending = self.queue()
        model = Mock()
        model.chat.side_effect = [
            Reply('{"summary":"First.\\nSecond."}', None),
            Reply('{"reason":"Comparison","ids":[1]}', None),
            Reply('{"action":"merge","ids":[1],"text":"Draft."}', None),
            Reply('{"1":{"topic":"Test","covered":true}}', None),
            OllamaError("Interrupted"),
        ]
        with self.assertRaises(OllamaError):
            consolidate_conversation(model, pending, self.db)
        self.assertEqual(self.db.pending_conversation()[0], pending)
        self.assertEqual([n.text for n in self.db.notes()], ["Old."])

    def test_retire_legacy_candidate_index_without_changing_notes(self) -> None:
        turn = self.queue()[0][0]
        self.db.finish_turns([turn], [], [MemoryEdit("add", turn.id, text="Saved.")])
        original = self.db.notes()
        version = self.db.memory_version()
        with self.db._connection(write=True) as db:
            db.execute("CREATE TABLE memory_terms(term TEXT, note_id INTEGER)")
            db.execute("CREATE TABLE pending_terms(id INTEGER PRIMARY KEY)")
            db.execute("""CREATE TRIGGER terms_UPDATE AFTER UPDATE ON memory_notes
                         BEGIN INSERT INTO pending_terms VALUES(new.id); END""")
        reopened = MemoryStore(self.db.database)
        self.assertEqual(reopened.notes(), original)
        self.assertEqual(reopened.memory_version(), version)
        self.assertEqual(reopened.source_ids(original[0].id), (turn.id,))
        reopened.edit_memory(original[0].id, "Updated.", original[0].text)
        self.assertGreater(reopened.memory_version(), version)
        with reopened._connection() as db:
            self.assertEqual(
                db.execute(
                    "SELECT name FROM sqlite_master WHERE name IN ('memory_terms','pending_terms','terms_UPDATE')"
                ).fetchall(),
                [],
            )
