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

    def test_failed_batch_is_held_until_reset(self) -> None:
        from threading import Event
        from unittest.mock import Mock, patch

        from memory.worker import MemoryWorker
        from ollama_client import OllamaError, Reply

        queued = self.queue()
        model = Mock()
        model.chat.side_effect = [
            OllamaError("invalid"),
            Reply(
                '{"memories":[{"turn_ids":[1], "user_summary":"", "assistant_summary":""}]}',
                None,
            ),
        ]
        held, finished = Event(), Event()

        def observe(event: str, **fields: object) -> None:
            if event == "memory.extraction_postponed" and fields.get("held"):
                held.set()
            if event == "memory.extraction_finished":
                finished.set()

        model.debug.side_effect = observe
        with patch.dict("os.environ", {"HIPPOCAMPUS_MEMORY_RETRIES": "0"}):
            worker = MemoryWorker(self.db, model)
        try:
            worker.resume()
            self.assertTrue(held.wait(3))
            worker.resume()
            self.assertFalse(finished.wait(0.5))
            self.assertEqual(self.db.pending_conversation(include_held=True)[0], queued)
            worker.retry_requested.set()
            worker.resume()
            self.assertTrue(finished.wait(3))
            self.assertEqual(self.db.pending_conversation()[0], [])
        finally:
            worker.close()

    def test_consolidated_dialogue_is_discarded(self) -> None:
        turns = self.queue(12)
        reopened = MemoryStore(self.db.database)
        self.assertEqual(reopened.pending_conversation()[0], turns)
        batch = [turn for turn, _ in turns]
        edit = MemoryEdit("add", batch[-1].id, text="Summary.")
        self.assertTrue(reopened.finish_turns(batch, [], [edit]))
        reopened = MemoryStore(reopened.database)
        self.assertEqual([note.text for note in reopened.notes()], ["Summary."])
        self.assertEqual(reopened.pending_conversation(), ([], None))
        with reopened._connection() as db:
            self.assertEqual(db.execute("SELECT * FROM memory_queue").fetchall(), [])
            self.assertEqual(
                db.execute("SELECT * FROM conversation_turns").fetchall(), []
            )
            self.assertIsNone(
                db.execute(
                    "SELECT name FROM sqlite_master WHERE name='archived_turns'"
                ).fetchone()
            )

    def test_failed_batch_does_not_block_newer_batch(self) -> None:
        from threading import Event
        from unittest.mock import Mock, patch
        from memory.worker import MemoryWorker
        from ollama_client import OllamaError, Reply

        self.queue()
        self.db.save_turn("New conversation", "New answer")
        self.db.start_conversation()
        finished = Event()
        model = Mock()
        model.chat.side_effect = [
            OllamaError("invalid"),
            Reply('{"memories":[{"turn_ids":[2],"user_summary":"New memory","assistant_summary":""}]}', None),
        ]
        model.debug.side_effect = lambda event, **fields: (
            finished.set() if event == "memory.extraction_finished" else None
        )
        with patch.dict("os.environ", {"HIPPOCAMPUS_MEMORY_RETRIES": "0"}):
            worker = MemoryWorker(self.db, model)
        try:
            worker.resume()
            self.assertTrue(finished.wait(3), "A failed batch blocked the newer conversation")
            self.assertEqual([n.text for n in self.db.notes()], ["New memory"])
            reopened = MemoryStore(self.db.database)
            self.assertEqual(reopened.pending_conversation(), ([], None))
            self.assertEqual(reopened.consolidation_queue()[0]["status"], "held")
        finally:
            worker.close()

    def test_discarded_running_batch_cannot_save_late_result(self) -> None:
        turns = self.queue(2)
        batch = [turn for turn, _ in turns]
        version = self.db.memory_version()
        self.assertTrue(self.db.control_consolidation(batch[0].id, "discard"))
        self.assertFalse(self.db.finish_passages(
            batch, version, [MemoryEdit("add", batch[-1].id, text="Late result")]
        ))
        self.assertEqual(self.db.notes(), [])
        self.assertEqual(self.db.consolidation_queue(), [])

    def test_retry_releases_only_selected_held_conversation(self) -> None:
        first = self.queue()[0][0].id
        self.db.save_turn("Second conversation", "Answer")
        self.db.start_conversation()
        self.db.hold_conversation(first)
        self.db.hold_conversation(first + 1)
        self.assertTrue(self.db.control_consolidation(first + 1, "retry"))
        pending, _ = self.db.pending_conversation()
        self.assertEqual([turn.text for turn, _ in pending], ["Second conversation"])

    def test_manual_consolidation_preserves_active_chat(self) -> None:
        self.db.save_turn("Current conversation", "Current answer")
        history = self.db.load_recent_messages(3)
        self.assertEqual(self.db.consolidation_queue()[0]["status"], "collecting")
        self.db.prepare_consolidation()
        pending, _ = self.db.pending_conversation()
        self.assertEqual([turn.text for turn, _ in pending], ["Current conversation"])
        self.assertEqual(self.db.load_recent_messages(3), history)

    def test_upgrade_discards_sources_and_preserves_pending_timestamp(self) -> None:
        turn = self.queue()[0][0]
        self.db.finish_turns([turn], [], [MemoryEdit("add", turn.id, text="Saved.")])
        expected = self.db.notes()
        self.db.save_turn("Pending.", "Answer.")
        self.db.start_conversation()
        pending = self.db.pending_conversation()
        with self.db._connection(write=True) as db:
            db.execute("""CREATE TABLE archived_turns (
                id INTEGER PRIMARY KEY, text TEXT, spoken_at TEXT, assistant_text TEXT,
                assistant_spoken_at TEXT)""")
            db.execute(
                "INSERT INTO archived_turns VALUES (1, 'Original.', ?, 'Reply.', ?)",
                (turn.spoken_at, turn.assistant_spoken_at),
            )
            db.execute("""INSERT INTO archived_turns
                SELECT id, text, spoken_at, assistant_text, assistant_spoken_at FROM memory_queue""")
            db.execute("ALTER TABLE memory_queue DROP COLUMN assistant_spoken_at")
            db.execute("""CREATE TABLE note_sources (
                note_id INTEGER REFERENCES memory_notes(id) ON DELETE CASCADE,
                turn_id INTEGER REFERENCES archived_turns(id))""")
            db.execute("INSERT INTO note_sources VALUES (?, 1)", (expected[0].id,))
            db.execute("CREATE TABLE note_mentions (note_id INTEGER, spoken_at TEXT)")
            db.execute(
                "CREATE TABLE passage_origin (note_id INTEGER, document_id INTEGER)"
            )
        for _ in range(2):
            reopened = MemoryStore(self.db.database)
            self.assertEqual(reopened.notes(), expected)
            self.assertEqual(reopened.pending_conversation(), pending)
            with reopened._connection() as db:
                self.assertEqual(
                    db.execute("""SELECT name FROM sqlite_master
                    WHERE name IN ('archived_turns', 'note_sources', 'note_mentions', 'passage_origin')""").fetchall(),
                    [],
                )

    def test_entity_free_reopen(self) -> None:
        for i in range(2):
            turn = self.queue()[0][0]
            edit = MemoryEdit("add", turn.id, text=str(i))
            self.assertTrue(self.db.finish_turns([turn], self.db.notes(), [edit]))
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

    def test_summary_failure_preserves_queue(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import OllamaError

        first = self.queue()[0][0]
        self.db.finish_turns([first], [], [MemoryEdit("add", first.id, text="old")])
        turns = self.queue()
        o = Mock(embedding_model="unavailable")
        o.chat.side_effect = OllamaError("offline")
        with self.assertRaises(OllamaError):
            consolidate_conversation(o, turns, self.db)
        self.assertEqual(self.db.pending_conversation()[0], turns)
        self.assertEqual([n.text for n in self.db.notes()], ["old"])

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
        o = Mock()
        o.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"result", "assistant_summary":""}]}',
            None,
        )
        compact_dialogue(o, turns, ZoneInfo("Asia/Seoul"))
        body = o.chat.call_args.args[0][-1]["content"]
        self.assertEqual(body.count("내일"), 2)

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
        self.assertEqual({n.text for n in self.db.notes()}, {"First.", "Second."})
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
        model = Mock(embedding_model="offline")
        model.embed.return_value = (1.0,)
        model.embed_many.side_effect = lambda texts: [(1.0,)] * len(texts)
        model.chat.side_effect = [
            Reply(
                '{"memories":[{"turn_ids":[2], "user_summary":"First.", "assistant_summary":""},'
                '{"turn_ids":[2], "user_summary":"Independent.", "assistant_summary":""}]}',
                None,
            ),
            Reply('{"groups":[{"source_ids":[],"text":"Independent."}]}', None),
            Reply(
                '{"memories":[{"turn_ids":[2], "user_summary":"First.", "assistant_summary":""},'
                '{"turn_ids":[2], "user_summary":"Independent.", "assistant_summary":""}]}',
                None,
            ),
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

    def test_duplicate_leaves_memory_unchanged(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import Reply

        model = Mock(embedding_model="offline")
        model.embed.return_value = (1.0,)
        model.embed_many.side_effect = lambda texts: [(1.0,)] * len(texts)
        model.chat.side_effect = [
            Reply('{"memories":[{"turn_ids":[1], "user_summary":"Same.", "assistant_summary":""}]}', None),
            Reply('{"memories":[{"turn_ids":[2], "user_summary":"Same.", "assistant_summary":""}]}', None),
        ] + [
            Reply('{"memories":[{"turn_ids":[3], "user_summary":"", "assistant_summary":""}]}', None)
        ]
        for expected_changes in (1, 0, 0):
            turns = self.queue()
            version = self.db.memory_version()
            edits = consolidate_conversation(model, turns, self.db)
            self.assertEqual(len(edits), expected_changes)
            self.assertTrue(self.db.finish_passages([turns[0][0]], version, edits))
            self.assertEqual(self.db.memory_version(), version + expected_changes)
        self.assertEqual([note.text for note in self.db.notes()], ["Same."])
        self.assertEqual(model.chat.call_count, 3)
        self.assertEqual(self.db.pending_conversation(), ([], None))

    def test_partial_review_failure_keeps_queue_and_notes(self) -> None:
        from unittest.mock import Mock

        from memory.extraction import consolidate_conversation
        from ollama_client import OllamaError, Reply

        turn = self.queue()[0][0]
        self.db.finish_turns([turn], [], [MemoryEdit("add", turn.id, text="Old.")])
        pending = self.queue()
        model = Mock(embedding_model="offline")
        model.embed.return_value = (1.0,)
        model.embed_many.side_effect = lambda texts: [(1.0,)] * len(texts)
        model.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[2], "user_summary":"Old first", "assistant_summary":""},1]}',
            None,
        )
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
        reopened.edit_memory(original[0].id, "Updated.", original[0].text)
        self.assertGreater(reopened.memory_version(), version)
        with reopened._connection() as db:
            self.assertEqual(
                db.execute(
                    "SELECT name FROM sqlite_master WHERE name IN ('memory_terms','pending_terms','terms_UPDATE')"
                ).fetchall(),
                [],
            )

    def test_recalled_reply_is_kept_in_chat_and_memory_input(self) -> None:
        self.db.save_turn(
            "Meeting starts at 17:00.",
            "Earlier it was at 15:00.",
            assistant_used_memory=True,
        )
        self.assertEqual(
            self.db.load_recent_messages(1)[-1]["content"], "Earlier it was at 15:00."
        )
        self.db.start_conversation()
        (pending,), _ = self.db.pending_conversation()
        self.assertEqual(pending[0].text, "Meeting starts at 17:00.")
        self.assertEqual(pending[1], "Earlier it was at 15:00.")
        from unittest.mock import Mock

        from memory.compaction import compact_passages
        from ollama_client import Reply

        model = Mock()
        model.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"", "assistant_summary":""}]}',
            None,
        )
        compact_passages(model, [pending], self.db.zone)
        self.assertIn("15:00", str(model.chat.call_args))
        self.assertIn("17:00", str(model.chat.call_args))
