import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import config
from conversation.session import ConsolidationRun, ConversationAction, TurnInput, run_conversation
from events import Trace
from memory.extraction import consolidate_conversation
from memory.recall.search import recall_passages
from memory.store import MemoryStore
from memory.types import MemoryEdit
from ollama_client import Ollama, Reply


class ConsolidationTests(unittest.TestCase):
    def test_recalled_context_is_summarized_once_and_replaced_after_restart(self):
        with TemporaryDirectory() as directory:
            db = MemoryStore(Path(directory) / "notes.db")
            db.save_turn("Original", "Okay.")
            db.start_conversation()
            first = db.pending_conversation()[0][0][0]
            old = "Guitar at 2 pm.\nCity Hall."
            db.finish_passages(
                [first], db.memory_version(), [MemoryEdit("add", first.id, text=old)]
            )
            original = db.notes()[0]
            model = Ollama(
                "http://localhost",
                "chat",
                "embed",
                generation_options=config.GENERATION_OPTIONS,
            )
            inputs = iter(
                TurnInput(q, 0.55, 0.04) for q in ("Hello", "When?", "Now 3 pm.")
            )
            with (
                patch.object(db, "score_passages", side_effect=[[0.0], [1.0]]),
                patch.object(
                    Ollama,
                    "chat",
                    side_effect=[
                        Reply("Hi", None),
                        Reply("2 pm.", None),
                        Reply("Okay.", None),
                    ],
                ) as respond,
            ):
                run_conversation(db, model, lambda: next(inputs, None), (0.55, 0.04))
            self.assertEqual(respond.call_count, 3)
            db.start_conversation()
            db = MemoryStore(db.database)
            turns, _ = db.pending_conversation()
            version = db.memory_version()
            summary = "Guitar at City Hall is now at 3 pm."
            with (
                patch.object(db, "notes", side_effect=AssertionError),
                patch.object(db, "score_passages", side_effect=AssertionError),
                patch.object(
                    Ollama,
                    "_post",
                    return_value={
                        "message": {"content": json.dumps({"summary": summary})}
                    },
                ) as post,
            ):
                edits = consolidate_conversation(model, turns, db)
            post.assert_called_once()
            endpoint, payload = post.call_args.args
            self.assertEqual(endpoint, "/api/chat")
            self.assertNotIn("tools", payload)
            self.assertEqual(list(payload["format"]["properties"]), ["summary"])
            self.assertTrue(payload["think"])
            self.assertEqual(payload["options"]["temperature"], 0)
            self.assertEqual(payload["options"]["repeat_penalty"], 1.0)
            self.assertEqual(payload["options"]["num_predict"], -1)
            self.assertEqual(
                payload["messages"][1:-1],
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                    {"role": "system", "content": "[recalled memory]\n" + old},
                    {"role": "user", "content": "When?"},
                    {"role": "assistant", "content": "2 pm."},
                    {"role": "user", "content": "Now 3 pm."},
                    {"role": "assistant", "content": "Okay."},
                ],
            )
            # The live dialogue and the summary use the same message order.
            live_messages = respond.call_args.args[0]
            self.assertEqual(payload["messages"][1:-2], live_messages[1:])
            self.assertEqual(edits, [MemoryEdit("add", turns[-1][0].id, text=summary)])
            self.assertTrue(
                db.finish_passages([turn for turn, _ in turns], version, edits)
            )
            (added,) = db.notes()
            self.assertNotEqual(added.id, original.id)
            self.assertEqual(added.text, summary)
            self.assertEqual(db.pending_conversation(), ([], None))

    def test_reset_keeps_waiting_and_held_chats_without_requesting_a_run(self):
        with TemporaryDirectory() as directory, patch("conversation.session.MemoryWorker") as worker:
            db = MemoryStore(Path(directory) / "notes.db")
            held = db.save_turn("First", "One")
            db.start_conversation()
            db.hold_conversation(held)
            waiting = db.save_turn("Second", "Two")
            inputs = iter([ConversationAction.RESET, ConversationAction.RESET])
            model = Ollama("http://localhost", "chat", "embed")
            run_conversation(db, model, lambda: next(inputs, None), (0.5, 0.1))
            worker.return_value.request.assert_not_called()
            self.assertEqual(db.load_recent_messages(3), [])
            self.assertEqual(
                [(job["id"], job["status"]) for job in db.consolidation_queue()],
                [(held, "held"), (waiting, "queued")],
            )

    def test_run_now_releases_only_compacted_recall_from_live_history(self):
        with TemporaryDirectory() as directory:
            db = MemoryStore(Path(directory) / "notes.db")
            completed = Event()
            trace = Trace(listener=lambda event: (
                completed.set() if event["event"] == "memory.extraction_finished" else None
            ))
            model = Ollama("http://localhost", "chat", "embed", trace=trace)

            def inputs():
                yield TurnInput("First", 0.5, 0.1)
                key = db.prepare_consolidation()
                assert key is not None
                yield TurnInput("Second", 0.5, 0.1)
                yield ConsolidationRun(key)
                self.assertTrue(completed.wait(5))
                yield TurnInput("Third", 0.5, 0.1)

            requests = inputs()
            with (
                patch("memory.recall.retrieval.recall_passages",
                      side_effect=[["Past A"], ["Past B"], []]),
                patch.object(Ollama, "chat", side_effect=[
                    Reply("One", None), Reply("Two", None),
                    Reply('{"summary":"Summary A"}', None), Reply("Three", None),
                ]) as chat,
            ):
                run_conversation(db, model, lambda: next(requests, None), (0.5, 0.1))
            self.assertIn("Past A", str(chat.call_args_list[1].args[0]))
            self.assertIn("Past A", str(chat.call_args_list[2].args[0]))
            self.assertNotIn("Past B", str(chat.call_args_list[2].args[0]))
            live = chat.call_args.args[0]
            self.assertNotIn("Past A", str(live))
            self.assertIn("Past B", str(live))
            self.assertEqual(
                [m["content"] for m in live if m["role"] != "system"],
                ["First", "One", "Second", "Two", "Third"],
            )

    def test_source_replacement_requires_success_and_matching_snapshot(self):
        with TemporaryDirectory() as directory:
            db = MemoryStore(Path(directory) / "notes.db")
            seed = db.save_turn("Seed", "Okay")
            db.start_conversation()
            first = db.pending_conversation()[0][0][0]
            db.finish_passages([first], db.memory_version(), [
                MemoryEdit("add", seed, text=text) for text in ("Old", "Other", "Old")
            ])
            original, edited, duplicate = db.notes()
            for summary in ("", "Updated"):
                key = db.save_turn(
                    "Question", "Answer",
                    recalled_context=[
                        {"role": "system", "content": "[recalled memory]\n" + note.text}
                        for note in (original, edited)
                    ],
                    recalled_ids=[original.id, edited.id],
                )
                db.start_conversation()
                batch = [db.pending_conversation()[0][0][0]]
                version = db.memory_version()
                if not summary:
                    self.assertTrue(db.finish_passages(batch, version, []))
                    self.assertEqual(db.notes(), [original, edited, duplicate])
                    continue
                edits = [MemoryEdit("add", key, text=summary)]
                db.edit_memory(edited.id, "Manual", edited.text)
                self.assertFalse(db.finish_passages(batch, version, edits))
                self.assertIn(original, db.notes())
                self.assertTrue(db.finish_passages(batch, db.memory_version(), edits))
                notes = db.notes()
                self.assertNotIn(original, notes)
                self.assertIn(duplicate, notes)
                self.assertCountEqual([n.text for n in notes], ["Updated", "Manual", "Old"])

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
                json.dumps({"summary": passage}),
                None,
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

    def test_recall_limits_passages_by_byte_budget(self) -> None:
        passages = ["key A", "key B", "key C", "key D"]
        store = Mock()
        store.notes.return_value = [Mock(id=i, text=p) for i, p in enumerate(passages)]
        store.score_passages.return_value = [0.9, 0.8, 0.7, 0.6]

        self.assertEqual(
            recall_passages(store, Mock(), "key", 0.2, budget=27),
            passages[:3],
        )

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
        event = self.model.debug.call_args.kwargs
        self.assertEqual([c["id"] for c in event["candidates"]], [2, 1])
        self.assertEqual(event["included"], [2])
