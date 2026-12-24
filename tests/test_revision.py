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
    def test_removal_requires_explicit_request_and_scoped_target(self):
        from ollama_client import OllamaError

        self.store.notes.return_value = [Memory(7, "user", "", "Old")]
        self.store.score_passages.side_effect = lambda *_: [0.9]
        self.model.chat.return_value = Reply('{"groups":[],"remove_ids":[7]}', None)
        with self.assertRaises(OllamaError):
            plan_passages(self.model, self.store, ["Other"], 9)
        with self.assertRaises(OllamaError):
            plan_passages(self.model, self.store, ["Other"], 9, forget=["Forget Old"])
        self.assertEqual(
            plan_passages(self.model, self.store, [], 9, forget=["Forget Old"]),
            [MemoryEdit("remove", 9, 7)],
        )

    def test_echoed_candidate_keeps_its_id(self):
        self.store.notes.return_value = [
            Memory(1, "user", "", "Old"),
            Memory(2, "user", "", "Other"),
        ]
        self.store.score_passages.side_effect = lambda *_: [0.8, 0.7]
        self.model.chat.return_value = Reply(
            json.dumps(
                {
                    "groups": [
                        {"source_ids": [1], "text": "New"},
                        {"source_ids": [1], "text": "Old"},
                        {"source_ids": [], "text": "Other"},
                    ]
                }
            ),
            None,
        )
        self.assertEqual(
            plan_passages(self.model, self.store, ["New"], 9),
            [MemoryEdit("add", 9, text="New")],
        )

    def test_duplicate_removal_targets_are_idempotent(self):
        self.store.notes.return_value = [Memory(7, "user", "", "Old")]
        self.store.score_passages.side_effect = lambda *_: [0.9]
        self.model.chat.return_value = Reply(
            '{"groups":[],"remove_ids":[7,7]}', None
        )
        self.assertEqual(
            plan_passages(self.model, self.store, [], 9, forget=["Forget Old"]),
            [MemoryEdit("remove", 9, 7)],
        )

    def test_ranked_candidate_limit(self):
        self.store.notes.return_value = [
            Memory(i, "user", "", str(i)) for i in range(1, 7)
        ]
        self.store.score_passages.side_effect = lambda *_: [
            0.1,
            0.4,
            0.6,
            0.5,
            0.8,
            0.7,
        ]
        self.model.chat.return_value = Reply(
            '{"groups":[{"source_ids":[],"text":"new"}]}', None
        )
        plan_passages(self.model, self.store, ["new"], 9)
        data = json.loads(self.model.chat.call_args.args[0][-1]["content"])
        self.assertEqual([n["id"] for n in data["existing_memories"]], [5, 6, 3, 4])

    def test_invalid_groups_cannot_replace_candidates(self):
        from ollama_client import OllamaError

        self.store.notes.return_value = [Memory(1, "user", "", "old")]
        self.store.score_passages.side_effect = lambda *_: [0.8]
        for groups in [
            [],
            [None],
            [{"source_ids": [99], "text": "bad"}],
            [{"source_ids": [True], "text": "bad"}],
            [{"source_ids": [1], "text": "- 목록 항목"}],
        ]:
            self.model.chat.return_value = Reply(json.dumps({"groups": groups}), None)
            with self.assertRaises(OllamaError):
                plan_passages(self.model, self.store, ["new"], 2)

    def test_split_merge_and_correct_atomically(self):
        with TemporaryDirectory() as directory:
            db = MemoryStore(Path(directory) / "db")

            def close():
                db.save_turn("input", "reply")
                db.start_conversation()
                return db.pending_conversation()[0][0][0]

            turn = close()
            db.finish_passages(
                [turn],
                db.memory_version(),
                [
                    MemoryEdit("add", turn.id, text=t)
                    for t in ("Monday and film", "ticket", "unrelated")
                ],
            )
            turn = close()
            self.model.embed.return_value = (1.0,)
            self.model.embed_many.side_effect = lambda xs: [(1.0,)] * len(xs)
            self.model.chat.return_value = Reply(
                '{"groups":[{"source_ids":[1,2],"text":"Tuesday ticket"},{"source_ids":[1],"text":"film"}]}',
                None,
            )
            edits = plan_passages(self.model, db, ["Tuesday", "film"], turn.id)
            self.model.chat.assert_called_once()
            saved = []
            version = db.memory_version()
            self.assertFalse(
                db.finish_passages([turn], version + 1, edits, saved=saved)
            )
            self.assertEqual(saved, [])
            self.assertTrue(db.finish_passages([turn], version, edits, saved=saved))
            self.assertEqual([row["source_ids"] for row in saved], [[1, 2], [1]])
            self.assertEqual(saved[0]["removed_ids"], [2])
            self.assertEqual(saved[1]["removed_ids"], [])
            self.assertEqual(
                {row["id"]: row["text"] for row in saved},
                {n.id: n.text for n in db.notes() if n.text != "unrelated"},
            )
            detail = self.model.debug.call_args.kwargs["detail"]
            self.assertEqual(detail["candidates"][0]["text"], "unrelated")
            self.assertEqual(detail["candidates"][0]["score"], 1.0)
            self.assertCountEqual(
                [n.text for n in db.notes()], ["Tuesday ticket", "film", "unrelated"]
            )

    def test_new_summary_consolidates_multiple_embedding_candidates(self) -> None:
        self.store.notes.return_value = [
            Memory(11, "user", "", "사용자는 기타를 배우고 있다."),
            Memory(12, "user", "", "사용자는 주말에 영화를 본다."),
        ]
        self.store.score_passages.return_value = [0.81, 0.77]
        self.store.score_passages.side_effect = None
        self.model.chat.return_value = Reply(
            json.dumps(
                {
                    "groups": [
                        {
                            "source_ids": [11],
                            "text": "사용자는 기타를 배우며 저녁마다 연습한다.",
                        },
                        {
                            "source_ids": [12],
                            "text": "사용자는 주말에 영화를 본다.",
                        },
                    ]
                }
            ),
            None,
        )
        edits = plan_passages(
            self.model, self.store, ["사용자는 기타 연습 후 영화를 봤다."], 9
        )
        self.assertEqual(
            edits,
            [
                MemoryEdit(
                    "replace",
                    9,
                    11,
                    "사용자는 기타를 배우며 저녁마다 연습한다.",
                    replaced_ids=(11,),
                ),
            ],
        )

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
                json.dumps(
                    {
                        "memories": [
                            {"turn_ids": [1, 2, 3], "user_summary": passage, "assistant_summary": ""}
                        ]
                    }
                ),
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
        event = self.model.debug.call_args.kwargs
        self.assertEqual([c["id"] for c in event["candidates"]], [2, 1])
        self.assertEqual(event["included"], [2])
