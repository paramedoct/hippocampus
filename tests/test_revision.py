import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from memory.extraction import consolidate_conversation
from memory.recall.search import recall_passages
from memory.revision import plan_passages
from memory.store import MemoryStore
from memory.types import Memory, MemoryEdit
from ollama_client import OllamaError, Reply


def relation(name: str) -> Reply:
    return Reply(json.dumps({"relation": name}), None)


class RevisionTests(unittest.TestCase):
    def test_saves_fixed_summary_and_updates_only_confirmed_passage(self) -> None:
        original = "우편함 열쇠는 신발장 윗칸에 있다.\n독서 모임은 은하서점에서 열린다."
        fresh = "우편함 열쇠는 식탁 옆 파란 서랍에 있다.\n서희는 여수로 이사한다."
        ollama = Mock(embedding_model="offline")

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
            ollama.chat.return_value = relation("update")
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
            self.assertNotIn(
                "은하서점", ollama.chat.call_args_list[0].args[0][-1]["content"]
            )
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

    def test_bounded_review_with_many_near_duplicates(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [
            Memory(i, "user", "", f"Meeting room {i}.") for i in range(1, 1001)
        ]
        model.chat.return_value = relation("separate")
        fresh = "Meeting room change."
        self.assertEqual(
            plan_passages(model, store, [fresh], 2), [MemoryEdit("add", 2, text=fresh)]
        )
        self.assertEqual(model.chat.call_count, 3)
        for call in model.chat.call_args_list:
            self.assertEqual(call.args[0][-1]["content"].count("Meeting room"), 2)

    def test_merge_then_correct_then_repeat(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = []
        old = "독서 모임은 오후 3시에 열린다."
        place = "독서 모임 장소는 은하서점이다."
        fresh = "독서 모임은 오후 5시에 열린다."
        model.chat.side_effect = [relation("extend"), relation("update")]
        self.assertEqual(
            plan_passages(model, store, [old, place, fresh, fresh], 1),
            [MemoryEdit("add", 1, text=fresh + "\n" + place)],
        )
        self.assertEqual(model.chat.call_count, 2)

    def test_invalid_or_truncated_decision(self) -> None:
        store, model = Mock(), Mock()
        store.notes.return_value = [Memory(1, "user", "", "Meeting room A.")]
        for reply in [
            relation("delete"),
            Reply("bad", None),
            Reply('{"relation":"extend"}', None, done_reason="length"),
        ]:
            model.chat.return_value = reply
            with self.assertRaises(OllamaError):
                plan_passages(model, store, ["Meeting room B."], 2)

    def test_split_preserves_passage_and_refreshes_time(self) -> None:
        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "notes.db")
            old = "독서 모임은 오후 3시에 열린다."
            other = "사용자는 수영을 배운다."
            fresh = "독서 모임은 오후 5시에 열린다."
            store.save_turn("First", "")
            store.start_conversation()
            turns, _ = store.pending_conversation()
            first = turns[0][0]
            store.finish_turns(
                [first], [], [MemoryEdit("add", first.id, text=old + " " + other)]
            )
            key = store.notes()[0].id
            store.save_turn("Second", "")
            store.start_conversation()
            turns, _ = store.pending_conversation()
            model = Mock()
            model.chat.side_effect = [
                Reply(json.dumps({"passages": [fresh]}), None),
                relation("update"),
            ]
            edits = consolidate_conversation(model, turns, store)
            self.assertTrue(
                store.finish_passages([turns[0][0]], store.memory_version(), edits)
            )
            rows = {note.text: note for note in MemoryStore(store.database).notes()}
            self.assertEqual(set(rows), {fresh, other})
            self.assertEqual(rows[fresh].id, key)
            self.assertEqual(rows[fresh].event_time, "17:00")
            self.assertEqual(rows[other].spoken_at, first.spoken_at)

    def test_unsafe_update_or_oversized_merge_keeps_original(self) -> None:
        store, model = Mock(), Mock()
        fresh = "독서 모임은 오후 5시에 열린다."
        for old, action in [
            ("독서 모임은 은하서점에서 오후 3시에 열린다.", "update"),
            ("독서 모임은 오후 3시에 열린다.\n" + "x" * 960, "extend"),
            ("독서 모임은 오후 3시에 열린다.", "separate"),
        ]:
            store.notes.return_value = [Memory(1, "user", "", old)]
            model.chat.return_value = relation(action)
            self.assertEqual(
                plan_passages(model, store, [fresh], 2),
                [MemoryEdit("add", 2, text=fresh)],
            )

    def test_ten_reschedules_keep_conditions_and_only_latest_time(self) -> None:
        model, store = Mock(), Mock()
        activity = "사용자는 친구 민지와 매주 토요일 숲길을 걷는다."
        condition = "비가 오면 쉬기로 했다."
        saved = activity + " " + condition
        model.chat.return_value = relation("update")
        for i in range(1, 11):
            store.notes.return_value = [Memory(1, "user", "", saved)]
            clock = f"오전 {i + 6}시" if i < 6 else f"오후 {i - 5}시"
            fresh = f"민지와 걷는 토요일 숲길 산책의 출발 시각을 {clock}로 변경했다."
            (edit,) = plan_passages(model, store, [fresh], i)
            self.assertEqual(edit.replaced_ids, (1,))
            self.assertEqual(edit.text.splitlines(), [activity, condition, fresh])
            saved = edit.text
        model.chat.assert_called_once()

    def test_separate_dates_never_overwrite_each_other(self) -> None:
        model, store = Mock(), Mock()
        first = "독서 모임은 2026-12-21 오후 3시에 열린다."
        later = "독서 모임은 2026-12-28 오후 5시에 열린다."
        store.notes.return_value = [Memory(1, "user", "", first)]
        self.assertEqual(
            plan_passages(model, store, [later], 2), [MemoryEdit("add", 2, text=later)]
        )
        model.chat.assert_not_called()

    def test_schedule_update_preserves_fact_across_speech_levels(self) -> None:
        model, store = Mock(), Mock()
        old = "청록등대 독서 모임은 오후 3시에 열립니다."
        fresh = "청록등대 독서 모임은 오후 5시에 열려."
        store.notes.return_value = [Memory(1, "user", "", old)]
        model.chat.return_value = relation("update")
        self.assertEqual(
            plan_passages(model, store, [fresh], 2),
            [MemoryEdit("replace", 2, 1, fresh, replaced_ids=(1,))],
        )
