import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue, plan_merge
from memory.types import Match, Memory, SourceTurn
from ollama_client import Reply, ToolCall


class CompactTests(unittest.TestCase):
    def test_compact_both_speakers(self) -> None:
        o = Mock()
        o.chat.return_value = Reply('{"summary": "Two speakers."}', None)
        turns = [
            (SourceTurn(1, "오늘 요즘 다음 주", "2026-12-21T14:59:00Z"), "answer"),
            (SourceTurn(2, "오늘 지난달", "2026-12-21T15:01:00Z"), None),
        ]
        self.assertEqual(
            compact_dialogue(o, turns, ZoneInfo("Asia/Seoul")), "Two speakers."
        )
        o.chat.assert_called_once()
        for value in [
            "2026-12-21",
            "2026-12-22",
            "answer",
            "요즘",
            "2026-11",
            "2026-12-28",
        ]:
            self.assertIn(value, o.chat.call_args.args[0][-1]["content"])

    def test_long_turn(self) -> None:
        o = Mock()
        o.chat.return_value = Reply('{"summary": "summary"}', None)
        compact_dialogue(
            o,
            [
                (
                    SourceTurn(
                        1, "start" + "x" * 12000 + "end", "2026-01-01T00:00:00Z"
                    ),
                    None,
                )
            ],
            ZoneInfo("UTC"),
        )
        self.assertGreater(o.chat.call_count, 2)
        self.assertIn("start", str(o.chat.call_args_list))
        self.assertIn("end", str(o.chat.call_args_list))

    def test_merge_only_selected(self) -> None:
        o = Mock()
        matches = [
            Match(Memory(i, "user", "2026-12-01", text), 0.8)
            for i, text in [(3, "first"), (7, "unrelated"), (8, "last")]
        ]
        o.chat.side_effect = [
            Reply("", None, ToolCall("merge", {"ids": [3, 8]})),
            Reply('{"summary": "result"}', None),
        ]
        edit = plan_merge(o, "fresh", matches, 1)
        self.assertEqual(edit.replaced_ids, (3, 8))
        self.assertNotIn("unrelated", str(o.chat.call_args))
        body = o.chat.call_args.args[0][-1]["content"]
        self.assertTrue(body.startswith("first\nlast\nfresh"))
        self.assertIn("원문보다", body)
        self.assertEqual(edit.text, "result")

    def test_independent(self) -> None:
        o = Mock()
        self.assertEqual(plan_merge(o, "fresh", [], 1).text, "fresh")
        o.chat.assert_not_called()
        for call in (None, ToolCall("merge", {"ids": [9]})):
            o.chat.return_value = Reply("", None, call)
            self.assertEqual(
                plan_merge(
                    o, "fresh", [Match(Memory(1, "user", "now", "a"), 1)], 1
                ).action,
                "add",
            )

    def test_single_pass(self) -> None:
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        o = Mock()
        turns = [(SourceTurn(1, "x" * 7000, "2026-01-01T00:00:00Z"), None)]
        o.chat.side_effect = [
            Reply('{"summary": "First."}', None),
            Reply('{"summary": "Second."}', None),
        ]
        self.assertEqual(
            compact_passages(o, turns, ZoneInfo("UTC")), ["First.", "Second."]
        )
        self.assertEqual(o.chat.call_count, 2)
        o.chat.side_effect = [
            Reply('{"summary": ""}', None),
            Reply('{"summary": ""}', None),
        ]
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply("Extra.\n  NO_MEMORY", None),
            Reply(" ", None),
            Reply("abc", None, done_reason="length"),
        ):
            o.chat.side_effect = [reply]
            with self.assertRaises(OllamaError):
                compact_passages(o, turns, ZoneInfo("UTC"))
