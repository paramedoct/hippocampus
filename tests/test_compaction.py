import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue
from memory.types import SourceTurn
from ollama_client import Reply


class CompactTests(unittest.TestCase):
    def test_compact_both_speakers(self):
        o = Mock()
        o.chat.return_value = Reply("Two speakers.", None)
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

    def test_long_turn(self):
        o = Mock()
        o.chat.return_value = Reply("summary", None)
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
