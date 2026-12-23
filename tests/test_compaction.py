import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue
from memory.types import SourceTurn
from ollama_client import Reply


class CompactTests(unittest.TestCase):
    def test_compact_both_speakers(self) -> None:
        o = Mock()
        o.chat.return_value = Reply(
            '{"passages":[{"subject":"User","description":"Two speakers."}]}', None
        )
        turns = [
            (SourceTurn(1, "오늘 요즘 다음 주", "2026-12-21T14:59:00Z"), "answer"),
            (SourceTurn(2, "오늘 지난달", "2026-12-21T15:01:00Z"), None),
        ]
        self.assertEqual(
            compact_dialogue(o, turns, ZoneInfo("Asia/Seoul")), "User — Two speakers."
        )
        o.chat.assert_called_once()
        schema = o.chat.call_args.kwargs["response_format"]
        self.assertEqual(
            schema["properties"]["passages"]["items"]["required"],
            ["subject", "description"],
        )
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
        o.chat.return_value = Reply(
            '{"passages":[{"subject":"User","description":"summary"}]}', None
        )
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

    def test_single_pass(self) -> None:
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        o = Mock()
        turns = [(SourceTurn(1, "x" * 7000, "2026-01-01T00:00:00Z"), None)]
        o.chat.side_effect = [
            Reply('{"passages":[{"subject":"User","description":"First."}]}', None),
            Reply('{"passages":[{"subject":"User","description":"Second."}]}', None),
        ]
        self.assertEqual(
            compact_passages(o, turns, ZoneInfo("UTC")),
            ["User — First.", "User — Second."],
        )
        self.assertEqual(o.chat.call_count, 2)
        o.chat.side_effect = [
            Reply('{"passages": []}', None),
            Reply('{"passages": []}', None),
        ]
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply('{"passages": [1]}', None),
            Reply('{"passages":[{"subject":"User","description":" "}]}', None),
            Reply("Extra.\n  NO_MEMORY", None),
            Reply(" ", None),
            Reply("abc", None, done_reason="length"),
        ):
            o.chat.side_effect = [reply]
            with self.assertRaises(OllamaError):
                compact_passages(o, turns, ZoneInfo("UTC"))

    def test_model_passage_boundaries_are_preserved(self) -> None:
        from memory.compaction import compact_passages

        model = Mock()
        model.chat.return_value = Reply(
            '{"passages":[{"subject":"User","description":"First. Second."},{"subject":"User","description":"Third."}]}',
            None,
        )
        turn = SourceTurn(1, "New fact", "2026-12-23T00:00:00Z")
        self.assertEqual(
            compact_passages(model, [(turn, None)], ZoneInfo("UTC")),
            ["User — First. Second.", "User — Third."],
        )
