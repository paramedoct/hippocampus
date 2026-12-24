import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue
from memory.types import SourceTurn
from ollama_client import Reply


class CompactTests(unittest.TestCase):
    def test_dialogue_includes_assistant_reply(self):
        o = Mock()
        o.chat.return_value = Reply('{"기억":["One.","Two."]}', None)
        turns = [(SourceTurn(1, "fact", "2026-01-01T00:00:00Z"), "answer")]
        self.assertEqual(compact_dialogue(o, turns, ZoneInfo("UTC")), "One.\nTwo.")
        o.chat.assert_called_once()
        self.assertIn("fact", str(o.chat.call_args))
        self.assertIn("answer", str(o.chat.call_args))

    def test_assistant_reply_keeps_dialogue_provenance(self):
        o = Mock()
        o.chat.return_value = Reply('{"기억":[]}', None)
        compact_dialogue(
            o,
            [(SourceTurn(1, "질문", "2026-01-01T00:00:00Z"), "답변")],
            ZoneInfo("UTC"),
        )
        prompt = o.chat.call_args.args[0][0]["content"]
        self.assertIn("assistant는 …라고 답변했다", prompt)
        self.assertIn("독립적인 사실로 바꾸지 마라", prompt)

    def test_recalled_assistant_reply_is_included_with_provenance(self):
        model = Mock()
        model.chat.return_value = Reply('{"기억":[]}', None)
        turn = SourceTurn(
            1,
            "페이스를 물었다.",
            "2026-01-01T00:00:00Z",
            assistant_used_memory=True,
        )

        compact_dialogue(
            model,
            [(turn, "assistant는 6분/km를 추천했다.")],
            ZoneInfo("UTC"),
        )

        prompt = model.chat.call_args.args[0][1]["content"]
        self.assertIn("사용자: 페이스를 물었다.", prompt)
        self.assertIn("assistant: assistant는 6분/km를 추천했다.", prompt)

    def test_long_turn(self) -> None:
        o = Mock()
        o.chat.return_value = Reply('{"기억":["summary"]}', None)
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
        o.chat.assert_called_once()
        self.assertIn("start", str(o.chat.call_args_list))
        self.assertIn("end", str(o.chat.call_args_list))

    def test_single_pass(self) -> None:
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        o = Mock()
        turns = [(SourceTurn(1, "x" * 7000, "2026-01-01T00:00:00Z"), None)]
        o.chat.return_value = Reply('{"기억":[]}', None)
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply('{"text":1}', None),
            Reply('{"기억":[1]}', None),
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
            '{"기억":["First. Second.","Third."]}', None
        )
        turn = SourceTurn(1, "Fact", "2026-01-01T00:00:00Z")
        self.assertEqual(
            compact_passages(model, [(turn, None)], ZoneInfo("UTC")),
            ["First. Second.", "Third."],
        )
