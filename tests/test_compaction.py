import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue
from memory.types import SourceTurn
from ollama_client import Reply


class CompactTests(unittest.TestCase):
    def test_structured_summary_preserves_user_and_assistant_provenance(self):
        model = Mock()
        model.chat.return_value = Reply(
            '{"memories":[{"user_summary":"달리기 페이스를 물었다",'
            '"assistant_summary":"6분/km를 권했다", "turn_ids":[1]}]}',
            None,
        )
        turns = [(SourceTurn(1, "오늘 페이스는?", "2026-01-01T00:00:00Z"), "6분/km가 좋아요.")]

        self.assertEqual(
            compact_dialogue(model, turns, ZoneInfo("UTC")),
            '사용자는 "달리기 페이스를 물었다"라고 말했고, assistant는 "6분/km를 권했다"라고 답변했다.',
        )

    def test_raw_transcript_summary_is_rejected(self):
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        model = Mock()
        model.chat.return_value = Reply(
            '{"memories":[{"user_summary":"사용자: 오늘 달리기",'
            '"assistant_summary":"assistant: 천천히 뛰세요", "turn_ids":[1]}]}',
            None,
        )

        with self.assertRaises(OllamaError):
            compact_passages(
                model,
                [(SourceTurn(1, "오늘 달리기", "2026-01-01T00:00:00Z"), "천천히 뛰세요")],
                ZoneInfo("UTC"),
            )

    def test_summary_must_cover_every_input_turn(self):
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        model = Mock()
        model.chat.return_value = Reply(
            '{"memories":[{"user_summary":"두 번째",'
            '"assistant_summary":"두 번째 답변"}]}',
            None,
        )
        turns = [
            (SourceTurn(1, "첫 번째", "2026-01-01T00:00:00Z"), "첫 답변"),
            (SourceTurn(2, "두 번째", "2026-01-01T00:00:00Z"), "두 번째 답변"),
        ]

        with self.assertRaises(OllamaError):
            compact_passages(model, turns, ZoneInfo("UTC"))

    def test_dialogue_includes_assistant_reply(self):
        o = Mock()
        o.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"One", "assistant_summary":"Two"}]}',
            None,
        )
        turns = [(SourceTurn(1, "fact", "2026-01-01T00:00:00Z"), "answer")]
        self.assertEqual(
            compact_dialogue(o, turns, ZoneInfo("UTC")),
            '사용자는 "One"라고 말했고, assistant는 "Two"라고 답변했다.',
        )
        o.chat.assert_called_once()
        self.assertIn("fact", str(o.chat.call_args))
        self.assertIn("answer", str(o.chat.call_args))

    def test_assistant_reply_keeps_dialogue_provenance(self):
        o = Mock()
        o.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"", "assistant_summary":""}]}',
            None,
        )
        compact_dialogue(
            o,
            [(SourceTurn(1, "질문", "2026-01-01T00:00:00Z"), "답변")],
            ZoneInfo("UTC"),
        )
        prompt = o.chat.call_args.args[0][0]["content"]
        self.assertIn("assistant_summary", prompt)
        self.assertIn("assistant 답변이 있으면 assistant_summary를 생략하지 않는다", prompt)

    def test_recalled_assistant_reply_is_included_with_provenance(self):
        model = Mock()
        model.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"", "assistant_summary":""}]}',
            None,
        )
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
        self.assertIn('"user": "페이스를 물었다."', prompt)
        self.assertIn('"assistant": "assistant는 6분/km를 추천했다."', prompt)

    def test_long_turn(self) -> None:
        o = Mock()
        o.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"summary", "assistant_summary":""}]}',
            None,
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
        o.chat.assert_called_once()
        self.assertIn("start", str(o.chat.call_args_list))
        self.assertIn("end", str(o.chat.call_args_list))

    def test_single_pass(self) -> None:
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        o = Mock()
        turns = [(SourceTurn(1, "x" * 7000, "2026-01-01T00:00:00Z"), None)]
        o.chat.return_value = Reply(
            '{"memories":[{"turn_ids":[1], "user_summary":"", "assistant_summary":""}]}',
            None,
        )
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply('{"text":1}', None),
            Reply('{"memories":[1]}', None),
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
            '{"memories":['
            '{"turn_ids":[1], "user_summary":"First", "assistant_summary":"Second"},'
            '{"turn_ids":[2], "user_summary":"Third", "assistant_summary":""}]}',
            None,
        )
        turns = [
            (SourceTurn(1, "Fact", "2026-01-01T00:00:00Z"), None),
            (SourceTurn(2, "Another fact", "2026-01-01T00:00:00Z"), None),
        ]
        self.assertEqual(
            compact_passages(model, turns, ZoneInfo("UTC")),
            [
                '사용자는 "First"라고 말했고, assistant는 "Second"라고 답변했다.',
                "Third",
            ],
        )
