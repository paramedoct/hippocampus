import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue, compact_journal
from memory.types import SourceTurn
from ollama_client import OllamaError, Reply


class CompactTests(unittest.TestCase):
    def test_journal_requests_only_a_summary_without_thinking(self) -> None:
        model = Mock()
        model.chat.return_value = Reply('{"summary":"system ready"}', None)
        entries = [{"time": "2026-01-01", "source": "kernel", "message": "ready"}]

        self.assertEqual(compact_journal(model, "", entries), "system ready")
        options = model.chat.call_args.kwargs
        self.assertFalse(options["think"])
        self.assertEqual(
            options.get("response_format"),
            {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        )

    def test_journal_accepts_complete_summary_at_length_limit(self) -> None:
        model = Mock()
        model.chat.return_value = Reply(
            '{"summary":"system\\nready"}', None, done_reason="length"
        )
        self.assertEqual(compact_journal(model, "", []), "system ready")

    def test_journal_rejects_invalid_or_incomplete_summaries(self) -> None:
        model = Mock()
        for text in (
            "system ready",
            '{"previous":"","entries":[]}',
            '{"summary":"ready"} </tool_call>',
            '{"summary":"ready","entries":[]}',
            '{"summary":42}',
            '{"summary":"  "}',
            '{"summary":"ready </function>"}',
            '{"summary":"{}"}',
            '{"summary":"[\\"ready\\"]"}',
            '{"summary":"{\\"previous\\":\\"\\",\\"entries\\":[]}"}',
            '{"summary":"{\\"summary\\":\\"ready\\"}"}',
        ):
            with self.subTest(text=text), self.assertRaises(OllamaError):
                model.chat.return_value = Reply(text, None)
                compact_journal(model, "", [])

        for text in ("", '{"summary":"partial'):
            with self.subTest(text=text), self.assertRaises(OllamaError):
                model.chat.return_value = Reply(text, None, done_reason="length")
                compact_journal(
                    model,
                    "earlier",
                    [{"time": "2026-01-01", "source": "kernel", "message": "raw"}],
                )

    def test_structured_summary_preserves_user_and_assistant_roles(self) -> None:
        model = Mock()
        model.chat.return_value = Reply(
            '{"summary":"사용자는 달리기 페이스를 물었고, 나는 6분/km를 권했다."}',
            None,
        )
        turns = [
            (
                SourceTurn(1, "오늘 페이스는?", "2026-01-01T00:00:00Z"),
                "6분/km가 좋아요.",
            )
        ]

        self.assertEqual(
            compact_dialogue(model, turns, ZoneInfo("UTC")),
            "사용자는 달리기 페이스를 물었고, 나는 6분/km를 권했다.",
        )

    def test_summary_is_kept_as_one_passage(self) -> None:
        from memory.compaction import compact_passages

        model = Mock()
        model.chat.return_value = Reply(
            '{"summary":"사용자: 오늘 달리기 / assistant: 천천히 뛰세요"}',
            None,
        )

        self.assertEqual(
            compact_passages(
                model,
                [
                    (
                        SourceTurn(1, "오늘 달리기", "2026-01-01T00:00:00Z"),
                        "천천히 뛰세요",
                    )
                ],
                ZoneInfo("UTC"),
            ),
            ["사용자: 오늘 달리기 / assistant: 천천히 뛰세요"],
        )

    def test_one_memory_can_summarize_multiple_turns_without_source_ids(self) -> None:
        from memory.compaction import compact_passages

        model = Mock()
        model.chat.return_value = Reply(
            '{"summary":"사용자는 5km를 빠르게 뛰어 다음에는 페이스를 늦추기로 했고, 나는 6분 30초/km를 권했다."}',
            None,
        )
        turns = [
            (
                SourceTurn(1, "5km를 생각보다 빨리 뛰었어", "2026-01-01T00:00:00Z"),
                "다음에는 천천히 뛰세요",
            ),
            (
                SourceTurn(2, "6분 30초/km로 늦출까?", "2026-01-01T00:00:00Z"),
                "그 페이스를 권해요",
            ),
            (SourceTurn(3, "그렇게 해볼게", "2026-01-01T00:00:00Z"), "좋아요"),
        ]

        self.assertEqual(
            compact_passages(model, turns, ZoneInfo("UTC")),
            [
                "사용자는 5km를 빠르게 뛰어 다음에는 페이스를 늦추기로 했고, 나는 6분 30초/km를 권했다."
            ],
        )
        self.assertEqual(
            model.chat.call_args.args[0][1:-1],
            [
                message
                for turn, answer in turns
                for message in (
                    {"role": "user", "content": turn.text},
                    {"role": "assistant", "content": answer},
                )
            ],
        )
        model.chat.assert_called_once()

    def test_conversation_without_memorable_content_can_return_empty_array(
        self,
    ) -> None:
        from memory.compaction import compact_passages

        model = Mock()
        model.chat.return_value = Reply('{"summary":""}', None)
        self.assertEqual(
            compact_passages(
                model,
                [(SourceTurn(1, "안녕", "2026-01-01T00:00:00Z"), "안녕하세요")],
                ZoneInfo("UTC"),
            ),
            [],
        )

    def test_dialogue_includes_assistant_reply(self) -> None:
        o = Mock()
        o.chat.return_value = Reply(
            '{"summary":"사용자는 One이라고 말했고, 나는 Two라고 답했다."}',
            None,
        )
        turns = [(SourceTurn(1, "fact", "2026-01-01T00:00:00Z"), "answer")]
        self.assertEqual(
            compact_dialogue(o, turns, ZoneInfo("UTC")),
            "사용자는 One이라고 말했고, 나는 Two라고 답했다.",
        )
        o.chat.assert_called_once()
        self.assertIn("fact", str(o.chat.call_args))
        self.assertIn("answer", str(o.chat.call_args))

    def test_assistant_reply_is_included_in_summary_input(self) -> None:
        o = Mock()
        o.chat.return_value = Reply(
            '{"summary":""}',
            None,
        )
        compact_dialogue(
            o,
            [(SourceTurn(1, "질문", "2026-01-01T00:00:00Z"), "답변")],
            ZoneInfo("UTC"),
        )
        self.assertEqual(
            o.chat.call_args.args[0][1:-1],
            [
                {"role": "user", "content": "질문"},
                {"role": "assistant", "content": "답변"},
            ],
        )

    def test_recalled_assistant_reply_is_included(self) -> None:
        model = Mock()
        model.chat.return_value = Reply(
            '{"summary":""}',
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

        self.assertEqual(
            model.chat.call_args.args[0][1:-1],
            [
                {"role": "user", "content": turn.text},
                {"role": "assistant", "content": "assistant는 6분/km를 추천했다."},
            ],
        )

    def test_long_turn(self) -> None:
        o = Mock()
        o.chat.return_value = Reply(
            '{"summary":"사용자는 summary를 말했다."}',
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
        self.assertGreater(
            o.chat.call_args.kwargs["generation_options"]["num_ctx"], 12000
        )
        self.assertIn("start", str(o.chat.call_args_list))
        self.assertIn("end", str(o.chat.call_args_list))

    def test_single_pass(self) -> None:
        from memory.compaction import compact_passages
        from ollama_client import OllamaError

        o = Mock()
        turns = [(SourceTurn(1, "x" * 7000, "2026-01-01T00:00:00Z"), None)]
        o.chat.return_value = Reply(
            '{"summary":""}',
            None,
        )
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply('{"text":1}', None),
            Reply('{"summary":1}', None),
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
            '{"summary":"사용자는 First와 Third를 말했고, 나는 Second라고 답했다."}',
            None,
        )
        turns = [
            (SourceTurn(1, "Fact", "2026-01-01T00:00:00Z"), None),
            (SourceTurn(2, "Another fact", "2026-01-01T00:00:00Z"), None),
        ]
        self.assertEqual(
            compact_passages(model, turns, ZoneInfo("UTC")),
            ["사용자는 First와 Third를 말했고, 나는 Second라고 답했다."],
        )
