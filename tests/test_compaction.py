import unittest
from unittest.mock import Mock

from memory.compaction import compact_journal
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
