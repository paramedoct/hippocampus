import unittest
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from memory.compaction import compact_dialogue
from memory.types import SourceTurn
from ollama_client import Reply


class CompactTests(unittest.TestCase):
    def test_compact_both_speakers(self) -> None:
        o = Mock()
        o.chat.return_value = Reply('{"text":"Two speakers."}', None)
        turns = [
            (SourceTurn(1, "오늘 요즘 다음 주", "2026-12-21T14:59:00Z"), "answer"),
            (SourceTurn(2, "오늘 지난달", "2026-12-21T15:01:00Z"), None),
        ]
        self.assertEqual(
            compact_dialogue(o, turns, ZoneInfo("Asia/Seoul")), "Two speakers."
        )
        o.chat.assert_called_once()
        schema = o.chat.call_args.kwargs["response_format"]
        self.assertEqual(schema["required"], ["text"])
        self.assertEqual(o.chat.call_args.kwargs["max_tokens"], 2048)
        import json

        payload = json.loads(o.chat.call_args.args[0][-1]["content"])
        self.assertEqual(payload["time_zone"], "Asia/Seoul")
        self.assertEqual(
            payload["conversation"],
            [
                {"spoken_at": t.spoken_at, "user": t.text, "assistant": a}
                for t, a in turns
            ],
        )

    def test_long_turn(self) -> None:
        o = Mock()
        o.chat.return_value = Reply('{"text":"summary"}', None)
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
        o.chat.return_value = Reply('{"text":""}', None)
        self.assertEqual(compact_passages(o, turns, ZoneInfo("UTC")), [])
        for reply in (
            Reply('{"text":1}', None),
            Reply('{"passages":[]}', None),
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
        model.chat.side_effect = [
            Reply('{"text":"Question?\\nDraft.\\nFirst. Second. Third."}', None),
            Reply(
                '{"memories":[{"entity":"A","text":"First."},{"entity":"A","text":"Second."},{"entity":"B","text":"Third."}]}',
                None,
            ),
        ]
        turn = SourceTurn(1, "New fact", "2026-12-23T00:00:00Z")
        self.assertEqual(
            compact_passages(model, [(turn, None)], ZoneInfo("UTC")),
            ["First. Second.", "Third."],
        )
        self.assertEqual(
            model.chat.call_args.args[0][-1]["content"],
            "Question?\nDraft.\nFirst. Second. Third.",
        )
