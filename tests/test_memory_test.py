import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest.mock import patch

from src.memory_test import run_memory_tests, score_recall, show_event
from src.ollama import Ollama
from src.trace import Trace


class MemoryTrialTest(unittest.TestCase):
    def test_debug_view_shows_inputs_answers_and_tags_on_stderr(self) -> None:
        console = Trace(terminal=True, path=None, context=False)
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            show_event(
                console,
                {
                    "event": "context.selected",
                    "scope": "chat",
                    "turn": 1,
                    "context": {"current": "Question?", "history": ["hidden history"]},
                },
            )
            show_event(
                console,
                {
                    "event": "turn.finished",
                    "scope": "chat",
                    "turn": 1,
                    "context": {"reply": "Answer."},
                },
            )
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("› Question?\n[CONTEXT · 1] context.selected", stderr.getvalue())
        self.assertIn("Assistant: Answer.", stderr.getvalue())
        self.assertNotIn("hidden history", stderr.getvalue())

    def test_seed_repeats_case_order_and_failures_do_not_stop_the_loop(self) -> None:
        model = Ollama("http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1)
        outputs = []
        for _ in range(2):
            output = io.StringIO()
            with (
                redirect_stdout(output),
                redirect_stderr(io.StringIO()),
                patch(
                    "src.memory_test.run_memory_trial",
                    side_effect=[{"passed": False}, {"passed": True}, {"passed": True}],
                ),
            ):
                self.assertEqual(run_memory_tests(model, 3, 42, 0.55, 0.04), 1)
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(
                [record["passed"] for record in records], [False, True, True]
            )
            self.assertEqual(len({record["expected"] for record in records}), 3)
            outputs.append(records)
        self.assertEqual(outputs[0], outputs[1])

    def test_correct_answer_without_tool_evidence_does_not_count_as_retrieval(
        self,
    ) -> None:
        expected = "jasmine tea"
        events: list[dict[str, Any]] = [
            {"event": "context.restored", "context": {"history": []}},
            {
                "event": "turn.finished",
                "turn": 1,
                "context": {"reply": "You prefer jasmine tea."},
            },
            {"event": "turn.finished", "turn": 2, "context": {"reply": "Use water."}},
        ]
        result = score_recall(events, expected)
        self.assertTrue(result["answer_contains_expected"])
        self.assertFalse(result["retrieved"])
        self.assertTrue(result["control_clean"])
