import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from tests.evaluation.offline import Case, main


class EvaluationTest(unittest.TestCase):
    def test_all_conditions_use_the_same_generation_settings(self) -> None:
        fixture = Path(__file__).with_name("evaluation") / "cases.json"
        cases: list[Case] = json.loads(fixture.read_text(encoding="utf-8"))
        vectors: dict[str, list[int]] = {}
        for case in cases:
            for index, note in enumerate(case["memories"]):
                vectors[note["text"]] = [1, 0] if index == 0 else [0, 1]
            if case["id"] in ("resume", "explicit_resume"):
                vectors[case["message"]] = [1, 0]
            if case["id"] == "ambiguous":
                vectors[case["message"]] = [1, 1]

        chat_requests: list[dict[str, object]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            body = request.data
            assert isinstance(body, bytes)
            payload = json.loads(body)
            if request.full_url.endswith("/api/embed"):
                key = payload["input"].splitlines()[-1].split(" | ", 1)[-1]
                key = key.removeprefix("document: ").removeprefix("query: ")
                response: dict[str, object] = {"embeddings": [vectors[key]]}
            else:
                chat_requests.append(payload)
                response = {
                    "message": {"content": "Fixture response"},
                    "prompt_eval_count": 23,
                }
            return io.BytesIO(json.dumps(response).encode())

        output = io.StringIO()
        with (
            patch("ollama_client.urlopen", side_effect=respond),
            redirect_stdout(output),
        ):
            self.assertEqual(main([]), 0)

        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(records), len(cases) * 3)
        self.assertEqual(len(chat_requests), len(records) - 4)
        for offset, case in enumerate(cases):
            start = offset * 3
            baseline, oracle, semantic = records[start : start + 3]
            self.assertEqual(
                [record["condition"] for record in (baseline, oracle, semantic)],
                ["none", "oracle", "semantic"],
            )
            self.assertEqual(semantic["case"], case["id"])
            self.assertEqual(semantic["message"], case["message"])
            self.assertIsNone(baseline["selected_memory"])
            self.assertEqual(oracle["selected_memory"], oracle["expected_memory"])
            if case["id"] in ("resume", "explicit_resume", "ambiguous"):
                self.assertEqual(semantic["selected_memory"], oracle["expected_memory"])
                self.assertEqual(len(semantic["candidates"]), len(case["memories"]))
                self.assertIsInstance(semantic["search_ms"], float)
            else:
                self.assertIsNone(semantic["selected_memory"])
                self.assertEqual(semantic["candidates"], [])
                self.assertIsNone(semantic["search_ms"])
            if case["id"] == "ambiguous":
                self.assertEqual(semantic["reply"], "What just ended?")
                self.assertIsNone(semantic["chat_ms"])
            else:
                self.assertEqual(semantic["prompt_tokens"], 23)
        for request in chat_requests:
            self.assertIs(request["think"], False)
            self.assertEqual(request["options"], chat_requests[0]["options"])


class ReplayTests(unittest.TestCase):
    def test_isolated_run(self) -> None:
        from pathlib import Path

        from memory.store import MemoryStore
        from tests.evaluation.compaction import run_case

        databases: list[Path] = []

        def isolated(path: Path) -> MemoryStore:
            self.assertFalse(path.exists())
            databases.append(path)
            return MemoryStore(path)

        replies = iter(
            [
                "reply",
                '{"passages": ["memory"]}',
            ]
        )

        def respond(*args: object, **kwargs: object) -> dict[str, object]:
            if isinstance(args[-1], dict) and args[-1].get("tools"):
                return {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "add_memory",
                                    "arguments": {"passage": "memory"},
                                }
                            }
                        ],
                    }
                }
            return {"message": {"content": next(replies)}}

        with (
            patch("tests.evaluation.compaction.MemoryStore", side_effect=isolated),
            patch("ollama_client.Ollama._post", side_effect=respond),
        ):
            report = run_case({"dialogue": ["hello"], "questions": []}, "unused")
        self.assertEqual(len(databases), 1)
        self.assertFalse(databases[0].exists())
        self.assertEqual(report["turns"], 1)
        self.assertEqual(report["notes"][0]["text"], "memory")
        self.assertIn("revision", report)
        self.assertIn("peak_client_kib", report)

    def test_compare_ten_rounds(self) -> None:
        from tests.evaluation.compaction import compare_runs

        rounds = [{"drift": i >= 4} for i in range(1, 11)]
        self.assertEqual(compare_runs({}, {"rounds": rounds})["first_drift"], 4)
        self.assertIsNone(
            compare_runs({}, {"rounds": [{"drift": False}]})["first_drift"]
        )
