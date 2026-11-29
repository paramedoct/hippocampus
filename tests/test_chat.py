import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from src.chat import select_memory
from src.main import main
from src.memory import Match, Memory


class ChatTest(unittest.TestCase):
    def test_cli_recalls_a_memory_in_a_new_session(self) -> None:
        requests: list[tuple[str, dict[str, object]]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            body = request.data
            assert isinstance(body, bytes)
            payload = json.loads(body)
            requests.append((request.full_url, payload))
            if request.full_url.endswith("/api/embed"):
                response: dict[str, object] = {"embeddings": [[1, 0]]}
            else:
                response = {"message": {"content": "How did the interview go?"}}
            return io.BytesIO(json.dumps(response).encode())

        output = io.StringIO()
        diagnostic = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=respond),
            patch(
                "builtins.input", side_effect=["지난번에 말한 면접 있잖아.", "/quit"]
            ),
            redirect_stdout(output),
            redirect_stderr(diagnostic),
        ):
            db = str(Path(directory) / "memory.sqlite3")
            self.assertEqual(
                main(["--db", db, "remember", "I have an interview tomorrow."]), 0
            )
            self.assertEqual(main(["--db", db, "chat", "--show-memory"]), 0)

        self.assertEqual(len(requests), 3)
        self.assertEqual(
            requests[0][1]["input"], "title: none | text: I have an interview tomorrow."
        )
        self.assertEqual(
            requests[1][1]["input"],
            "task: search result | query: 지난번에 말한 면접 있잖아.",
        )
        self.assertEqual(requests[2][1]["model"], "lfm3:1.7b")
        self.assertIs(requests[2][1]["think"], False)
        self.assertIn("I have an interview tomorrow.", str(requests[2][1]["messages"]))
        self.assertIn("selected: 1", diagnostic.getvalue())
        self.assertIn("How did the interview go?", output.getvalue())

    def test_vague_completion_asks_without_calling_ollama(self) -> None:
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen") as request,
            patch("builtins.input", side_effect=["드디어 끝났어.", "/quit"]),
            redirect_stdout(output),
        ):
            db = Path(directory) / "memory.sqlite3"
            self.assertEqual(main(["--db", str(db), "chat"]), 0)
            request.assert_not_called()
            self.assertFalse(db.exists())
        self.assertIn("어떤 일이 끝났어?", output.getvalue())

    def test_selection_rejects_weak_and_ambiguous_matches(self) -> None:
        a = Memory(1, "user", "2026-01-01T00:00:00+00:00", "Interview")
        b = Memory(2, "user", "2026-01-01T00:00:00+00:00", "Presentation")
        self.assertIsNone(select_memory([Match(a, 0.4)], 0.55, 0.04))
        self.assertIsNone(select_memory([Match(a, 0.8), Match(b, 0.79)], 0.55, 0.04))
        self.assertEqual(select_memory([Match(a, 0.8), Match(b, 0.6)], 0.55, 0.04), a)
