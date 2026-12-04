import argparse
import tempfile
import unittest
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

from src.memory import Match, Memory, MemoryStore
from src.memory.recall.service import respond_with_memory
from src.ollama import Ollama
from src.trace import Trace
from src.web.session import WebSession


class WebSessionTest(unittest.TestCase):
    def test_model_tool_call_only_streams_the_reply_with_memory(self) -> None:
        received: list[str | None] = []
        ollama = Ollama(
            "http://localhost", "chat", "embed", 1, on_chat_chunk=received.append
        )
        initial = BytesIO(
            b'{"message":{"content":"Draft","tool_calls":[{"function":'
            b'{"name":"search_memories","arguments":{"query":"meeting with Sam",'
            b'"evidence":"talking with Sam"}}}]}}'
        )
        final = BytesIO(b'{"message":{"content":"How did it go?"},"done":true}\n')
        memory = Memory(3, "user", "2026-01-01", "I have a meeting with Sam.")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=[initial, final]),
            patch.object(MemoryStore, "search", return_value=[Match(memory, 1.0)]),
        ):
            reply, followed_up = respond_with_memory(
                ollama,
                MemoryStore(Path(directory) / "test.sqlite3"),
                [],
                "I just got back from talking with Sam.",
                0.55,
                0.04,
                show_memory=False,
            )

        self.assertTrue(followed_up)
        self.assertEqual(reply.text, "How did it go?")
        self.assertEqual(received, [None, "How did it go?"])

    def test_past_reference_does_not_trigger_a_search_without_a_tool_call(self) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        response = BytesIO(b'{"message":{"content":"Which gift do you mean?"}}')
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", return_value=response),
            patch.object(MemoryStore, "search") as search,
        ):
            reply, followed_up = respond_with_memory(
                ollama,
                MemoryStore(Path(directory) / "test.sqlite3"),
                [],
                "What did I tell you about the gift before?",
                0.55,
                0.04,
                show_memory=False,
            )

        search.assert_not_called()
        self.assertFalse(followed_up)
        self.assertEqual(reply.text, "Which gift do you mean?")

    def test_web_turns_track_busy_state_and_preserve_recorded_context(self) -> None:
        received, release, finished = Event(), Event(), Event()

        def run_chat(
            args: argparse.Namespace,
            ollama: Ollama,
            *,
            console: Trace,
            read_input: Callable[[], str],
        ) -> None:
            history: list[str] = []
            console.emit("context.restored", detail={"history": history})
            message = read_input()
            assert ollama.on_chat_chunk is not None
            ollama.on_chat_chunk("Hel")
            received.set()
            if release.wait(3):
                history.append(message)
                console.emit("turn.finished", turn=1, detail={"reply": message})
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(db=Path(directory) / "test.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(args, ollama, run_chat)
            session.thread.start()
            try:
                self.assertTrue(session.submit("Hello."))
                self.assertTrue(received.wait(3))
                self.assertIsNotNone(session.snapshot(0)["busy_ms"])
                self.assertEqual(session.snapshot(0)["draft"], "Hel")
                self.assertFalse(session.submit("Too early."))
                release.set()
                self.assertTrue(finished.wait(3))
                self.assertEqual(session.snapshot(0)["cursor"], 2)
                self.assertIsNone(session.snapshot(0)["busy_ms"])
                self.assertEqual(session.snapshot(0)["draft"], "")
                self.assertEqual(session.events[0]["context"], {"history": []})
                self.assertEqual(session.events[1]["context"], {"reply": "Hello."})
                self.assertEqual(session.snapshot(2)["events"], [])
            finally:
                release.set()
                session.close()

    def test_stream_preserves_final_text_and_tool_metadata(self) -> None:
        received: list[str | None] = []
        ollama = Ollama(
            "http://localhost", "chat", "embed", 1, on_chat_chunk=received.append
        )
        chunks = BytesIO(
            b'{"message":{"content":"Draft"},"done":false}\n'
            b'{"message":{"content":"","tool_calls":[{"function":{"name":"search_memories",'
            b'"arguments":{"query":"tea"}}}]},"done":false}\n'
            b'{"message":{"content":" text"},"done":true,"prompt_eval_count":42,'
            b'"done_reason":"stop"}\n'
        )
        with patch("src.ollama.urlopen", return_value=chunks):
            reply = ollama.chat(
                [{"role": "user", "content": "Tea?"}], temperature=0, tools=[{}]
            )

        self.assertEqual(received, [None, "Draft", None])
        self.assertEqual(reply.text, "Draft text")
        self.assertEqual(reply.prompt_tokens, 42)
        self.assertEqual(reply.done_reason, "stop")
        assert reply.tool_call is not None
        self.assertEqual(reply.tool_call.name, "search_memories")
        self.assertEqual(reply.tool_call.arguments, {"query": "tea"})
