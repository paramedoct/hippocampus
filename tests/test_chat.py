import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from src.chat import trim_session_history
from src.main import main
from src.memory import Match, Memory, MemoryStore
from src.memory.recall.routing import RecallLookup
from src.memory.recall.selection import CandidateSelection, ScoreSelector, choose_memory
from src.memory.recall.service import respond_with_memory
from src.ollama import Message, Ollama, Reply
from src.trace import Trace


def memory_tool_request(name: str, arguments: dict[str, object]) -> dict[str, object]:
    return {
        "message": {
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    }


class ChatTest(unittest.TestCase):
    def test_session_context_only_trims_after_the_byte_budget_is_exceeded(self) -> None:
        history: list[Message] = []
        for _ in range(6):
            history.extend(
                (
                    {"role": "user", "content": "a" * 1000},
                    {"role": "assistant", "content": "b" * 1000},
                )
            )
        self.assertEqual(trim_session_history(history[:10]), history[:10])
        self.assertEqual(trim_session_history(history), history[6:])

    def test_cli_recalls_a_memory_in_a_new_session(self) -> None:
        requests: list[tuple[str, dict[str, object]]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            body = request.data
            assert isinstance(body, bytes)
            payload = json.loads(body)
            requests.append((request.full_url, payload))
            if request.full_url.endswith("/api/embed"):
                response: dict[str, object] = {"embeddings": [[1, 0]]}
            elif payload.get("tools"):
                response = memory_tool_request(
                    "search_memories",
                    {
                        "query": "job interview",
                        "evidence": "오늘 보고 왔어",
                    },
                )
            else:
                response = {"message": {"content": "How did the interview go?"}}
            return io.BytesIO(json.dumps(response).encode())

        output = io.StringIO()
        diagnostic = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=respond),
            patch("builtins.input", side_effect=["오늘 보고 왔어.", "/quit"]),
            redirect_stdout(output),
            redirect_stderr(diagnostic),
        ):
            db = str(Path(directory) / "memory.sqlite3")
            self.assertEqual(
                main(["--db", db, "remember", "I have an interview tomorrow."]), 0
            )
            self.assertEqual(main(["--db", db, "chat", "--show-memory"]), 0)

        self.assertEqual(len(requests), 4)
        self.assertEqual(
            requests[0][1]["input"], "document: I have an interview tomorrow."
        )
        self.assertEqual(
            requests[2][1]["input"],
            "query: job interview",
        )
        self.assertEqual(requests[3][1]["model"], "lfm3:1.7b")
        self.assertIs(requests[3][1]["think"], False)
        self.assertIn("I have an interview tomorrow.", str(requests[3][1]["messages"]))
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
            self.assertEqual(main(["--db", str(db), "chat", "--memory", "none"]), 0)
            request.assert_not_called()
            self.assertFalse(db.exists())
        self.assertIn("어떤 일이 끝났어?", output.getvalue())

    def test_chat_preserves_paragraphs_after_a_tool_request_is_rejected(self) -> None:
        payloads: list[dict[str, object]] = []
        reply = "The zeta function is defined by the series:\n\nζ(s) = ∑ n^(-s)."

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            assert isinstance(request.data, bytes)
            payload = json.loads(request.data)
            payloads.append(payload)
            response = (
                memory_tool_request("search_memories", {"query": "unrelated"})
                if payload.get("tools")
                else {"message": {"content": reply}, "done_reason": "length"}
            )
            return io.BytesIO(json.dumps(response).encode())

        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=respond),
            patch("builtins.input", side_effect=["Define the zeta function.", "/quit"]),
            redirect_stdout(output),
        ):
            self.assertEqual(
                main(["--db", str(Path(directory) / "test.sqlite3"), "chat"]), 0
            )
        self.assertEqual(len(payloads), 2)
        for payload in payloads:
            options = payload["options"]
            assert isinstance(options, dict)
            self.assertNotIn("stop", options)
        self.assertIn(reply, output.getvalue())
        self.assertIn("[Output limit reached]", output.getvalue())

    def test_trace_reports_requests_without_recording_text_by_default(self) -> None:
        raw_input = "A distinctive private test message."
        payloads: list[dict[str, object]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            assert isinstance(request.data, bytes)
            payloads.append(json.loads(request.data))
            return io.BytesIO(
                json.dumps(
                    {
                        "message": {"content": "Private fixture reply."},
                        "prompt_eval_count": 20,
                        "eval_count": 5,
                        "done_reason": "stop",
                    }
                ).encode()
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for raw in (False, True):
                with self.subTest(raw=raw):
                    trace = root / f"trace-{raw}.jsonl"
                    flags = ["--debug-context"] if raw else ["--debug"]
                    stderr = io.StringIO()
                    with (
                        patch("src.ollama.urlopen", side_effect=respond),
                        patch(
                            "builtins.input", side_effect=[raw_input, "/quit"]
                        ) as read_input,
                        redirect_stdout(io.StringIO()),
                        redirect_stderr(stderr),
                    ):
                        args = [
                            "--db",
                            str(root / f"{raw}.sqlite3"),
                            "chat",
                            "--trace-file",
                            str(trace),
                            *flags,
                        ]
                        self.assertEqual(main(args), 0)
                    read_input.assert_called_with("› ")
                    output = trace.read_text(encoding="utf-8")
                    events = {
                        record["event"]: record
                        for record in map(json.loads, output.splitlines())
                    }
                    self.assertEqual(events["context.selected"]["messages"], 0)
                    self.assertEqual(events["ollama.response"]["prompt_tokens"], 20)
                    self.assertEqual(
                        events["memory.skipped"]["reason"], "no_lookup_requested"
                    )
                    self.assertEqual(events["turn.finished"]["turn"], 1)
                    self.assertTrue(
                        stderr.getvalue().startswith("[SESSION] session.start")
                    )
                    self.assertIn("\n[CONTEXT · 1] context.selected", stderr.getvalue())
                    self.assertIn("\n[MODEL · 1] ollama.response", stderr.getvalue())
                    self.assertNotIn("\x1b[", output)
                    self.assertEqual(raw_input in output, raw)
                    self.assertEqual(raw_input in stderr.getvalue(), raw)
                    if raw:
                        self.assertEqual(
                            events["ollama.request"]["context"]["request"], payloads[-1]
                        )

    def test_terminal_trace_distinguishes_reply_and_categories(self) -> None:
        for no_color in (False, True):
            with self.subTest(no_color=no_color):
                stdout, stderr = io.StringIO(), io.StringIO()
                environment = {"TERM": "xterm"}
                if no_color:
                    environment["NO_COLOR"] = "1"
                with (
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                    patch.object(stdout, "isatty", return_value=True),
                    patch.object(stderr, "isatty", return_value=True),
                    patch.dict("os.environ", environment, clear=True),
                ):
                    trace = Trace(terminal=True, path=None, context=False)
                    trace.emit("memory.search", turn=1)
                    trace.emit("tool.requested", turn=1)
                    trace.emit("episode.started", scope="background")
                    trace.answer("Hello.")
                self.assertIn("[MEMORY · 1]", stderr.getvalue())
                self.assertIn("[TOOL · 1]", stderr.getvalue())
                self.assertIn("[BACKGROUND]", stderr.getvalue())
                if no_color:
                    self.assertEqual(stdout.getvalue(), "\nAssistant: Hello.\n\n")
                    self.assertNotIn("\x1b[", stderr.getvalue())
                else:
                    self.assertIn("\x1b[1;33m[MEMORY · 1]", stderr.getvalue())
                    self.assertIn("\x1b[1;35m[TOOL · 1]", stderr.getvalue())
                    self.assertIn("\x1b[1;7mAssistant:", stdout.getvalue())

    def test_background_logs_wait_for_input_but_trace_file_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            trace = Trace(terminal=True, path=path, context=False)
            stderr = io.StringIO()

            def enter_message(prompt: str) -> str:
                self.assertEqual(prompt, "› ")
                trace.emit("episode.started", scope="background")
                trace.background_line("Memory review: saved")
                self.assertEqual(stderr.getvalue(), "")
                record = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(record["event"], "episode.started")
                return ""

            with (
                redirect_stderr(stderr),
                patch("builtins.input", side_effect=enter_message),
            ):
                self.assertEqual(trace.read_input(), "")
            self.assertIn(
                "[BACKGROUND] episode.started\nMemory review: saved\n",
                stderr.getvalue(),
            )

    def test_chat_resumes_saved_turn_without_remember_command(self) -> None:
        chats: list[list[dict[str, str]]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            body = request.data
            assert isinstance(body, bytes)
            payload = json.loads(body)
            if request.full_url.endswith("/api/embed"):
                response: dict[str, object] = {"embeddings": [[1, 0]]}
            else:
                chats.append(payload["messages"])
                response = {"message": {"content": "면접 이야기구나."}}
            return io.BytesIO(json.dumps(response).encode())

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=respond),
            patch(
                "builtins.input",
                side_effect=[
                    "내일 면접이라 긴장돼.",
                    "/quit",
                    "오늘 보고 왔어.",
                    "/quit",
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            args = ["--db", str(Path(directory) / "memory.sqlite3"), "chat"]
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 0)

        self.assertEqual(len(chats), 2)
        self.assertEqual(
            chats[1][1:3],
            [
                {"role": "user", "content": "내일 면접이라 긴장돼."},
                {"role": "assistant", "content": "면접 이야기구나."},
            ],
        )
        self.assertIn("한두 문장", chats[1][0]["content"])
        self.assertEqual(chats[1][-1], {"role": "user", "content": "오늘 보고 왔어."})

    def test_live_context_keeps_the_exact_prefix_after_three_turns(self) -> None:
        payloads: list[dict[str, object]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            assert isinstance(request.data, bytes)
            payloads.append(json.loads(request.data))
            return io.BytesIO(b'{"message":{"content":"Okay."}}')

        inputs = ["First.", "Second.", "Third.", "Fourth.", "Fifth."]
        load_recent = MemoryStore.load_recent_messages
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.ollama.urlopen", side_effect=respond),
            patch("builtins.input", side_effect=[*inputs, "/quit"]),
            patch.object(
                MemoryStore,
                "load_recent_messages",
                autospec=True,
                side_effect=load_recent,
            ) as restored,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                main(["--db", str(Path(directory) / "memory.sqlite3"), "chat"]), 0
            )
            restored.assert_called_once()

        self.assertEqual(len(payloads), len(inputs))
        messages = payloads[0]["messages"]
        assert isinstance(messages, list)
        system_prompt = messages[0]
        self.assertEqual(system_prompt["role"], "system")
        self.assertIn("one or two sentences", system_prompt["content"])
        expected = [system_prompt]
        for current, payload in zip(inputs, payloads, strict=True):
            expected.append({"role": "user", "content": current})
            self.assertEqual(payload["messages"], expected)
            self.assertEqual(payload["tools"], payloads[0]["tools"])
            expected.append({"role": "assistant", "content": "Okay."})

    def test_selection_rejects_weak_and_ambiguous_matches(self) -> None:
        a = Memory(1, "user", "2026-01-01T00:00:00+00:00", "Interview")
        b = Memory(2, "user", "2026-01-01T00:00:00+00:00", "Presentation")
        selector = ScoreSelector(0.55, 0.04)
        self.assertEqual(
            choose_memory("Interview?", "interview", [Match(a, 0.4)], selector),
            (None, "below_min_score"),
        )
        self.assertEqual(
            choose_memory(
                "Interview?", "interview", [Match(a, 0.8), Match(b, 0.79)], selector
            ),
            (None, "ambiguous_scores"),
        )
        self.assertEqual(
            choose_memory(
                "Interview?", "interview", [Match(a, 0.8), Match(b, 0.6)], selector
            ),
            (a, "selected"),
        )

    def test_custom_recall_only_passes_through_known_candidates(self) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        current = "When is my interview?"
        choices = [
            Match(Memory(1, "user", "2026-12-01", "First interview."), 0.8),
            Match(Memory(2, "user", "2026-12-01", "Second interview."), 0.79),
        ]
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            for selected_id in (2, 99):
                with (
                    self.subTest(selected_id=selected_id),
                    patch.object(MemoryStore, "search", return_value=choices),
                    patch.object(
                        Ollama, "chat", return_value=Reply("Answer", None)
                    ) as chat,
                ):
                    respond_with_memory(
                        ollama,
                        store,
                        [],
                        current,
                        0.55,
                        0.04,
                        show_memory=False,
                        router=lambda history, message: RecallLookup(
                            "interview", message
                        ),
                        selector=lambda message, query, candidates, candidate_id=selected_id: (
                            CandidateSelection(candidate_id, "selected")
                        ),
                    )
                    chat.assert_called_once()
                    _, result = chat.call_args.kwargs["tool_result"]
                    excerpt = json.loads(result)["past_excerpt"]
                    if selected_id == 2:
                        self.assertEqual(excerpt["id"], 2)
                    else:
                        self.assertIsNone(excerpt)

    def test_search_reindexes_an_existing_memory_once(self) -> None:
        old = Ollama("http://localhost", "lfm3:1.7b", "embeddinggemma:300m", 1)
        new = Ollama("http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m:q8_0", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0)):
                memory = store.remember(
                    old, "user", "2026-01-01", "I have an interview."
                )
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0, 0.0)) as embed:
                self.assertEqual(store.search(new, "interview"), [Match(memory, 1.0)])
                self.assertEqual(store.search(new, "interview"), [Match(memory, 1.0)])
                self.assertEqual(
                    [call.args[0] for call in embed.call_args_list],
                    [
                        "query: interview",
                        "document: I have an interview.",
                        "query: interview",
                    ],
                )

    def test_recall_rejects_evidence_from_an_older_turn(self) -> None:
        ollama = Ollama("http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1)
        prior_question = "What did I tell you to call me?"
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            response = memory_tool_request(
                "search_memories",
                {"evidence": prior_question, "query": "preferred name"},
            )
            with (
                patch.object(
                    Ollama,
                    "_post",
                    side_effect=[response, {"message": {"content": "Sounds nice."}}],
                ),
                patch.object(MemoryStore, "search") as lookup,
            ):
                answer = respond_with_memory(
                    ollama,
                    store,
                    [{"role": "user", "content": prior_question}],
                    "I bought a book.",
                    0.55,
                    0.04,
                    show_memory=False,
                )
                self.assertEqual(answer[0].text, "Sounds nice.")
                self.assertFalse(answer[1])
                lookup.assert_not_called()
