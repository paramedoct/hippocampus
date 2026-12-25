import base64
import json
import tempfile
import unittest
from contextlib import closing
from http.client import HTTPConnection
from io import BytesIO
from ipaddress import IPv4Address
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch

from conversation.context import DEFAULT_SYSTEM_PROMPT
from conversation.session import ConversationAction, ReadInput, TurnInput
from events import Trace
from memory import Match, Memory, MemoryStore
from memory.recall.service import respond_with_memory
from ollama_client import Ollama
from web.server import ASSETS, STATIC, WebServer
from web.session import WebSession


class WebSessionTest(unittest.TestCase):
    def test_consolidation_controls_run_without_reset_and_discard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = WebSession(
                Path(directory) / "memory.sqlite3",
                Ollama("http://localhost", "chat", "embed", 1),
            )
            session.store.save_turn(
                "Current fact", "Current reply",
                recalled_context=[
                    {"role": "system", "content": "First memory"},
                    {"role": "system", "content": "Second memory"},
                ],
            )
            history = session.store.load_recent_messages(3)
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                connection = HTTPConnection("127.0.0.1", server.server_port)
                try:
                    def control(payload):
                        connection.request("POST", "/api/consolidation", json.dumps(payload),
                                           {"Content-Type": "application/json"})
                        response = connection.getresponse()
                        response.read()
                        return response.status

                    self.assertEqual(control({"action": "run"}), 202)
                    self.assertEqual(session.store.load_recent_messages(3), history)
                    pending, _ = session.store.pending_conversation()
                    self.assertEqual([turn.text for turn, _ in pending], ["Current fact"])
                    key = pending[0][0].id
                    job = session.snapshot(0)["consolidation_queue"][0]
                    self.assertEqual(job["id"], key)
                    self.assertEqual(job["turns"], 1)
                    self.assertEqual(job["recall_messages"], 2)
                    self.assertEqual(control({"action": "discard", "id": key}), 202)
                    self.assertEqual(session.store.consolidation_queue(), [])
                    self.assertEqual(session.store.load_recent_messages(3), history)
                    self.assertEqual(control({"action": "discard", "id": key}), 404)
                    self.assertEqual(control({"action": "invalid"}), 400)
                    session.store.save_turn("First", "Reply")
                    current = session.store.consolidation_queue()[0]
                    request = {"action": "discard", "id": current["id"], "turns": 1}
                    session.store.save_turn("Second", "Reply")
                    history = session.store.load_recent_messages(3)
                    self.assertEqual(control(request), 409)
                    self.assertEqual(control(dict(request, action="run")), 409)
                    current = session.store.consolidation_queue()[0]
                    self.assertEqual(current["preview"], "Second")
                    self.assertEqual(current["turns"], 2)
                    self.assertEqual(control(dict(request, turns=2)), 202)
                    self.assertEqual(session.store.consolidation_queue(), [])
                    self.assertEqual(session.store.load_recent_messages(3), history)
                finally:
                    connection.close()
                    server.shutdown()
                    thread.join()

    def test_last_browser_client_does_not_reset_the_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = WebSession(
                Path(directory) / "memory.sqlite3",
                Ollama("http://localhost", "chat", "embed", 1),
            )

            session.touch_client("tab-1", now=100.0)
            self.assertFalse(session.release_client("tab-1", now=101.0))
            self.assertEqual(session.messages.qsize(), 0)

    def test_active_browser_client_prevents_presence_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = WebSession(
                Path(directory) / "memory.sqlite3",
                Ollama("http://localhost", "chat", "embed", 1),
            )

            session.touch_client("tab-1", now=100.0)
            self.assertFalse(session.expire_clients(now=129.0))
            session.touch_client("tab-1", now=129.0)
            self.assertFalse(session.expire_clients(now=158.0))
            self.assertEqual(session.messages.qsize(), 0)

    def test_expired_browser_client_does_not_reset_the_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = WebSession(
                Path(directory) / "memory.sqlite3",
                Ollama("http://localhost", "chat", "embed", 1),
            )

            session.touch_client("tab-1", now=100.0)
            self.assertFalse(session.expire_clients(now=131.0))
            self.assertEqual(session.messages.qsize(), 0)

    def test_dialogue_font_asset(self) -> None:
        path, mime = STATIC["/vendor/PretendardVariable.woff2"]
        self.assertEqual(mime, "font/woff2")
        self.assertEqual((ASSETS / path).read_bytes()[:4], b"wOF2")
        self.assertTrue((ASSETS / "vendor/pretendard.LICENSE").is_file())

    def test_deleted_memory_disappears_from_inventory_and_recall(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "embed", return_value=(1.0,)),
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            memory = store.remember(ollama, "user", "2026-12-01", "I like jasmine tea.")
            self.assertTrue(store.delete_memory(memory.id))
            self.assertFalse(store.delete_memory(memory.id))
            self.assertEqual(store.memory_records(), [])
            self.assertEqual(store.search(ollama, "tea"), [])

    def test_edits_memory_over_http_and_refreshes_its_search_vector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(Path(directory) / "memory.sqlite3", ollama)
            original = "John lives in Suwon."
            updated = "John lives in Seoul."
            with patch.object(Ollama, "embed", return_value=(0.0, 1.0)):
                note = session.store.remember(
                    ollama, "user", "2026-12-01", original, entities=("John",)
                )
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    with closing(
                        HTTPConnection("127.0.0.1", server.server_port)
                    ) as client:
                        path = f"/api/memories/{note.id}"
                        for text, expected in (
                            (" ", 400),
                            (updated, 200),
                            ("Stale edit", 409),
                        ):
                            client.request(
                                "PATCH",
                                path,
                                json.dumps({"text": text, "original": original}),
                                {"Content-Type": "application/json"},
                            )
                            response = client.getresponse()
                            payload = json.loads(response.read())
                            self.assertEqual(response.status, expected)
                            if expected == 200:
                                self.assertEqual(payload["record"]["id"], note.id)
                                self.assertEqual(
                                    payload["record"]["entities"], ["John"]
                                )
                                self.assertEqual(payload["record"]["text"], updated)
                finally:
                    server.shutdown()
                    thread.join()
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0)) as embed:
                (match,) = session.store.search(ollama, "Seoul", entity="John")
            self.assertEqual(embed.call_count, 2)
            self.assertEqual(match.memory.text, updated)
            self.assertEqual(match.score, 1.0)

    def test_profile_upload_restart_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(database, ollama)
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    with closing(
                        HTTPConnection("127.0.0.1", server.server_port)
                    ) as client:
                        client.request("GET", "/profile-cat.png")
                        response = client.getresponse()
                        self.assertEqual(response.status, 200)
                        photo = base64.b64encode(response.read()).decode()
                        default = {"display_name": "hippocampus", "photo_base64": None}
                        saved = {"display_name": "Nova", "photo_base64": photo}
                        reset = {"display_name": "Nova", "photo_base64": None}
                        for payload, status, expected in (
                            (None, None, default),
                            (
                                {"photo_base64": photo},
                                200,
                                {**default, "photo_base64": photo},
                            ),
                            ({"display_name": "Nova"}, 200, saved),
                            ({**saved, "display_name": " "}, 400, saved),
                            ({**saved, "photo_base64": "aW52YWxpZA=="}, 400, saved),
                            ({"photo_base64": None}, 200, reset),
                        ):
                            if status is not None:
                                client.request(
                                    "POST",
                                    "/api/profile",
                                    json.dumps(payload),
                                    {"Content-Type": "application/json"},
                                )
                                response = client.getresponse()
                                self.assertEqual(
                                    response.status, status, response.read()
                                )
                            client.request("GET", "/api/profile")
                            self.assertEqual(
                                json.loads(client.getresponse().read()), expected
                            )
                            reopened = WebSession(database, ollama)
                            self.assertEqual(reopened.profile.current, expected)
                finally:
                    server.shutdown()
                    thread.join()

    def test_system_prompt_is_editable_removable_and_persistent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(database, ollama)
            self.assertEqual(
                session.snapshot(0)["system_prompt"], DEFAULT_SYSTEM_PROMPT
            )
            with WebServer(IPv4Address("127.0.0.1"), 0, session) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    with closing(
                        HTTPConnection("127.0.0.1", server.server_port)
                    ) as client:
                        prompt = "Use short answers.\nKeep the user's language."
                        for value, expected in ((prompt, 200), (None, 400), ("", 200)):
                            client.request(
                                "POST",
                                "/api/system-prompt",
                                json.dumps({"system_prompt": value}),
                                {"Content-Type": "application/json"},
                            )
                            response = client.getresponse()
                            response.read()
                            self.assertEqual(response.status, expected)
                            saved = prompt if value is None else value
                            client.request("GET", "/api/state")
                            response = client.getresponse()
                            self.assertEqual(
                                json.loads(response.read())["system_prompt"], saved
                            )
                            self.assertEqual(
                                WebSession(database, ollama).snapshot(0)[
                                    "system_prompt"
                                ],
                                saved,
                            )
                finally:
                    server.shutdown()
                    thread.join()

    def test_background_reasoning_stream_keeps_the_structured_reply(self) -> None:
        events: list[dict[str, object]] = []
        ollama = Ollama(
            "http://localhost",
            "chat",
            "embed",
            1,
            trace=Trace(listener=events.append, context=True),
            trace_scope="background",
            think=True,
        )
        chunks = BytesIO(
            b'{"message":{"thinking":"Compare the two notes."},"done":false}\n'
            b'{"message":{"content":"{}"},"done":true,"done_reason":"stop"}\n'
        )
        with patch("ollama_client.urlopen", return_value=chunks):
            reply = ollama.chat(
                [{"role": "user", "content": "Compare."}],
                temperature=0,
                response_format={"type": "object"},
            )
        self.assertEqual(reply.text, "{}")
        self.assertEqual(
            [event["event"] for event in events],
            ["ollama.request", "ollama.thinking", "ollama.response"],
        )
        self.assertEqual(events[1]["context"], {"text": "Compare the two notes."})

    def test_model_tool_call_only_streams_the_reply_with_memory(self) -> None:
        received: list[str | None] = []
        ollama = Ollama(
            "http://localhost", "chat", "embed", 1, on_chat_chunk=received.append
        )
        initial = BytesIO(
            b'{"message":{"content":"Draft","tool_calls":[{"function":'
            b'{"name":"search_memories","arguments":{"query":"meeting with Sam",'
            b'"evidence":"meeting with Sam"}}}]}}'
        )
        final = BytesIO(b'{"message":{"content":"How did it go?"},"done":true}\n')
        memory = Memory(3, "user", "2026-01-01", "I have a meeting with Sam.")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ollama_client.urlopen", side_effect=[initial, final]),
            patch.object(MemoryStore, "search", return_value=[Match(memory, 1.0)]),
        ):
            reply, followed_up = respond_with_memory(
                ollama,
                MemoryStore(Path(directory) / "test.sqlite3"),
                [],
                "When was my meeting with Sam?",
                0.55,
                0.04,
            )

        self.assertTrue(followed_up)
        self.assertEqual(reply.text, "How did it go?")
        self.assertEqual(received, [None, "How did it go?"])

    def test_past_reference_does_not_trigger_a_search_without_a_tool_call(self) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        response = BytesIO(b'{"message":{"content":"Which gift do you mean?"}}')
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ollama_client.urlopen", return_value=response),
            patch.object(MemoryStore, "search") as search,
        ):
            reply, followed_up = respond_with_memory(
                ollama,
                MemoryStore(Path(directory) / "test.sqlite3"),
                [],
                "What did I tell you about the gift before?",
                0.55,
                0.04,
            )

        search.assert_not_called()
        self.assertFalse(followed_up)
        self.assertEqual(reply.text, "Which gift do you mean?")

    def test_web_turns_track_busy_state_and_preserve_recorded_context(self) -> None:
        received, release, finished = Event(), Event(), Event()

        def run_chat(
            store: MemoryStore,
            ollama: Ollama,
            read_input: ReadInput,
            initial_settings: tuple[float, float],
        ) -> None:
            history: list[str] = []
            ollama.debug("context.restored", detail={"history": history})
            message = read_input()
            assert isinstance(message, TurnInput)
            assert ollama.on_chat_chunk is not None
            ollama.on_chat_chunk("Hel")
            received.set()
            if release.wait(3):
                history.append(message.text)
                ollama.debug("turn.finished", detail={"reply": message.text})
                finished.set()

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "test.sqlite3"
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            session = WebSession(database, ollama, run=run_chat)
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

    def wait_for_event(
        self, session: WebSession, name: str, *, after: int = 0
    ) -> dict[str, object]:
        deadline = monotonic() + 3
        while monotonic() < deadline:
            events = session.snapshot(after)["events"]
            assert isinstance(events, list)
            for event in events:
                assert isinstance(event, dict)
                if event["event"] == name:
                    return event
            sleep(0.01)
        self.fail(f"Missing web event {name}: {session.snapshot(after)}")

    def test_web_restarts_and_injects_retrieved_passages(
        self,
    ) -> None:
        fact = "My pottery class starts at Cedar Studio."
        question = "Where is my pottery class?"
        control = "How do I boil rice?"
        prompt = "Keep replies short."
        followup = "That's the one I'm attending."
        user_facts = (
            "The user attends classes at Cedar Studio.",
            "The user studies ceramics.",
            "The user is learning to use a pottery wheel.",
            "The user prefers evening classes.",
        )
        previous = "The user enjoys sketching."
        facts = (user_facts[0],)
        compacted_conversation = "\n".join("" + v for v in facts)
        stages: list[str] = []

        def respond(
            client: Ollama, path: str, payload: dict[str, object]
        ) -> dict[str, object]:
            if path == "/api/embed":
                texts = payload["input"]
                if isinstance(texts, list):
                    return {
                        "embeddings": [
                            [1, 0] if text == user_facts[0] else [0, 1]
                            for text in texts
                        ]
                    }
                if texts == previous:
                    return {"embeddings": [[0, 1]]}
                return {"embeddings": [[-1, 0] if texts == control else [1, 0]]}
            assert path == "/api/chat"
            messages = payload["messages"]
            assert isinstance(messages, list)
            content = messages[-1]["content"]
            if payload.get("format"):
                self.assertEqual(list(payload["format"]["properties"]), ["summary"])
                self.assertEqual(
                    [m["content"] for m in messages[1:-1]],
                    [fact, "Okay.", followup, "Okay."],
                )
                stages.append("compact conversation")
                return {
                    "message": {
                        "content": json.dumps(
                            {"summary": compacted_conversation}
                        )
                    }
                }
            if content == question:
                self.assertIn(prompt, messages[0]["content"])
                self.assertIn(user_facts[0], messages[0]["content"])
                self.assertNotIn(previous, messages[0]["content"])
                self.assertNotIn(fact, str(messages))
                self.assertNotIn("tools", payload)
                self.assertNotIn("tool", [m["role"] for m in messages])
                return {"message": {"content": "Cedar Studio."}}
            if messages[-1]["content"] == control:
                self.assertEqual(messages[-1], {"role": "user", "content": control})
                self.assertNotIn(prompt, str(messages))
                self.assertNotIn(DEFAULT_SYSTEM_PROMPT, str(messages))
            return {"message": {"content": "Okay."}}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "_post", autospec=True, side_effect=respond),
        ):
            database = Path(directory) / "test.sqlite3"
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            first = WebSession(database, ollama)
            first.thread.start()
            try:
                first.save_settings((0.50, 0.06))
                first.save_system_prompt(prompt)
                self.assertTrue(first.submit(fact))
                self.wait_for_event(first, "turn.finished")
                cursor = first.snapshot(0)["cursor"]
                assert isinstance(cursor, int)
                self.assertTrue(first.submit(followup))
                self.wait_for_event(first, "turn.finished", after=cursor)
                self.assertEqual(first.store.pending_turn(), ([], None))
                self.assertEqual(first.store.memory_inventory(), {})
            finally:
                first.close()

            second = WebSession(database, ollama)
            second.store.remember(ollama, "user", "2026-12-01T00:00:00+00:00", previous)
            second.thread.start()
            try:
                self.assertEqual(
                    second.snapshot(0)["recall_settings"],
                    {"min_score": 0.50, "min_gap": 0.06},
                )
                restored = self.wait_for_event(second, "context.restored")["context"]
                self.assertIn(fact, str(restored))
                self.assertTrue(second.submit(ConversationAction.RESET))
                self.wait_for_event(second, "context.reset")
                self.assertEqual(second.store.load_recent_messages(3), [])
                self.assertEqual(stages, [])
                (job,) = second.store.consolidation_queue()
                self.assertEqual(job["status"], "queued")
                key = job["id"]
                assert isinstance(key, int)
                second.request_consolidation(key)
                self.assertEqual(
                    self.wait_for_event(second, "memory.extraction_finished")[
                        "changes"
                    ],
                    len(facts),
                )
                self.assertEqual(stages, ["compact conversation"])
                started = self.wait_for_event(second, "memory.extraction_started")
                source = started["context"]
                assert isinstance(source, dict)
                self.assertEqual(
                    [(row["user"], row["assistant"]) for row in source["conversation"]],
                    [(fact, "Okay."), (followup, "Okay.")],
                )
                results = [
                    event["context"]
                    for event in second.events
                    if event["event"] == "memory.consolidation_stage"
                    and event["status"] == "complete"
                    and isinstance(event.get("context"), dict)
                ]
                self.assertEqual(len(results), 1)
                assert isinstance(results[0], dict)
                self.assertEqual(results[0]["text"], compacted_conversation)
                self.assertEqual(results[0]["changes"], len(facts))
                self.assertEqual([x["text"] for x in results[0]["edits"]], list(facts))
                saved = self.wait_for_event(second, "memory.extraction_finished")[
                    "context"
                ]["saved"]
                self.assertEqual(
                    {row["id"]: row["text"] for row in saved},
                    {n.id: n.text for n in second.store.notes() if n.text in facts},
                )
                self.assertEqual(
                    [note.text for note in second.store.notes()],
                    [*reversed(facts), previous],
                )
                self.assertTrue(second.submit(question))
                self.assertEqual(
                    self.wait_for_event(second, "turn.finished")["context"],
                    {"reply": "Cedar Studio."},
                )
                search = self.wait_for_event(second, "memory.search")
                self.assertEqual(search["decision"], "retrieved")
                included = search["included"]
                assert isinstance(included, list)
                self.assertEqual(
                    included,
                    [
                        next(
                            n.id
                            for n in second.store.notes()
                            if n.text == user_facts[0]
                        )
                    ],
                )
                cursor = second.snapshot(0)["cursor"]
                assert isinstance(cursor, int)
                second.save_system_prompt("")
                self.assertTrue(second.submit(control))
                self.assertEqual(
                    self.wait_for_event(second, "memory.search", after=cursor)[
                        "decision"
                    ],
                    "no_candidates",
                )
                self.wait_for_event(second, "turn.finished", after=cursor)
            finally:
                second.close()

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
        with patch("ollama_client.urlopen", return_value=chunks):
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
