import io
import json
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

from conversation.context import trim_session_history
from conversation.session import TurnInput, run_conversation
from events import Trace
from memory import Match, Memory, MemoryStore
from memory.recall.retrieval import MEMORY_CONTEXT_BYTES
from memory.recall.routing import RecallLookup
from memory.recall.selection import CandidateSelection, ScoreSelector, choose_memory
from memory.recall.service import respond_with_memory
from ollama_client import Message, Ollama, Reply, ToolCall


def memory_tool_request(name: str, arguments: dict[str, object]) -> dict[str, object]:
    return {
        "message": {
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    }


class ConversationTest(unittest.TestCase):
    def test_declarations_are_answered_without_recall_tools_or_search_guidance(
        self,
    ) -> None:
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            for current in ("Lumen is my telescope.", "루멘은 내 망원경이야."):
                with (
                    self.subTest(current=current),
                    patch.object(
                        Ollama, "chat", return_value=Reply("Got it.", None)
                    ) as chat,
                    patch.object(MemoryStore, "search") as search,
                ):
                    _, recalled = respond_with_memory(
                        ollama, store, [], current, 0.55, 0.04
                    )
                    self.assertFalse(recalled)
                    search.assert_not_called()
                    chat.assert_called_once()
                    self.assertNotIn("tools", chat.call_args.kwargs)
                    self.assertNotIn(
                        "search_memories", chat.call_args.args[0][0]["content"]
                    )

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

    def test_context_update_searches_even_without_a_model_tool_call(self) -> None:
        current = "John will visit suwon. the promised place is changed."
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            with (
                patch.object(
                    Ollama,
                    "chat",
                    side_effect=[Reply("Got it.", None), Reply("Updated.", None)],
                ) as chat,
                patch.object(MemoryStore, "search", return_value=[]) as search,
            ):
                reply, recalled = respond_with_memory(
                    ollama, store, [], current, 0.55, 0.04
                )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "Updated.")
            self.assertIn("tools", chat.call_args_list[0].kwargs)
            search.assert_called_once_with(
                ollama, current, date_filter=None, entity=None, weekdays=set()
            )

    def test_context_update_retries_an_empty_entity_scoped_search(self) -> None:
        current = "John will visit Suwon. The promised place has changed."
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        note = Memory(1, "user", "2026-01-01", "John planned to visit Seoul.")
        tool = ToolCall("search_memories", {"query": "John's visit", "entity": "User"})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                Ollama,
                "chat",
                side_effect=[Reply("", None, tool_call=tool), Reply("Updated.", None)],
            ) as chat,
            patch.object(
                MemoryStore, "search", side_effect=[[], [Match(note, 0.75)]]
            ) as search,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            reply, recalled = respond_with_memory(
                ollama, store, [], current, 0.55, 0.04
            )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "Updated.")
            self.assertEqual(
                [call.kwargs["entity"] for call in search.call_args_list],
                ["User", None],
            )
            self.assertIn(note.text, chat.call_args.kwargs["tool_result"][1])

    def test_retrieval_preserves_reply_paragraphs_and_output_limit(self) -> None:
        reply = "The zeta function is defined by the series:\n\nζ(s) = ∑ n^(-s)."
        question = "What is the zeta function?"
        events: list[dict[str, object]] = []
        payloads: list[dict[str, object]] = []

        def respond(request: Request, *, timeout: float) -> io.BytesIO:
            assert isinstance(request.data, bytes)
            payload = json.loads(request.data)
            payloads.append(payload)
            response = {"message": {"content": reply}, "done_reason": "length"}
            return io.BytesIO(json.dumps(response).encode())

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ollama_client.urlopen", side_effect=respond),
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            trace = Trace(listener=events.append, context=True)
            ollama = Ollama("http://localhost", "chat", "embed", 1, trace=trace)
            turns = iter([TurnInput(question, 0.55, 0.04)])
            run_conversation(store, ollama, lambda: next(turns, None), (0.55, 0.04))

        self.assertEqual(len(payloads), 1)
        for payload in payloads:
            options = payload["options"]
            assert isinstance(options, dict)
            self.assertNotIn("stop", options)
        finished = next(event for event in events if event["event"] == "turn.finished")
        self.assertEqual(finished["context"], {"reply": reply})
        self.assertIs(finished["output_limit_reached"], True)

    def test_retrieval_context_is_bounded_and_stays_in_one_request(self) -> None:
        first = Memory(1, "user", "2026-12-01", "첫 기억" * 1000, entities=("Mira",))
        second = Memory(
            2, "user", "2026-12-02", "Mira teaches music.", entities=("Mira",)
        )
        current = "미라에 대해 알고 있는 것"
        followup = "그 사람은 무슨 일을 해"
        low_score = Memory(
            3, "user", "2026-12-02", "Unrelated note.", entities=("John",)
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                MemoryStore,
                "search",
                side_effect=[
                    [Match(first, 0.9)],
                    [Match(second, 0.55), Match(low_score, 0.54)],
                ],
            ) as search,
            patch.object(Ollama, "chat", return_value=Reply("Okay.", None)) as chat,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            turns = iter(
                [TurnInput(current, 0.55, 0.04), TurnInput(followup, 0.55, 0.04)]
            )
            run_conversation(store, ollama, lambda: next(turns, None), (0.55, 0.04))
        self.assertEqual(
            [call.args[1] for call in search.call_args_list],
            [current, f"{current}\n{followup}"],
        )
        self.assertEqual(chat.call_count, 2)
        for call in chat.call_args_list:
            self.assertNotIn("tools", call.kwargs)
        first_prompt = chat.call_args_list[0].args[0][0]["content"]
        notes = first_prompt.split("<saved_notes>", 1)[1].rsplit("\n</saved_notes>", 1)[
            0
        ]
        self.assertIn("첫 기억", notes)
        self.assertLessEqual(len(notes.encode()), MEMORY_CONTEXT_BYTES)
        next_request = chat.call_args_list[1].args[0]
        self.assertNotIn("첫 기억", str(next_request))
        self.assertIn(second.text, next_request[0]["content"])
        self.assertNotIn(low_score.text, str(next_request))
        self.assertEqual(
            next_request[1:],
            [
                {"role": "user", "content": current},
                {"role": "assistant", "content": "Okay."},
                {"role": "user", "content": followup},
            ],
        )

    def test_model_events_include_context_only_when_enabled(self) -> None:
        private_message = "A distinctive private test message."
        with tempfile.TemporaryDirectory() as directory:
            for context in (False, True):
                with (
                    self.subTest(context=context),
                    patch(
                        "ollama_client.urlopen",
                        return_value=io.BytesIO(
                            b'{"message":{"content":"Private reply."},"prompt_eval_count":20}'
                        ),
                    ),
                ):
                    events: list[dict[str, object]] = []
                    trace = Trace(listener=events.append, context=context)
                    ollama = Ollama("http://localhost", "chat", "embed", 1, trace=trace)
                    store = MemoryStore(Path(directory) / f"{context}.sqlite3")
                    turns = iter([TurnInput(private_message, 0.55, 0.04)])

                    def read_input(
                        pending: Iterator[TurnInput] = turns,
                    ) -> TurnInput | None:
                        return next(pending, None)

                    run_conversation(store, ollama, read_input, (0.55, 0.04))
                    by_name = {event["event"]: event for event in events}
                    self.assertEqual(by_name["ollama.response"]["prompt_tokens"], 20)
                    self.assertEqual(by_name["turn.finished"]["turn"], 1)
                    self.assertEqual(private_message in json.dumps(events), context)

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
            patch("ollama_client.urlopen", side_effect=respond),
            patch.object(
                MemoryStore,
                "load_recent_messages",
                autospec=True,
                side_effect=load_recent,
            ) as restored,
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            turns = iter(TurnInput(text, 0.55, 0.04) for text in inputs)
            run_conversation(store, ollama, lambda: next(turns, None), (0.55, 0.04))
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
            self.assertNotIn("tools", payload)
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
                        router=lambda history, message: RecallLookup("interview"),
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
                self.assertEqual(
                    store.search(new, "interview"), [Match(memory, 1.0, "User")]
                )
                self.assertEqual(
                    store.search(new, "interview"), [Match(memory, 1.0, "User")]
                )
                self.assertEqual(
                    [call.args[0] for call in embed.call_args_list],
                    [
                        "query: interview",
                        "document: I have an interview.",
                        "query: interview",
                    ],
                )

    def test_recall_accepts_a_model_query_without_a_verbatim_quote(self) -> None:
        ollama = Ollama("http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1)
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            response = memory_tool_request("search_memories", {"query": "shopping"})
            with (
                patch.object(
                    Ollama,
                    "_post",
                    side_effect=[
                        response,
                        {"message": {"content": "No saved details."}},
                    ],
                ),
                patch.object(MemoryStore, "search", return_value=[]) as lookup,
            ):
                reply, recalled = respond_with_memory(
                    ollama,
                    store,
                    [],
                    "What did I buy at the shop?",
                    0.55,
                    0.04,
                )
            self.assertTrue(recalled)
            self.assertEqual(reply.text, "No saved details.")
            lookup.assert_called()
