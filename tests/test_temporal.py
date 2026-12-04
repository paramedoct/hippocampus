from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.memory import MemoryStore, SourceTurn
from src.memory.recall.service import respond_with_memory
from src.memory.temporal import DateFilter
from src.ollama import Ollama, Reply, ToolCall


class TemporalMemoryTest(unittest.TestCase):
    def test_schedule_and_spoken_date_diverge_after_an_update(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"HIPPOCAMPUS_TIMEZONE": "Asia/Seoul"}),
            patch.object(Ollama, "embed", return_value=(1.0, 0.0)),
        ):
            zone = ZoneInfo("Asia/Seoul")
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            original = SourceTurn(
                1, "내일 오후 7시 20분에 수업이 있어.", "2026-12-04T15:30:00+00:00"
            )
            correction = SourceTurn(
                2, "수업이 오후 8시로 바뀌었어.", "2026-12-06T15:30:00+00:00"
            )
            with closing(sqlite3.connect(database)) as db, db:
                db.executemany(
                    "INSERT INTO conversation_turns (id, user_text, assistant_text, spoken_at) "
                    "VALUES (?, ?, '', ?)",
                    [
                        (turn.id, turn.text, turn.spoken_at)
                        for turn in (original, correction)
                    ],
                )
            self.assertTrue(
                store.finish_episode_batch(ollama, 0, 1, original, original.text, None)
            )
            before = store.recent_episodes()[0]
            self.assertEqual(
                (before.event_date, before.event_time), ("2026-12-06", "19:20")
            )
            self.assertTrue(
                store.finish_episode_batch(
                    ollama,
                    1,
                    2,
                    correction,
                    correction.text,
                    before,
                    summary="수업은 오후 8시에 시작한다.",
                )
            )
            store = MemoryStore(database)
            current = store.recent_episodes()[0]
            self.assertEqual(
                (current.event_date, current.event_time), ("2026-12-06", "20:00")
            )
            earlier = store.previous_version(current)
            assert earlier is not None
            self.assertEqual(earlier["event_time"], "19:20")
            cases: tuple[tuple[Literal["event", "spoken"], int, bool], ...] = (
                ("event", 6, True),
                ("event", 5, False),
                ("spoken", 5, True),
                ("spoken", 6, False),
                ("spoken", 7, True),
            )
            for basis, day, found in cases:
                with self.subTest(basis=basis, day=day):
                    matches = store.search(
                        ollama,
                        "class",
                        date_filter=DateFilter(basis, date(2026, 12, day), zone),
                    )
                    self.assertEqual(bool(matches), found)

            question = "수업이 바뀌기 전에는 몇 시였어?"
            call = ToolCall(
                "search_memories",
                {"query": "class", "evidence": question},
            )
            with patch.object(
                Ollama,
                "chat",
                side_effect=[Reply("", None, tool_call=call), Reply("19:20", None)],
            ) as chat:
                respond_with_memory(
                    ollama, store, [], question, 0.55, 0.04, show_memory=False
                )
            _, tool_result = chat.call_args.kwargs["tool_result"]
            payload = json.loads(tool_result)
            self.assertNotIn("past_excerpt", payload)
            self.assertEqual(payload["previous_version"]["event_time"], "19:20")

            question = "2026-12-06 수업은 몇 시야?"
            call = ToolCall(
                "search_memories",
                {"query": "class", "evidence": question, "when": "2026-12-06"},
            )
            with patch.object(
                Ollama,
                "chat",
                side_effect=[Reply("", None, tool_call=call), Reply("20:00", None)],
            ) as chat:
                respond_with_memory(
                    ollama, store, [], question, 0.55, 0.04, show_memory=False
                )
            _, tool_result = chat.call_args.kwargs["tool_result"]
            payload = json.loads(tool_result)
            self.assertEqual(
                payload["date_filter"], {"basis": "event", "date": "2026-12-06"}
            )
            self.assertEqual(payload["past_excerpt"]["event_time"], "20:00")
