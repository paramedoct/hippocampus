import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event
from unittest.mock import patch
from zoneinfo import ZoneInfo

from events import Trace
from memory import Memory, MemoryStore, SourceTurn
from memory.episodes.consolidation import review_pair
from memory.episodes.worker import MemoryWorker
from memory.temporal import DateFilter
from memory.types import EpisodeReview
from ollama_client import Message, Ollama, Reply


class ConsolidationTest(unittest.TestCase):
    def test_existing_episodes_are_reviewed_after_reopen_and_keep_their_sources(
        self,
    ) -> None:
        notes: tuple[str, ...] = (
            "My Northwind interview is on 2026-12-05.",
            "The Northwind recruiting presentation is at the waterfront office.",
            "My interview with Crescent is at their airport office.",
            "My Northwind interview is at the waterfront office.",
            "My Northwind interview is on 2026-12-12.",
        )
        summary = "My Northwind interview is on 2026-12-05 at the waterfront office."
        merged = Event()

        def trace(record: dict[str, object]) -> None:
            if record["event"] == "episode.consolidated" and record["archived_id"] == 4:
                merged.set()

        def review(
            messages: list[Message], *, response_format: dict[str, object], **_: object
        ) -> Reply:
            pair = json.loads(messages[-1]["content"])
            first, second = pair["first"]["id"], pair["second"]["id"]
            if "summary" in pair:
                self.assertEqual((first, second, pair["summary"]), (1, 4, summary))
                return Reply('{"same_identity": true, "preserves_facts": true}', None)
            if response_format["required"] == ["summary"]:
                self.assertEqual((first, second), (1, 4))
                return Reply(json.dumps({"summary": summary}), None)
            if (first, second) in ((1, 3), (1, 4)):
                result = {
                    "relationship": "duplicate",
                    "first_evidence": "Northwind interview",
                    "second_evidence": "Northwind interview",
                }
            else:
                result = {"relationship": "related"}
            return Reply(json.dumps(result), None)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"HIPPOCAMPUS_TIMEZONE": "UTC"}),
            patch.object(Ollama, "embed", return_value=(1.0, 0.0)),
            patch.object(Ollama, "chat", side_effect=review),
        ):
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            ollama = Ollama(
                "http://localhost", "chat", "embed", 1, trace=Trace(listener=trace)
            )
            for index, note in enumerate(notes, start=1):
                spoken_at = f"2026-12-0{index}T12:00:00+00:00"
                turn = SourceTurn(index, note, spoken_at)
                with closing(sqlite3.connect(db)) as connection, connection:
                    connection.execute(
                        "INSERT INTO conversation_turns VALUES (?, ?, '', ?, 0)",
                        (turn.id, turn.text, turn.spoken_at),
                    )
                self.assertTrue(
                    store.finish_episode_batch(
                        ollama, index - 1, index, turn, note, None
                    )
                )
            manual = store.remember(ollama, "user", "2026-12-01", notes[0])
            worker = MemoryWorker(MemoryStore(db), ollama)
            try:
                worker.resume()
                self.assertTrue(merged.wait(3))
            finally:
                worker.close()

            store = MemoryStore(db)
            active = store.search(ollama, "Northwind")
            self.assertEqual(
                {item.memory.id for item in active}, {1, 2, 3, 5, manual.id}
            )
            group = store.search(
                ollama,
                "Northwind interview",
                date_filter=DateFilter("spoken", date(2026, 12, 4), ZoneInfo("UTC")),
            )
            self.assertEqual(
                [(item.memory.id, item.memory.text) for item in group], [(1, summary)]
            )
            current = group[0].memory
            self.assertEqual(current.event_date, "2026-12-05")
            self.assertIsNone(store.previous_version(current))
            archive = next(item for item in store.memory_records() if item["id"] == 4)
            self.assertEqual((archive["text"], archive["merged_into"]), (notes[3], 1))
            with closing(sqlite3.connect(db)) as connection:
                revisions = connection.execute(
                    "SELECT source_turn, excerpt FROM episode_revisions ORDER BY source_turn"
                ).fetchall()
            self.assertEqual(revisions, list(enumerate(notes, start=1)))

    def test_known_schedule_conflicts_block_pair_review(self) -> None:
        first = Memory(1, "user", "2026-12-01", "Interviews at Northwind", "2026-12-05")
        second = Memory(
            2, "user", "2026-12-02", "Interviews at Northwind", "2026-12-12"
        )
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(Ollama, "chat") as chat:
            self.assertEqual(
                review_pair(ollama, first, second, ZoneInfo("UTC")),
                EpisodeReview(second, "conflicting"),
            )
        chat.assert_not_called()

    def test_a_summary_that_drops_a_fact_is_rejected(self) -> None:
        first = Memory(1, "user", "2026-12-01", "The Northwind interview is online.")
        second = Memory(
            2, "user", "2026-12-02", "The Northwind interview lasts 30 minutes."
        )
        proposal = {
            "relationship": "complementary",
            "first_evidence": "Northwind interview",
            "second_evidence": "Northwind interview",
        }
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps(proposal), None),
                Reply('{"summary": "My Northwind interview lasts 30 minutes."}', None),
                Reply('{"same_identity": true, "preserves_facts": false}', None),
            ],
        ):
            self.assertEqual(
                review_pair(ollama, first, second, ZoneInfo("UTC")),
                EpisodeReview(second, "uncertain"),
            )

    def test_schema_upgrade_queues_previously_saved_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("""
                    CREATE TABLE memories (
                        id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                        embedding_model TEXT, embedding TEXT, kind TEXT
                    )
                    """)
                connection.execute("""
                    INSERT INTO memories VALUES (
                        1, 'user', '2026-12-01', 'I work at Northwind.',
                        'embed', '[1.0]', 'episode'
                    )
                    """)
            store = MemoryStore(db)
            self.assertEqual(
                store.pending_consolidation(),
                Memory(1, "user", "2026-12-01", "I work at Northwind."),
            )

    def test_changed_snapshot_cannot_be_merged_by_a_stale_review(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "embed", return_value=(1.0, 0.0)),
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            text = "I work at Northwind."
            for index in (1, 2):
                turn = SourceTurn(index, text, f"2026-12-0{index}")
                self.assertTrue(
                    store.finish_episode_batch(
                        ollama, index - 1, index, turn, text, None
                    )
                )
            peer, anchor = store.recent_episodes()
            corrected = SourceTurn(3, "I now work at Crescent.", "2026-12-03")
            self.assertTrue(
                store.finish_episode_batch(
                    ollama,
                    2,
                    3,
                    corrected,
                    corrected.text,
                    peer,
                    summary=corrected.text,
                )
            )
            self.assertFalse(
                store.finish_consolidation(
                    ollama, anchor, [EpisodeReview(peer, "duplicate", text)]
                )
            )
            self.assertEqual(store.pending_consolidation(), anchor)
            self.assertEqual(
                [item.text for item in store.recent_episodes()], [corrected.text, text]
            )
