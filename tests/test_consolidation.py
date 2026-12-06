import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event
from typing import Literal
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
    def test_existing_episodes_are_compacted_after_reopen(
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
            if record["event"] == "episode.consolidated" and record["absorbed_id"] == 4:
                merged.set()

        def review(
            messages: list[Message], *, response_format: dict[str, object], **_: object
        ) -> Reply:
            pair = json.loads(messages[-1]["content"])
            if "new_turns" in pair:
                return Reply('{"changes":[]}', None)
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
            self.assertEqual(store.memory_inventory(), {"episode": 4, "manual": 1})
            self.assertEqual(
                {record["id"] for record in store.memory_records()},
                {1, 2, 3, 5, manual.id},
            )
            with closing(sqlite3.connect(db)) as connection:
                mentions = connection.execute(
                    "SELECT memory_id, spoken_at FROM episode_mentions"
                ).fetchall()
            self.assertEqual(mentions, [(1, "2026-12-01T12:00:00+00:00")])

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

    def test_explicit_reschedule_replaces_conflicting_date_in_one_episode(self) -> None:
        original = "은하연구소 최종 면접은 2026-12-05에 서울 본사에서 봐."
        correction = "은하연구소 최종 면접이 2026-12-05에서 2026-12-12로 변경됐어."
        summary = "은하연구소 최종 면접은 2026-12-12에 서울 본사에서 본다."
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"HIPPOCAMPUS_TIMEZONE": "UTC"}),
            patch.object(Ollama, "embed", return_value=(1.0,)),
            patch.object(
                Ollama,
                "chat",
                side_effect=[
                    Reply(json.dumps({"summary": summary}), None),
                    Reply('{"same_identity": true, "preserves_facts": true}', None),
                ],
            ),
        ):
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            for index, text in enumerate((original, correction), start=1):
                turn = SourceTurn(index, text, f"2026-12-0{index}T12:00:00+00:00")
                self.assertTrue(
                    store.finish_episode_batch(
                        ollama, index - 1, index, turn, text, None
                    )
                )
            later, earlier = store.recent_episodes()
            review = review_pair(ollama, earlier, later, store.zone)
            self.assertEqual(review.relationship, "correction")
            self.assertTrue(store.finish_consolidation(ollama, earlier, [review]))
            (current,) = store.recent_episodes()
            self.assertEqual(
                (current.id, current.text, current.spoken_at, current.event_date),
                (earlier.id, summary, later.spoken_at, "2026-12-12"),
            )
            cases: tuple[tuple[Literal["spoken", "event"], int], ...] = (
                ("spoken", 1),
                ("spoken", 2),
                ("event", 12),
            )
            for basis, day in cases:
                matches = store.search(
                    ollama,
                    "은하연구소",
                    date_filter=DateFilter(basis, date(2026, 12, day), store.zone),
                )
                self.assertEqual([match.memory for match in matches], [current])
            self.assertEqual(
                store.search(
                    ollama,
                    "은하연구소",
                    date_filter=DateFilter("event", date(2026, 12, 5), store.zone),
                ),
                [],
            )

    def test_duplicate_keeps_existing_text_when_it_already_covers_both_notes(
        self,
    ) -> None:
        first = Memory(1, "user", "2026-12-01", "My Northwind interview is online.")
        second = Memory(2, "user", "2026-12-02", "The Northwind interview is remote.")
        summary = "My interview with Northwind will take place online."
        proposal = Reply(
            json.dumps(
                {
                    "relationship": "duplicate",
                    "first_evidence": "Northwind interview",
                    "second_evidence": "Northwind interview",
                }
            ),
            None,
        )
        verified = Reply('{"same_identity": true, "preserves_facts": true}', None)
        ollama = Ollama("http://localhost", "chat", "embed", 1)
        for preserves_existing in (True, False):
            verification_reply = (
                verified
                if preserves_existing
                else Reply('{"same_identity": true, "preserves_facts": false}', None)
            )
            followup = (
                []
                if preserves_existing
                else [Reply(json.dumps({"summary": summary}), None), verified]
            )
            expected = first.text if preserves_existing else summary
            with (
                self.subTest(preserves_existing=preserves_existing),
                patch.object(
                    Ollama,
                    "chat",
                    side_effect=[
                        proposal,
                        verification_reply,
                        *followup,
                    ],
                ) as chat,
            ):
                self.assertEqual(
                    review_pair(ollama, first, second, ZoneInfo("UTC")),
                    EpisodeReview(second, "duplicate", expected),
                )
                verification = json.loads(chat.call_args.args[0][-1]["content"])
                self.assertEqual(verification["summary"], expected)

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

    def test_a_correction_for_another_event_cannot_replace_the_old_record(self) -> None:
        first = Memory(
            1,
            "user",
            "2026-12-01",
            "The Northwind interview is on 2026-12-05.",
            "2026-12-05",
        )
        second = Memory(
            2,
            "user",
            "2026-12-02",
            "The Northwind fair moved to 2026-12-12.",
            "2026-12-12",
        )
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply('{"summary": "The Northwind interview is on 2026-12-12."}', None),
                Reply('{"same_identity": false, "preserves_facts": false}', None),
            ],
        ):
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            review = review_pair(ollama, first, second, ZoneInfo("UTC"))
        self.assertEqual(review, EpisodeReview(second, "uncertain"))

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

    def test_upgrade_removes_absorbed_rows_and_old_versions_but_preserves_dates(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Ollama, "embed", return_value=(1.0,)),
        ):
            db = Path(directory) / "memory.sqlite3"
            old_text = "My Northwind interview is at the west office."
            summary = "My Northwind interview is at the east office on Friday."
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.executescript("""
                    CREATE TABLE memories (
                        id INTEGER PRIMARY KEY, speaker TEXT, spoken_at TEXT, text TEXT,
                        embedding_model TEXT, embedding TEXT, kind TEXT, merged_into INTEGER
                    );
                    CREATE TABLE conversation_turns (
                        id INTEGER PRIMARY KEY, user_text TEXT, assistant_text TEXT, spoken_at TEXT
                    );
                    CREATE TABLE episode_revisions (
                        memory_id INTEGER NOT NULL, source_turn INTEGER NOT NULL,
                        excerpt TEXT NOT NULL, previous_text TEXT, previous_timing TEXT,
                        PRIMARY KEY (memory_id, source_turn)
                    );
                    CREATE TRIGGER delete_episode_revisions AFTER DELETE ON memories
                    BEGIN
                        DELETE FROM episode_revisions WHERE memory_id = OLD.id;
                    END;
                    CREATE TABLE memory_vectors (
                        memory_id INTEGER, embedding_model TEXT, embedding TEXT,
                        PRIMARY KEY (memory_id, embedding_model)
                    );
                    """)
                connection.executemany(
                    "INSERT INTO memories VALUES (?, 'user', ?, ?, 'embed', '[1.0]', 'episode', ?)",
                    [
                        (1, "2026-12-01", summary, None),
                        (2, "2026-12-03", "East office.", 1),
                    ],
                )
                connection.executemany(
                    "INSERT INTO conversation_turns VALUES (?, ?, '', ?)",
                    [(2, old_text, "2026-12-02"), (3, "East office.", "2026-12-03")],
                )
                connection.executemany(
                    "INSERT INTO episode_revisions VALUES (2, ?, ?, ?, NULL)",
                    [(2, old_text, None), (3, "East office.", old_text)],
                )
                connection.execute(
                    "INSERT INTO memory_vectors VALUES (2, 'other', '[1.0]')"
                )

            store = MemoryStore(db)
            self.assertEqual(MemoryStore(db).memory_inventory(), {"episode": 1})
            ollama = Ollama("http://localhost", "chat", "embed", 1)
            for day in (1, 2, 3):
                group = store.search(
                    ollama,
                    "Northwind",
                    date_filter=DateFilter(
                        "spoken", date(2026, 12, day), ZoneInfo("UTC")
                    ),
                )
                self.assertEqual(
                    [(match.memory.id, match.memory.text) for match in group],
                    [(1, summary)],
                )
            new_memory = store.remember(ollama, "user", "2026-12-04", "A new memory.")
            self.assertGreater(new_memory.id, 2)
            with closing(sqlite3.connect(db)) as connection:
                self.assertIsNone(
                    connection.execute("SELECT 1 FROM memory_vectors").fetchone()
                )
                self.assertEqual(
                    connection.execute(
                        "PRAGMA table_info(episode_revisions)"
                    ).fetchall(),
                    [],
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
