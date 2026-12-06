import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory import Memory, MemoryStore, SourceTurn
from memory.episodes.classifier import EpisodeDecision
from memory.episodes.review import MemoryProposal, choose_episode
from ollama_client import Ollama, Reply


class EpisodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ollama = Ollama(
            "http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1
        )

    def test_one_off_request_skips_when_the_model_says_to_skip(self) -> None:
        turn = SourceTurn(1, "오늘 밤에 볼 영화 하나 추천해 줘.", "2026-12-01")
        with patch.object(
            Ollama, "chat", return_value=Reply('{"action":"skip"}', None)
        ) as chat:
            self.assertEqual(choose_episode(self.ollama, [turn]), MemoryProposal())
        chat.assert_called_once()

    def test_episode_summary_is_saved_from_the_first_model_response(self) -> None:
        turn = SourceTurn(
            1, "어제 민수랑 바닷가에서 자전거를 탔어.", "2026-12-06T12:00:00Z"
        )
        summary = "사용자는 어제 바닷가에서 민수와 함께 자전거를 탔다."
        response = {
            "action": "add",
            "turn_id": 1,
            "summary": summary,
            "consume_source": True,
        }
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(response), None)
        ) as chat:
            result = choose_episode(self.ollama, [turn])
        self.assertEqual((result.excerpt, result.summary), (turn.text, summary))
        self.assertTrue(result.consume_source)
        chat.assert_called_once()

    def test_repeated_episode_records_new_evidence_without_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(database)
            original = SourceTurn(
                1, "My interview is on 2026-12-06.", "2026-12-01T12:00:00Z"
            )
            repeat = SourceTurn(2, original.text, "2026-12-02T12:00:00Z")
            summary = "The interview is scheduled for 2026-12-06."
            with patch.object(Ollama, "embed", return_value=(1.0,)) as embed:
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        0,
                        original.id,
                        original,
                        original.text,
                        None,
                        summary=summary,
                    )
                )
                (saved,) = store.recent_episodes()
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        1,
                        repeat.id,
                        repeat,
                        repeat.text,
                        saved,
                        summary=saved.text,
                        schedule=saved.schedule,
                    )
                )
            embed.assert_called_once()
            self.assertEqual(store.recent_episodes(), [saved])
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(
                    connection.execute(
                        "SELECT spoken_at FROM episode_mentions WHERE memory_id = ?",
                        (saved.id,),
                    ).fetchall(),
                    [(repeat.spoken_at,)],
                )

    def test_update_uses_identifiers_and_summary_from_the_same_response(self) -> None:
        turn = SourceTurn(7, "면접 날짜가 바뀌었어.", "2026-12-01")
        other = Memory(8, "user", "2026-11-28", "Nice weather.")
        interview = Memory(
            3, "user", "2026-11-29", "은하연구소 면접이 목요일에 있어.", "2026-12-03"
        )
        summary = "은하연구소 면접은 2026-12-04 오전에 있어."
        response = {
            "action": "update",
            "turn_id": 1,
            "episode_id": 2,
            "summary": summary,
        }
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(response), None)
        ) as chat:
            result = choose_episode(self.ollama, [turn], [other, interview])
        self.assertEqual(
            (result.source, result.previous, result.summary), (turn, interview, summary)
        )
        self.assertEqual(
            result.schedule.event_date if result.schedule else None, "2026-12-04"
        )
        chat.assert_called_once()

    def test_wrong_record_id_is_ignored_without_followup_calls(self) -> None:
        turn = SourceTurn(7, "I moved the meeting.", "2026-12-01")
        with patch.object(Ollama, "chat") as chat:
            proposal = choose_episode(
                self.ollama,
                [turn],
                classifier=lambda *_: EpisodeDecision(
                    "update", turn_id=1, episode_id=2, summary="Meeting moved."
                ),
            )
        self.assertEqual(proposal, MemoryProposal())
        chat.assert_not_called()

    def test_batch_survives_reopen_and_only_selected_event_is_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            text = "My Northwind job interview is on Thursday."
            summary = "The job interview with Northwind is scheduled for Thursday."
            for message in (text, "Thanks!", "Good night.", "Hello.", "Okay.", "Bye."):
                store.save_turn(message, "Okay.")
            store = MemoryStore(db)
            cursor, batch = store.pending_episode_batch(3)
            self.assertEqual(
                [turn.text for turn in batch], [text, "Thanks!", "Good night."]
            )
            decision = {
                "action": "add",
                "turn_id": 1,
                "excerpt": text,
                "summary": summary,
            }
            with patch.object(
                Ollama, "chat", return_value=Reply(json.dumps(decision), None)
            ):
                proposal = choose_episode(self.ollama, batch, [])
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0)) as embed:
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        cursor,
                        batch[-1].id,
                        proposal.source,
                        proposal.excerpt,
                        proposal.previous,
                        summary=proposal.summary,
                    )
                )
                embed.assert_called_once_with(f"document: {summary}")
            self.assertEqual(
                [event.text for event in store.recent_episodes()], [summary]
            )
            self.assertEqual(len(store.pending_episode_batch(3)[1]), 3)
            self.assertEqual(len(store.load_recent_messages(100)), 12)

            update = "The interview moved to Friday."
            for message in (
                update,
                "Thanks again.",
                "Goodbye.",
                "Hello.",
                "Okay.",
                "Bye.",
            ):
                store.save_turn(message, "Okay.")
            cursor, batch = store.pending_episode_batch(3)
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0)):
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama, cursor, batch[-1].id, None, "", None
                    )
                )
                cursor, batch = store.pending_episode_batch(3)
                existing = store.recent_episodes()[0]
                decision = {
                    "action": "update",
                    "turn_id": 1,
                    "episode_id": 1,
                    "excerpt": update,
                    "summary": "My Northwind job interview is on Friday.",
                }
                with patch.object(
                    Ollama,
                    "chat",
                    side_effect=[
                        Reply(json.dumps(decision), None),
                        Reply(json.dumps({"summary": decision["summary"]}), None),
                        Reply(
                            '{ "same_identity": true, "preserves_facts": true }', None
                        ),
                        Reply('{"same_identity": true, "preserves_facts": true}', None),
                    ],
                ):
                    proposal = choose_episode(self.ollama, batch, store=store)
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        cursor,
                        batch[-1].id,
                        proposal.source,
                        proposal.excerpt,
                        proposal.previous,
                        summary=proposal.summary,
                        schedule=proposal.schedule,
                    )
                )
            updated = store.recent_episodes()
            self.assertEqual(
                [(event.id, event.text) for event in updated],
                [(existing.id, decision["summary"])],
            )
            with closing(sqlite3.connect(db)) as connection:
                mentions = connection.execute(
                    "SELECT spoken_at FROM episode_mentions WHERE memory_id = ?",
                    (existing.id,),
                ).fetchall()
            self.assertEqual(mentions, [(existing.spoken_at,)])

    def test_first_turn_can_be_saved_as_searchable_preference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            text = "I prefer jasmine tea to coffee."
            summary = "Jasmine tea is preferred over coffee."
            store.save_turn(text, "Okay.")
            cursor, batch = store.pending_episode_batch(1)
            decision = {
                "action": "add",
                "turn_id": 1,
                "excerpt": text,
                "summary": summary,
            }
            with (
                patch.object(
                    Ollama, "chat", return_value=Reply(json.dumps(decision), None)
                ),
                patch.object(Ollama, "embed", return_value=(1.0, 0.0)) as embed,
            ):
                proposal = choose_episode(self.ollama, batch, [])
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        cursor,
                        batch[0].id,
                        proposal.source,
                        proposal.excerpt,
                        proposal.previous,
                        summary=proposal.summary,
                    )
                )
                embed.assert_called_once_with(f"document: {summary}")
            reopened = MemoryStore(db)
            self.assertEqual(
                [item.text for item in reopened.recent_episodes()], [summary]
            )
            self.assertIn(text, str(reopened.load_recent_messages(3)))
            self.assertEqual(reopened.pending_episode_batch(1), (batch[0].id, []))
