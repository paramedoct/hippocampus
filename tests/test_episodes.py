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
from memory.temporal import EventTime
from ollama_client import Ollama, Reply


class EpisodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ollama = Ollama(
            "http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1
        )

    def test_one_off_request_skips_without_model_review(self) -> None:
        turn = SourceTurn(1, "오늘 밤에 볼 영화 하나 추천해 줘.", "2026-12-01")
        with patch.object(Ollama, "chat") as chat:
            proposal = choose_episode(self.ollama, [turn], [])
        chat.assert_not_called()
        self.assertEqual(proposal, MemoryProposal(reason="one_off_request"))

    def test_request_with_durable_preference_can_keep_preference(self) -> None:
        text = "I prefer films with open endings."
        summary = "The user favors movies with open endings."
        turn = SourceTurn(1, f"{text} Recommend a movie.", "2026-12-01")
        decision = {"action": "add", "turn_id": 1, "excerpt": text, "summary": summary}
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(decision), None)
        ):
            self.assertEqual(
                choose_episode(self.ollama, [turn], []),
                MemoryProposal(turn, text, summary=summary),
            )

    def test_paraphrase_retry_keeps_the_speaker_and_companion_roles(self) -> None:
        turn = SourceTurn(
            1, "어제 민수랑 바닷가에서 자전거를 탔어.", "2026-12-06T12:00:00Z"
        )
        rewritten = "사용자는 어제 바닷가에서 민수와 함께 자전거를 탔다."
        proposal = {
            "action": "add",
            "turn_id": 1,
            "excerpt": turn.text,
            "summary": "어제 민수가 바닷가에서 자전거를 탔다.",
        }
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps(proposal), None),
                Reply(rewritten, None),
            ],
        ):
            result = choose_episode(self.ollama, [turn])
        self.assertEqual((result.excerpt, result.summary), (turn.text, rewritten))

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

    def test_rejects_excerpts_missing_from_source(self) -> None:
        turn = SourceTurn(1, "I have an interview on Thursday.", "2026-12-01")
        previous = Memory(1, "user", "2026-11-29", "I have a Northwind interview.")
        with patch.object(Ollama, "chat") as chat:
            for action in ("add", "update"):
                with self.subTest(action=action):
                    decision = {
                        "action": action,
                        "turn_id": 1,
                        "episode_id": 1,
                        "excerpt": "I passed the interview.",
                    }
                    chat.return_value = Reply(json.dumps(decision), None)
                    self.assertEqual(
                        choose_episode(self.ollama, [turn], [previous]),
                        MemoryProposal(),
                    )
            self.assertEqual(chat.call_count, 2)

    def test_update_targets_the_selected_korean_episode(self) -> None:
        turn = SourceTurn(7, "면접이 금요일 오전으로 바뀌었어.", "2026-12-01")
        other = Memory(8, "user", "2026-11-28", "Nice weather.")
        interview = Memory(
            3, "user", "2026-11-29", "은하연구소 면접이 목요일에 있어.", "2026-12-03"
        )
        summary = "은하연구소 면접은 금요일 오전에 있어."
        decision = {
            "action": "update",
            "turn_id": 1,
            "episode_id": 2,
            "excerpt": turn.text,
            "summary": summary,
        }
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps(decision), None),
                Reply(json.dumps({"summary": summary}), None),
                Reply('{"same_identity": true, "preserves_facts": true}', None),
                Reply(json.dumps(decision), None),
            ],
        ):
            self.assertEqual(
                choose_episode(self.ollama, [turn], [other, interview]),
                MemoryProposal(
                    turn, turn.text, interview, summary=summary, schedule=EventTime()
                ),
            )
            self.assertEqual(
                choose_episode(self.ollama, [turn], [other]), MemoryProposal()
            )

    def test_custom_classifier_uses_same_source_validation(self) -> None:
        turn = SourceTurn(7, "I prefer jasmine tea to coffee.", "2026-12-01")
        with patch.object(Ollama, "chat") as chat:
            for excerpt in (turn.text, "I prefer black tea to coffee."):
                with self.subTest(excerpt=excerpt):
                    proposal = choose_episode(
                        self.ollama,
                        [turn],
                        classifier=lambda sources, episodes, zone, selected_excerpt=excerpt: (
                            EpisodeDecision(
                                "add",
                                turn_id=1,
                                excerpt=selected_excerpt,
                                summary="Jasmine tea is preferred over coffee.",
                            )
                        ),
                    )
                    self.assertEqual(
                        proposal.source, turn if excerpt == turn.text else None
                    )
            chat.assert_not_called()

    def test_add_keeps_the_excerpt_as_evidence_and_proposes_a_paraphrase(self) -> None:
        previous = Memory(1, "user", "2026-11-29", "I enrolled in pottery at Foxglove.")
        turn = SourceTurn(7, "My Foxglove pottery class starts at six.", "2026-12-01")
        summary = "The pottery class at Foxglove begins at six."
        proposed = {
            "action": "add",
            "turn_id": 1,
            "excerpt": turn.text,
            "summary": summary,
        }
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(proposed), None)
        ) as chat:
            self.assertEqual(
                choose_episode(self.ollama, [turn], [previous]),
                MemoryProposal(turn, turn.text, summary=summary),
            )
        chat.assert_called_once()

    def test_update_preserves_a_separate_occurrence_on_another_date(self) -> None:
        previous = Memory(
            1, "user", "2026-11-29", "My pottery class is on 2026-12-05.", "2026-12-05"
        )
        turn = SourceTurn(7, "My pottery class is on 2026-12-12.", "2026-12-01")
        summary = "Pottery class is scheduled for 2026-12-12."
        decision = {
            "action": "update",
            "turn_id": 1,
            "episode_id": 1,
            "excerpt": turn.text,
            "summary": summary,
        }
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(decision), None)
        ) as chat:
            self.assertEqual(
                choose_episode(self.ollama, [turn], [previous]),
                MemoryProposal(turn, turn.text, summary=summary),
            )
        chat.assert_called_once()

    def test_unconfirmed_update_leaves_the_source_unconsolidated(self) -> None:
        previous = Memory(1, "user", "2026-11-29", "My pottery class is at Foxglove.")
        turn = SourceTurn(7, "My pottery class starts at six.", "2026-12-01")
        decision = {
            "action": "update",
            "turn_id": 1,
            "episode_id": 1,
            "excerpt": turn.text,
        }
        with patch.object(
            Ollama,
            "chat",
            side_effect=[
                Reply(json.dumps(decision), None),
                Reply('{"summary": ""}', None),
            ],
        ):
            self.assertEqual(
                choose_episode(self.ollama, [turn], [previous]),
                MemoryProposal(reason="unverified_update"),
            )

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
