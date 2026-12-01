import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.episodes import MemoryProposal, choose_episode
from src.memory import Memory, MemoryStore, SourceTurn
from src.ollama import Ollama, Reply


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
        turn = SourceTurn(1, f"{text} Recommend a movie.", "2026-12-01")
        decision = {"action": "add", "turn_id": 1, "excerpt": text}
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(decision), None)
        ):
            self.assertEqual(
                choose_episode(self.ollama, [turn], []), MemoryProposal(turn, text)
            )

    def test_rejects_excerpts_missing_from_source(self) -> None:
        turn = SourceTurn(1, "I have an interview on Thursday.", "2026-12-01")
        decision = {"action": "add", "turn_id": 1, "excerpt": "I passed the interview."}
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(decision), None)
        ):
            self.assertEqual(choose_episode(self.ollama, [turn], []), MemoryProposal())

    def test_update_requires_a_unique_topic_match(self) -> None:
        turn = SourceTurn(7, "My job interview moved to Friday morning.", "2026-12-01")
        other = Memory(8, "user", "2026-11-28", "Nice weather.")
        interview = Memory(
            3, "user", "2026-11-29", "I have a job interview on Thursday."
        )
        decision = {
            "action": "update",
            "turn_id": 1,
            "episode_id": 1,
            "excerpt": turn.text,
        }
        with patch.object(
            Ollama, "chat", return_value=Reply(json.dumps(decision), None)
        ):
            self.assertEqual(
                choose_episode(self.ollama, [turn], [other, interview]),
                MemoryProposal(turn, turn.text, interview),
            )
            self.assertEqual(
                choose_episode(self.ollama, [turn], [other]), MemoryProposal()
            )

    def test_batch_survives_reopen_and_only_selected_event_is_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            text = "I have a job interview on Thursday."
            for message in (text, "Thanks!", "Good night.", "Hello.", "Okay.", "Bye."):
                store.save_turn(message, "Okay.")
            store = MemoryStore(db)
            cursor, batch = store.pending_episode_batch(3)
            self.assertEqual(
                [turn.text for turn in batch], [text, "Thanks!", "Good night."]
            )
            decision = {"action": "add", "turn_id": 1, "excerpt": text}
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
                    )
                )
                embed.assert_called_once_with(f"document: {text}")
            self.assertEqual([event.text for event in store.recent_episodes()], [text])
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
                }
                with patch.object(
                    Ollama, "chat", return_value=Reply(json.dumps(decision), None)
                ):
                    proposal = choose_episode(self.ollama, batch, [existing])
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        cursor,
                        batch[-1].id,
                        proposal.source,
                        proposal.excerpt,
                        proposal.previous,
                    )
                )
            updated = store.recent_episodes()
            self.assertEqual(
                [(event.id, event.text) for event in updated],
                [(existing.id, f"{text}\nUpdate: {update}")],
            )

    def test_first_turn_can_be_saved_as_searchable_preference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            text = "I prefer jasmine tea to coffee."
            store.save_turn(text, "Okay.")
            cursor, batch = store.pending_episode_batch(1)
            decision = {"action": "add", "turn_id": 1, "excerpt": text}
            with (
                patch.object(Ollama, "chat", return_value=Reply(json.dumps(decision), None)),
                patch.object(Ollama, "embed", return_value=(1.0, 0.0)) as embed,
            ):
                proposal = choose_episode(self.ollama, batch, [])
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama, cursor, batch[0].id, proposal.source,
                        proposal.excerpt, proposal.previous,
                    )
                )
                embed.assert_called_once_with(f"document: {text}")
            reopened = MemoryStore(db)
            self.assertEqual([item.text for item in reopened.recent_episodes()], [text])
            self.assertIn(text, str(reopened.load_recent_messages(3)))
            self.assertEqual(reopened.pending_episode_batch(1), (batch[0].id, []))
