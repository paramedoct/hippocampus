import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.episodes import MemoryProposal, choose_episode
from src.memory import Memory, MemoryStore, SourceTurn
from src.ollama import Ollama, Reply
from src.recall import profile_candidate


class EpisodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ollama = Ollama(
            "http://localhost", "lfm3:1.7b", "lfm2.5-embedding-350m", 1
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
            cursor, batch = store.pending_episode_batch(3, 3)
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
            self.assertEqual(store.pending_episode_batch(3, 3), (batch[-1].id, []))
            self.assertEqual(len(store.load_recent_messages(100)), 6)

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
            cursor, batch = store.pending_episode_batch(3, 3)
            with patch.object(Ollama, "embed", return_value=(1.0, 0.0)):
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama, cursor, batch[-1].id, None, "", None
                    )
                )
                cursor, batch = store.pending_episode_batch(3, 3)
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

    def test_durable_preference_is_saved_and_loaded_without_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "memory.sqlite3"
            store = MemoryStore(db)
            text = "I prefer jasmine tea to coffee."
            for turn in (text, "Thanks.", "Okay.", "Hello.", "Sure.", "Bye."):
                store.save_turn(turn, "Okay.")
            cursor, batch = store.pending_episode_batch(3, 3)
            decision = {
                "action": "profile",
                "turn_id": 1,
                "excerpt": text,
                "profile_key": "preferred_drink",
            }
            with (
                patch.object(
                    Ollama, "chat", return_value=Reply(json.dumps(decision), None)
                ),
                patch.object(Ollama, "embed") as embed,
            ):
                proposal = choose_episode(self.ollama, batch, [])
                self.assertTrue(
                    store.finish_episode_batch(
                        self.ollama,
                        cursor,
                        batch[-1].id,
                        proposal.source,
                        proposal.excerpt,
                        proposal.previous,
                        profile_key=proposal.profile_key,
                    )
                )
                embed.assert_not_called()
            reopened = MemoryStore(db)
            self.assertEqual(reopened.profile_keys(), ["preferred_drink"])
            self.assertEqual(reopened.profile_fact("preferred_drink"), text)
            self.assertNotIn(text, str(reopened.load_recent_messages(3)))
            self.assertEqual(
                profile_candidate(reopened, "What do I prefer instead of coffee?"),
                ("preferred_drink", text),
            )
            self.assertIsNone(
                profile_candidate(reopened, "Can I brew coffee in a French press?")
            )
