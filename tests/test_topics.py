import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory.topics import Entry, Topics
from ollama_client import Ollama, OllamaError


class TopicTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.client = Ollama("http://localhost", "chat", "embed")
        self.store = Topics(Path(directory.name) / "journal.db", "embed")

    def test_replay_and_batch_order(self) -> None:
        entries = [
            Entry(str(i), i, "boot", "source", message)
            for i, message in enumerate(
                ["lost\nconnection", "backup", "lost\nconnection"]
            )
        ]
        self.store.enqueue(entries)
        with (
            patch.object(Ollama, "embed_many", side_effect=OllamaError("offline")),
            self.assertRaises(OllamaError),
        ):
            self.store.assign(self.client, 1)
        restarted = Topics(self.store.path, "embed")
        self.assertEqual(restarted.cursor(), "2")
        with patch.object(
            Ollama, "embed_many", return_value=[(1, 0), (0, 1), (1, 0)]
        ) as embed:
            self.assertEqual(restarted.assign(self.client, 1), 3)
            restarted.enqueue(entries)
            self.assertEqual(restarted.assign(self.client, 1), 0)
            embed.assert_called_once_with(["source: " + e.message for e in entries])
        with restarted.connect() as db:
            self.assertEqual(
                db.execute("SELECT count(vector) FROM entries").fetchone()[0], 3
            )
            self.assertEqual(
                [r[0] for r in db.execute("SELECT count FROM topics ORDER BY id")],
                [2, 1],
            )

    def test_journal_cursor_and_redaction(self) -> None:
        from memory.journal import entry

        item = entry(
            b'{"__CURSOR":"a","__REALTIME_TIMESTAMP":"123","_BOOT_ID":"boot",'
            b'"_SYSTEMD_UNIT":"example.service","MESSAGE":"failed token=private"}'
        )
        self.assertEqual(item.message, "failed")
        self.assertEqual(item.source, "example.service")
        self.store.enqueue([item])
        self.assertEqual(self.store.cursor(), "a")

    def test_prune_self_generated_sources_requeues_remaining_entries(self) -> None:
        self.store.enqueue(
            [
                Entry("keep", 1, "boot", "kernel", "online"),
                Entry("drop", 2, "boot", "ollama.service", "model trace"),
            ]
        )
        with patch.object(Ollama, "embed_many", return_value=[(1, 0), (0, 1)]):
            self.store.assign(self.client, 0.5)
        self.assertEqual(self.store.prune_sources({"ollama.service"}), 1)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM topics").fetchone()[0], 0)
            self.assertEqual(
                db.execute("SELECT topic FROM entries WHERE cursor='keep'").fetchone()[0],
                None,
            )

    def test_summary_retry_and_incremental_update(self) -> None:
        from ollama_client import Reply

        with (
            patch.object(Ollama, "embed_many", return_value=[(1, 0)]),
            patch.object(Ollama, "chat") as chat,
        ):
            self.store.enqueue([Entry("1", 1, "boot", "wifi", "offline")])
            self.store.assign(self.client, 0.5)
            chat.return_value = Reply("{}", 1)
            with self.assertRaises(ValueError):
                self.store.summarize(self.client)
            chat.return_value = Reply('{"summary":"lost connection"}', 1)
            self.assertTrue(self.store.summarize(self.client))
            self.assertFalse(self.store.summarize(self.client))
            self.store.enqueue([Entry("2", 2, "boot", "wifi", "online")])
            self.store.assign(self.client, 0.5)
            self.store.summarize(self.client)
            prompt = chat.call_args.args[0][-1]["content"]
            self.assertIn("lost connection", prompt)
            self.assertIn("online", prompt)
            self.assertNotIn("offline", prompt)
            self.assertTrue(chat.call_args.kwargs["think"])

    def test_summary_removes_model_thinking_tags(self) -> None:
        from memory.compaction import sanitize_journal_summary

        self.assertEqual(
            sanitize_journal_summary("fact </think>```\nnext``` {"),
            "fact next",
        )

    def test_centroid_and_threshold(self) -> None:
        self.store.enqueue(
            [Entry(str(i), i, "boot", "kernel", str(i)) for i in range(3)]
        )
        with patch.object(Ollama, "embed_many", return_value=[(1, 0), (0, 1), (0, 1)]):
            self.store.assign(self.client, 0)
        with self.store.connect() as db:
            rows = db.execute("SELECT topic,score FROM entries ORDER BY id").fetchall()
            self.assertEqual([row["topic"] for row in rows], [1, 1, 1])
            self.assertAlmostEqual(rows[2]["score"], 2**-0.5)
        self.store.enqueue([Entry("four", 4, "boot", "kernel", "four")])
        with patch.object(Ollama, "embed_many", return_value=[(1, 0)]):
            self.store.assign(self.client, 0.9)
        with self.store.connect() as db:
            self.assertEqual(
                db.execute("SELECT topic FROM entries WHERE cursor='four'").fetchone()[
                    0
                ],
                2,
            )

    def test_direct_processing_keeps_only_topic_state(self) -> None:
        from ollama_client import Reply

        entries = [
            Entry("first", 1, "boot", "kernel", "online"),
            Entry("second", 2, "boot", "kernel", "ready"),
        ]
        with (
            patch.object(
                Ollama,
                "embed_many",
                return_value=[(1, 0), (1, 0)],
            ),
            patch.object(
                Ollama,
                "chat",
                return_value=Reply('{"summary":"system ready"}', 1),
            ),
        ):
            self.assertEqual(
                self.store.process_entries(self.client, entries, 0.5),
                2,
            )
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM entries").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM topics").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT cursor FROM progress").fetchone()[0], "second")
            self.assertEqual(
                db.execute("SELECT summary FROM topics").fetchone()[0],
                "system ready",
            )
