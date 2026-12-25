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
            for i, message in enumerate(["lost\nconnection", "backup", "lost\nconnection"])
        ]
        self.store.enqueue(entries)
        with patch.object(Ollama, "embed_many", side_effect=OllamaError("offline")):
            with self.assertRaises(OllamaError):
                self.store.assign(self.client, 1)
        restarted = Topics(self.store.path, "embed")
        self.assertEqual(restarted.cursor(), "2")
        with patch.object(Ollama, "embed_many", return_value=[(1,0),(0,1),(1,0)]) as embed:
            self.assertEqual(restarted.assign(self.client, 1), 3)
            restarted.enqueue(entries)
            self.assertEqual(restarted.assign(self.client, 1), 0)
            embed.assert_called_once_with(["source: " + e.message for e in entries])
        with restarted.connect() as db:
            self.assertEqual([r[0] for r in db.execute("SELECT count FROM topics ORDER BY id")], [2,1])
