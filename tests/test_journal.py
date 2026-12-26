import json
import unittest
from unittest.mock import patch

from memory.journal import pending_count, read


def journal_line(cursor: str, source: str = "kernel") -> bytes:
    return json.dumps(
        {
            "__CURSOR": cursor,
            "__REALTIME_TIMESTAMP": "123",
            "_BOOT_ID": "boot",
            "SYSLOG_IDENTIFIER": source,
            "MESSAGE": "online",
        }
    ).encode()


class JournalTest(unittest.TestCase):
    def setUp(self) -> None:
        popen = patch("memory.journal.subprocess.Popen")
        self.process = popen.start().return_value.__enter__.return_value
        self.addCleanup(popen.stop)
        self.process.wait.return_value = 0

    def test_read_and_count_skip_ignored_sources_and_the_starting_cursor(self) -> None:
        self.process.stdout = [
            journal_line("ignored", "ollama"),
            journal_line("start"),
            journal_line("next"),
            journal_line("ignored-again", "ollama"),
            journal_line("last"),
        ]
        with patch("builtins.print") as warning:
            self.assertEqual([item.cursor for item in read("start")], ["next", "last"])
            self.assertEqual(pending_count("start"), 2)
            warning.assert_not_called()
        self.process.kill.assert_not_called()

    def test_missing_cursor_keeps_first_entry_and_warns_only_on_read(self) -> None:
        self.process.stdout = [journal_line("next"), journal_line("last")]
        with patch("builtins.print") as warning:
            self.assertEqual(pending_count("missing"), 2)
            warning.assert_not_called()
            self.assertEqual(
                [item.cursor for item in read("missing")], ["next", "last"]
            )
            warning.assert_called_once()

    def test_read_stops_process_at_limit_without_parsing_another_line(self) -> None:
        self.process.stdout = [journal_line("first"), b"invalid"]
        self.assertEqual([item.cursor for item in read(None, limit=1)], ["first"])
        self.process.kill.assert_called_once_with()

    def test_failed_journal_command_reports_the_operation(self) -> None:
        self.process.stdout = []
        self.process.wait.return_value = 1
        with self.assertRaisesRegex(OSError, "Unable to read"):
            read(None)
        with self.assertRaisesRegex(OSError, "Unable to count"):
            pending_count(None)
