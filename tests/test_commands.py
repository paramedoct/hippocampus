import io
import unittest
from contextlib import redirect_stdout
from subprocess import CompletedProcess
from unittest.mock import patch

from commands import main


class ServiceCommandsTest(unittest.TestCase):
    def test_status_preserves_systemctl_exit_code_without_sudo(self) -> None:
        command = ["systemctl", "status", "vigreux.service"]
        with (
            patch("commands.os.geteuid", return_value=1000),
            patch(
                "commands.subprocess.run",
                return_value=CompletedProcess(command, 3),
            ) as run,
        ):
            self.assertEqual(main(["status"]), 3)
        run.assert_called_once_with(command, check=False)

    def test_control_actions_call_systemctl_with_sudo_for_non_root(self) -> None:
        for action in ("start", "stop", "enable", "disable"):
            for uid in (0, 1000):
                prefix = ["sudo", "--"] if uid else []
                command = [*prefix, "systemctl", action, "vigreux.service"]
                with (
                    self.subTest(action=action, uid=uid),
                    patch("commands.os.geteuid", return_value=uid),
                    patch(
                        "commands.subprocess.run",
                        return_value=CompletedProcess(command, 0),
                    ) as run,
                ):
                    self.assertEqual(main([action]), 0)
                run.assert_called_once_with(command, check=False)

    def test_bare_command_lists_actions_without_running_systemctl(self) -> None:
        output = io.StringIO()
        with patch("commands.subprocess.run") as run, redirect_stdout(output):
            self.assertEqual(main([]), 0)
        run.assert_not_called()
        self.assertIn("usage: vigreux ", output.getvalue())
        self.assertIn("{start,status,stop,enable,disable}", output.getvalue())
