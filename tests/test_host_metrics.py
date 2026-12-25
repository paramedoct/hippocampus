import subprocess
import unittest
from unittest.mock import MagicMock, patch

from web.metrics import host_metrics


class HostMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        host_metrics.cache_clear()
        self.addCleanup(host_metrics.cache_clear)

    @patch("web.metrics.subprocess.check_output", return_value=b"temp=35.1'C\n")
    def test_pmic_temperature_is_sampled_once_per_interval(self, command: MagicMock) -> None:
        self.assertEqual(host_metrics(1)["pmic_temp_c"], 35.1)
        self.assertEqual(host_metrics(1)["pmic_temp_c"], 35.1)
        command.assert_called_once()
        self.assertEqual(command.call_args.args[0], ["/usr/bin/vcgencmd", "measure_temp", "pmic"])

    @patch("web.metrics.subprocess.check_output")
    def test_unavailable_pmic(self, command: MagicMock) -> None:
        command.return_value = b"bad argument\n"
        self.assertIsNone(host_metrics(1)["pmic_temp_c"])
        command.side_effect = PermissionError()
        self.assertIsNone(host_metrics(2)["pmic_temp_c"])
        command.side_effect = subprocess.TimeoutExpired("vcgencmd", 0.5)
        self.assertIsNone(host_metrics(3)["pmic_temp_c"])
