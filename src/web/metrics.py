from __future__ import annotations

import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


def _pmic_temperature() -> float | None:
    try:
        output = subprocess.check_output(
            ["/usr/bin/vcgencmd", "measure_temp", "pmic"],
            stderr=subprocess.DEVNULL,
            timeout=0.5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.fullmatch(rb"temp=(-?[0-9]+(?:\.[0-9]+)?)'C", output.strip())
    return float(match[1]) if match else None


@lru_cache(maxsize=1)
def host_metrics(_sample_interval: int) -> dict[str, int | float | None]:
    metrics: dict[str, int | float | None] = {
        "ram_used_bytes": None,
        "ram_total_bytes": None,
        "sd_used_bytes": None,
        "sd_total_bytes": None,
        "cpu_temp_c": None,
        "pmic_temp_c": _pmic_temperature(),
    }
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(value.split()[0]) * 1024
        total, available = values["MemTotal"], values["MemAvailable"]
        metrics["ram_total_bytes"] = total
        metrics["ram_used_bytes"] = max(0, total - available)
    except (OSError, ValueError, KeyError, IndexError):
        pass
    try:
        storage = shutil.disk_usage("/")
        metrics["sd_used_bytes"] = storage.used
        metrics["sd_total_bytes"] = storage.total
    except OSError:
        pass
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "cpu-thermal":
                metrics["cpu_temp_c"] = int((zone / "temp").read_text()) / 1000
                break
        except (OSError, ValueError):
            continue
    return metrics
