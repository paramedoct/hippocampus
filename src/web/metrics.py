from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def host_metrics(_sample_interval: int) -> dict[str, int | float | None]:
    metrics: dict[str, int | float | None] = {
        "ram_used_bytes": None,
        "ram_total_bytes": None,
        "cpu_temp_c": None,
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
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "cpu-thermal":
                metrics["cpu_temp_c"] = int((zone / "temp").read_text()) / 1000
                break
        except (OSError, ValueError):
            continue
    return metrics
