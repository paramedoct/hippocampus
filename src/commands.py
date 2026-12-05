from __future__ import annotations

import argparse
import os
import subprocess
import sys

SERVICE = "hippocampus.service"
ACTIONS = ("start", "status", "stop", "enable", "disable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hippocampus", description="Control the Hippocampus systemd service"
    )
    parser.add_argument("action", choices=ACTIONS, nargs="?")
    action = parser.parse_args(argv).action
    if action is None:
        parser.print_help()
        return 0
    command = ["systemctl", action, SERVICE]
    if action != "status" and os.geteuid() != 0:
        command = ["sudo", "--", *command]
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
