from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch a benchmark command detached from the current terminal.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--log-root", type=Path, default=Path("reports/benchmarks/background"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("missing command to launch")

    record = launch_detached(name=args.name, command=command, log_root=args.log_root)
    print(f"launched {record['name']}")
    print(f"pid: {record['pid']}")
    print(f"log: {record['log_path']}")
    print(f"pid_file: {record['pid_path']}")
    return 0


def launch_detached(*, name: str, command: list[str], log_root: Path) -> dict[str, Any]:
    log_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_name = _safe_name(name)
    log_path = log_root / f"{safe_name}-{timestamp}.log"
    pid_path = log_root / f"{safe_name}-{timestamp}.pid.json"

    with log_path.open("ab") as log_handle:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=Path.cwd(),
            start_new_session=True,
        )

    record = {
        "name": name,
        "pid": process.pid,
        "command": command,
        "log_path": str(log_path),
        "pid_path": str(pid_path),
        "started_at": timestamp,
    }
    pid_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def _safe_name(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
    return safe.strip("._-") or "benchmark"


if __name__ == "__main__":
    raise SystemExit(main())
