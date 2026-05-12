from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from benchmarks.config import BenchmarkConfig, load_benchmark_config


PidFinder = Callable[[int], tuple[int, ...]]


def configured_ports(config: BenchmarkConfig) -> tuple[int, ...]:
    ports: set[int] = set()
    for engine in (*config.engines, *config.experiment_engines):
        ports.add(engine.port)
        ports.add(engine.proxy_port)
    return tuple(sorted(ports))


def collect_listeners(
    ports: list[int] | tuple[int, ...],
    *,
    finder: PidFinder | None = None,
) -> dict[int, tuple[int, ...]]:
    pid_finder = finder or find_listener_pids
    listeners: dict[int, tuple[int, ...]] = {}
    for port in ports:
        pids = pid_finder(port)
        if pids:
            listeners[port] = pids
    return listeners


def find_listener_pids(port: int) -> tuple[int, ...]:
    result = subprocess.run(
        ["lsof", "-nP", f"-tiTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in {0, 1}:
        stderr = result.stderr.strip()
        raise RuntimeError(f"lsof failed for port {port}: {stderr or result.returncode}")
    pids = []
    for line in result.stdout.splitlines():
        value = line.strip()
        if value:
            pids.append(int(value))
    return tuple(sorted(set(pids)))


def terminate_pids(
    pids: list[int] | tuple[int, ...],
    *,
    timeout_seconds: float = 5.0,
    port_verifier: PidFinder | None = None,
) -> dict[str, list[int]]:
    unique_pids = tuple(sorted(set(pids)))
    terminated: list[int] = []
    missing: list[int] = []

    for pid in unique_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            missing.append(pid)
            continue
        terminated.append(pid)

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if all(not _pid_is_running(pid) for pid in terminated):
            return {"terminated": terminated, "missing": missing, "killed": []}
        time.sleep(0.05)

    still_running = [pid for pid in terminated if _pid_is_running(pid)]
    killed: list[int] = []
    for pid in still_running:
        if not _pid_still_listening(pid):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
        killed.append(pid)

    return {"terminated": terminated, "missing": missing, "killed": killed}


def _pid_still_listening(pid: int) -> bool:
    try:
        result = subprocess.run(
            ["lsof", "-nP", "-p", str(pid), "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, ValueError):
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stop lingering benchmark servers on configured engine/proxy ports.")
    parser.add_argument("--config", type=Path, default=Path("configs/engines.yml"))
    parser.add_argument("--dry-run", action="store_true", help="List matching listener PIDs without killing them.")
    parser.add_argument("--timeout-seconds", type=float, default=5.0, help="Seconds to wait before SIGKILL.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    config = load_benchmark_config(args.config)
    ports = configured_ports(config)
    try:
        listeners = collect_listeners(ports)
    except FileNotFoundError:
        print("lsof is required to discover listener PIDs.", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1

    if not listeners:
        print(f"No benchmark listeners found on configured ports: {_join_ints(ports)}")
        return 0

    print("Benchmark listeners:")
    for port, pids in listeners.items():
        print(f"- port {port}: {_join_ints(pids)}")

    pids = tuple(sorted({pid for port_pids in listeners.values() for pid in port_pids}))
    if args.dry_run:
        print("Dry run only; no PIDs killed.")
        return 0

    result = terminate_pids(pids, timeout_seconds=args.timeout_seconds)
    if result["terminated"]:
        print(f"Sent SIGTERM to: {_join_ints(result['terminated'])}")
    if result["killed"]:
        print(f"Sent SIGKILL to: {_join_ints(result['killed'])}")
    if result["missing"]:
        print(f"Already exited: {_join_ints(result['missing'])}")
    return 0


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return False
    return True


def _join_ints(values: list[int] | tuple[int, ...]) -> str:
    return ", ".join(str(value) for value in values)


if __name__ == "__main__":
    raise SystemExit(main())
