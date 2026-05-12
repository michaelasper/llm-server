from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import uvicorn

from benchmarks.config import EngineConfig
from benchmarks.processes import ManagedProcess
from benchmarks.proxy import create_proxy_app


def start_proxy_process(
    *,
    host: str,
    port: int,
    target_base_url: str,
    trace_path: Path,
    run_root: Path,
    pair_name: str,
    normalize_message_content: bool = False,
    normalize_system_messages: bool = False,
    stream_heartbeat_seconds: float | None = None,
) -> ManagedProcess:
    import benchmarks.run_bench as _rb

    command = [
        sys.executable,
        "-m",
        "benchmarks.run_bench",
        "_serve-proxy",
        "--host",
        host,
        "--port",
        str(port),
        "--target-base-url",
        target_base_url,
        "--trace-path",
        str(trace_path),
    ]
    if normalize_message_content:
        command.append("--normalize-message-content")
    if normalize_system_messages:
        command.append("--normalize-system-messages")
    if stream_heartbeat_seconds and stream_heartbeat_seconds > 0:
        command.extend(["--stream-heartbeat-seconds", str(stream_heartbeat_seconds)])
    return _rb.start_process(
        name=f"proxy-{pair_name}",
        command=command,
        log_path=run_root / "logs" / f"proxy-{pair_name}.log",
        cwd=Path.cwd(),
        env=os.environ,
    )


def serve_proxy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--target-base-url", required=True)
    parser.add_argument("--trace-path", type=Path, required=True)
    parser.add_argument("--normalize-message-content", action="store_true")
    parser.add_argument("--normalize-system-messages", action="store_true")
    parser.add_argument("--stream-heartbeat-seconds", type=float)
    args = parser.parse_args(argv)
    app = create_proxy_app(
        target_base_url=args.target_base_url,
        trace_path=args.trace_path,
        normalize_message_content=args.normalize_message_content,
        normalize_system_messages=args.normalize_system_messages,
        stream_heartbeat_seconds=args.stream_heartbeat_seconds,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _stop_processes(processes: list[ManagedProcess]) -> list[dict[str, object]]:
    cleanup = []
    for process in reversed(processes):
        try:
            cleanup.append(process.stop())
        except Exception as exc:
            cleanup.append(
                {
                    "name": getattr(process, "name", "unknown"),
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
    cleanup.reverse()
    return cleanup


def _exited_process_failure(phase: str, process: ManagedProcess) -> dict[str, Any] | None:
    returncode = process.process.poll()
    if returncode is None:
        return None
    return {
        "phase": phase,
        "returncode": returncode,
        "log_path": str(process.log_path),
        "command": process.command,
    }


def _cleanup_failures(cleanup: list[dict[str, object]]) -> list[dict[str, Any]]:
    failures = []
    for entry in cleanup:
        error = entry.get("error")
        if isinstance(error, dict):
            failures.append(
                {
                    "phase": "cleanup",
                    "process": entry.get("name", "unknown"),
                    "error": error,
                }
            )
    return failures


def _engine_cwd(engine: EngineConfig) -> Path:
    return engine.cwd or Path.cwd()


def _command_for_cwd(command: list[str], *, cwd: Path) -> list[str]:
    if not command or cwd == Path.cwd():
        return command
    executable = Path(command[0])
    if executable.is_absolute() or executable.parent == Path("."):
        return command
    return [str((Path.cwd() / executable).absolute()), *command[1:]]
