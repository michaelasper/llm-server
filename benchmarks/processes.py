from __future__ import annotations

import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import httpx


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def tail_text(text: str, lines: int = 80) -> str:
    return "\n".join(text.splitlines()[-lines:])


@dataclass
class ManagedProcess:
    name: str
    command: list[str]
    process: subprocess.Popen[str]
    log_path: Path

    def stop(self, timeout: float = 15) -> dict[str, object]:
        forced = False
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                forced = True
                self.process.kill()
                self.process.wait(timeout=timeout)
        return {
            "name": self.name,
            "returncode": self.process.returncode,
            "forced": forced,
            "log_path": str(self.log_path),
        }


def start_process(
    *,
    name: str,
    command: list[str],
    log_path: Path,
    cwd: Path,
    env: Mapping[str, str],
) -> ManagedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w")
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(env),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except Exception:
        log_file.close()
        raise
    log_file.close()
    return ManagedProcess(name=name, command=command, process=process, log_path=log_path)


def wait_for_http(url: str, timeout_seconds: int) -> dict[str, object]:
    started = time.monotonic()
    last_error = ""
    while time.monotonic() - started < timeout_seconds:
        try:
            response = httpx.get(url, timeout=2)
            if response.status_code < 500:
                return {
                    "ok": True,
                    "url": url,
                    "status_code": response.status_code,
                    "elapsed_seconds": time.monotonic() - started,
                }
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1)
    return {
        "ok": False,
        "url": url,
        "status_code": None,
        "elapsed_seconds": time.monotonic() - started,
        "error": last_error,
    }
