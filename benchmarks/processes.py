from __future__ import annotations

import os
import signal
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
    process_group: bool = False

    def stop(self, timeout: float = 15) -> dict[str, object]:
        forced = False
        if self.process.poll() is None:
            if not self._signal_process_group(signal.SIGTERM):
                self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                forced = True
                if not self._signal_process_group(signal.SIGKILL):
                    self.process.kill()
                self.process.wait(timeout=timeout)
        return {
            "name": self.name,
            "returncode": self.process.returncode,
            "forced": forced,
            "log_path": str(self.log_path),
        }

    def _signal_process_group(self, sig: int) -> bool:
        if not self.process_group or os.name != "posix":
            return False
        try:
            os.killpg(os.getpgid(self.process.pid), sig)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return True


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
    popen_kwargs: dict[str, object] = {}
    process_group = False
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
        process_group = True
    elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(env),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            **popen_kwargs,
        )
    except Exception:
        log_file.close()
        raise
    log_file.close()
    return ManagedProcess(
        name=name,
        command=command,
        process=process,
        log_path=log_path,
        process_group=process_group,
    )


def wait_for_http(url: str, timeout_seconds: int) -> dict[str, object]:
    started = time.monotonic()
    last_error = ""
    last_response_body = ""
    last_status_code = None
    while time.monotonic() - started < timeout_seconds:
        try:
            response = httpx.get(url, timeout=2)
            last_status_code = response.status_code
            if response.is_success:
                return {
                    "ok": True,
                    "url": url,
                    "status_code": response.status_code,
                    "elapsed_seconds": time.monotonic() - started,
                }
            last_response_body = response.text[:500]
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1)
    return {
        "ok": False,
        "url": url,
        "status_code": last_status_code,
        "elapsed_seconds": time.monotonic() - started,
        "error": last_error,
        "response_body": last_response_body,
    }
