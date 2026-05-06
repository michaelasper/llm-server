from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_tcp_port_open(host: str, port: int, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def tail_text(text: str, lines: int = 80) -> str:
    return "\n".join(text.splitlines()[-lines:])


@dataclass
class ManagedProcess:
    name: str
    command: list[str]
    process: subprocess.Popen[str]
    log_path: Path
    process_group: bool = False
    process_group_id: int | None = None

    def stop(self, timeout: float = 15) -> dict[str, object]:
        forced = False
        process_group_id = self.process_group_id or self._process_group_id()
        if self.process.poll() is None:
            if not self._signal_process_group(signal.SIGTERM, process_group_id):
                self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                forced = True
                if not self._signal_process_group(signal.SIGKILL, process_group_id):
                    self.process.kill()
                self.process.wait(timeout=timeout)
        group_still_running = self._process_group_exists(
            process_group_id
        ) and not self._wait_for_process_group_exit(process_group_id, timeout)
        if group_still_running:
            forced = True
            self._signal_process_group(signal.SIGKILL, process_group_id)
            self._wait_for_process_group_exit(process_group_id, timeout)
        return {
            "name": self.name,
            "returncode": self.process.returncode,
            "forced": forced,
            "log_path": str(self.log_path),
        }

    def _process_group_id(self) -> int | None:
        if not self.process_group or os.name != "posix":
            return None
        try:
            return os.getpgid(self.process.pid)
        except ProcessLookupError:
            return None
        except OSError:
            return None

    def _signal_process_group(self, sig: int, process_group_id: int | None) -> bool:
        if process_group_id is None or os.name != "posix":
            return False
        try:
            os.killpg(process_group_id, sig)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return True

    def _process_group_exists(self, process_group_id: int | None) -> bool:
        if process_group_id is None or os.name != "posix":
            return False
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return False
        return True

    def _wait_for_process_group_exit(
        self,
        process_group_id: int | None,
        timeout: float,
    ) -> bool:
        cleanup_deadline = time.monotonic() + timeout
        while time.monotonic() < cleanup_deadline:
            if not self._process_group_exists(process_group_id):
                return True
            time.sleep(0.05)
        return not self._process_group_exists(process_group_id)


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
    process_group_id = None
    if process_group:
        try:
            process_group_id = os.getpgid(process.pid)
        except OSError:
            process_group_id = None
    return ManagedProcess(
        name=name,
        command=command,
        process=process,
        log_path=log_path,
        process_group=process_group,
        process_group_id=process_group_id,
    )


def wait_for_http(
    url: str,
    timeout_seconds: int,
    *,
    stop_when: Callable[[], bool] | None = None,
) -> dict[str, object]:
    started = time.monotonic()
    last_error = ""
    last_response_body = ""
    last_status_code = None
    while time.monotonic() - started < timeout_seconds:
        if stop_when is not None and stop_when():
            return {
                "ok": False,
                "url": url,
                "status_code": last_status_code,
                "elapsed_seconds": time.monotonic() - started,
                "error": last_error,
                "response_body": last_response_body,
                "stopped": True,
            }
        try:
            response = httpx.get(url, timeout=2)
            last_status_code = response.status_code
            if response.is_success:
                if stop_when is not None and stop_when():
                    return {
                        "ok": False,
                        "url": url,
                        "status_code": last_status_code,
                        "elapsed_seconds": time.monotonic() - started,
                        "error": last_error,
                        "response_body": last_response_body,
                        "stopped": True,
                    }
                return {
                    "ok": True,
                    "url": url,
                    "status_code": response.status_code,
                    "elapsed_seconds": time.monotonic() - started,
                }
            last_response_body = response.text[:500]
        except Exception as exc:
            last_error = repr(exc)
        if stop_when is not None and stop_when():
            return {
                "ok": False,
                "url": url,
                "status_code": last_status_code,
                "elapsed_seconds": time.monotonic() - started,
                "error": last_error,
                "response_body": last_response_body,
                "stopped": True,
            }
        time.sleep(1)
    return {
        "ok": False,
        "url": url,
        "status_code": last_status_code,
        "elapsed_seconds": time.monotonic() - started,
        "error": last_error,
        "response_body": last_response_body,
        "stopped": False,
    }


def sample_process_resource_metrics(processes: list[ManagedProcess], phase: str) -> list[dict[str, Any]]:
    return [_sample_process_resource_metric(process, phase) for process in processes]


def _sample_process_resource_metric(process: ManagedProcess, phase: str) -> dict[str, Any]:
    pid = getattr(process.process, "pid", None)
    if not isinstance(pid, int):
        return {
            "phase": phase,
            "process": process.name,
            "ok": False,
            "error": "process pid unavailable",
        }

    rss_kb, scope, error = _rss_kb_for_process(process, pid)
    metric: dict[str, Any] = {
        "phase": phase,
        "process": process.name,
        "pid": pid,
        "ok": rss_kb is not None,
    }
    process_group_id = getattr(process, "process_group_id", None)
    if process_group_id is not None:
        metric["process_group_id"] = process_group_id
    if scope:
        metric["scope"] = scope
    if rss_kb is not None:
        rss_bytes = rss_kb * 1024
        metric["rss_bytes"] = rss_bytes
        metric["rss_mb"] = round(rss_bytes / 1024 / 1024, 3)
    system_memory_mb = _physical_memory_mb()
    if system_memory_mb is not None:
        metric["system_memory_mb"] = system_memory_mb
    if error:
        metric["error"] = error
    return metric


def _rss_kb_for_process(process: ManagedProcess, pid: int) -> tuple[int | None, str | None, str | None]:
    if os.name != "posix":
        return None, None, "rss sampling requires a posix ps command"

    process_group_id = getattr(process, "process_group_id", None)
    if process_group_id is not None:
        group_rss, group_error = _rss_kb_from_ps(["ps", "-o", "rss=", "-g", str(process_group_id)])
        if group_rss is not None:
            return group_rss, "process_group", None
    else:
        group_error = None

    pid_rss, pid_error = _rss_kb_from_ps(["ps", "-o", "rss=", "-p", str(pid)])
    if pid_rss is not None:
        return pid_rss, "process", None
    return None, None, pid_error or group_error or "rss unavailable"


def _rss_kb_from_ps(command: list[str]) -> tuple[int | None, str | None]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=2)
    except Exception as exc:
        return None, repr(exc)
    if completed.returncode != 0:
        return None, completed.stderr.strip() or f"ps exited {completed.returncode}"
    values = []
    for line in completed.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            values.append(int(stripped))
        except ValueError:
            return None, f"invalid ps rss value: {stripped}"
    if not values:
        return None, "ps returned no rss rows"
    return sum(values), None


def _physical_memory_mb() -> float | None:
    if not hasattr(os, "sysconf"):
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return None
    if not isinstance(pages, int) or not isinstance(page_size, int) or pages <= 0 or page_size <= 0:
        return None
    return round((pages * page_size) / 1024 / 1024, 3)
