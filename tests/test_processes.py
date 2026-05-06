import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from benchmarks.processes import (
    ManagedProcess,
    find_free_port,
    sample_process_resource_metrics,
    start_process,
    tail_text,
    wait_for_http,
)


def test_find_free_port_returns_bindable_port():
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 0


def test_tail_text_limits_lines():
    text = "\n".join(f"line-{i}" for i in range(10))
    assert tail_text(text, 3) == "line-7\nline-8\nline-9"


def test_sample_process_resource_metrics_includes_system_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    class FakeProcess:
        pid = 12345

    managed = ManagedProcess(
        name="engine",
        command=["engine"],
        process=FakeProcess(),
        log_path=tmp_path / "engine.log",
    )
    monkeypatch.setattr("benchmarks.processes._rss_kb_for_process", lambda process, pid: (1024, "process", None))
    monkeypatch.setattr("benchmarks.processes._physical_memory_mb", lambda: 64_000.0)

    metrics = sample_process_resource_metrics([managed], "api_probes")

    assert metrics[0]["rss_mb"] == 1.0
    assert metrics[0]["system_memory_mb"] == 64_000.0


def test_managed_process_stops_running_process(tmp_path: Path):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    managed = ManagedProcess(
        name="sleep",
        command=[sys.executable],
        process=process,
        log_path=tmp_path / "sleep.log",
    )

    result = managed.stop(timeout=1)

    assert result["forced"] is False
    assert process.poll() is not None


def test_managed_process_stops_child_process_group(tmp_path: Path):
    child_pid_path = tmp_path / "child.pid"
    child_ready_path = tmp_path / "child.ready"
    child_terminated_path = tmp_path / "child.terminated"
    child_code = """
import os
import pathlib
import signal
import sys
import time

child_pid_path = pathlib.Path(sys.argv[1])
child_ready_path = pathlib.Path(sys.argv[2])
child_terminated_path = pathlib.Path(sys.argv[3])

def handle_sigterm(signum, frame):
    child_terminated_path.write_text("terminated")
    raise SystemExit(0)

signal.signal(signal.SIGTERM, handle_sigterm)
child_pid_path.write_text(str(os.getpid()))
child_ready_path.write_text("ready")
time.sleep(30)
"""
    parent_code = """
import subprocess
import sys
import time

subprocess.Popen([
    sys.executable,
    "-c",
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
])
time.sleep(30)
"""
    managed = start_process(
        name="parent",
        command=[
            sys.executable,
            "-c",
            parent_code,
            child_code,
            str(child_pid_path),
            str(child_ready_path),
            str(child_terminated_path),
        ],
        log_path=tmp_path / "parent.log",
        cwd=tmp_path,
        env=os.environ,
    )
    child_pid = None
    try:
        _wait_until(lambda: child_ready_path.exists())
        child_pid = int(child_pid_path.read_text())

        result = managed.stop(timeout=2)

        assert result["forced"] is False
        assert managed.process.poll() is not None
        _wait_until(lambda: child_terminated_path.exists())
    finally:
        if (
            child_pid is not None
            and not child_terminated_path.exists()
            and _pid_is_running(child_pid)
        ):
            os.kill(child_pid, 9)


def test_managed_process_kills_child_group_members_that_ignore_sigterm(
    tmp_path: Path,
):
    child_pid_path = tmp_path / "child.pid"
    child_ready_path = tmp_path / "child.ready"
    child_code = """
import os
import pathlib
import signal
import sys
import time

child_pid_path = pathlib.Path(sys.argv[1])
child_ready_path = pathlib.Path(sys.argv[2])

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child_pid_path.write_text(str(os.getpid()))
child_ready_path.write_text("ready")
time.sleep(30)
"""
    parent_code = """
import subprocess
import sys

subprocess.Popen([
    sys.executable,
    "-c",
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
])
"""
    managed = start_process(
        name="parent",
        command=[
            sys.executable,
            "-c",
            parent_code,
            child_code,
            str(child_pid_path),
            str(child_ready_path),
        ],
        log_path=tmp_path / "parent.log",
        cwd=tmp_path,
        env=os.environ,
    )
    child_pid = None
    try:
        _wait_until(lambda: child_ready_path.exists())
        child_pid = int(child_pid_path.read_text())

        result = managed.stop(timeout=1)

        assert result["forced"] is True
        _wait_until(lambda: not _pid_is_running(child_pid))
    finally:
        if child_pid is not None and _pid_is_running(child_pid):
            os.kill(child_pid, 9)


def test_wait_for_http_returns_ready_for_200(monkeypatch: pytest.MonkeyPatch):
    def get(url: str, timeout: int) -> httpx.Response:
        return httpx.Response(200, text="ready")

    monkeypatch.setattr("benchmarks.processes.httpx.get", get)

    result = wait_for_http("http://example.test/health", timeout_seconds=1)

    assert result["ok"] is True
    assert result["url"] == "http://example.test/health"
    assert result["status_code"] == 200


def test_wait_for_http_stops_when_callback_requests(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []

    def get(url: str, timeout: int) -> httpx.Response:
        calls.append((url, timeout))
        raise httpx.ConnectError("not ready")

    monkeypatch.setattr("benchmarks.processes.httpx.get", get)
    monkeypatch.setattr(
        "benchmarks.processes.time.sleep",
        lambda seconds: (_ for _ in ()).throw(AssertionError("sleep should not run after stop")),
    )

    result = wait_for_http(
        "http://example.test/health",
        timeout_seconds=300,
        stop_when=lambda: bool(calls),
    )

    assert result["ok"] is False
    assert result["stopped"] is True
    assert calls == [("http://example.test/health", 2)]


def test_wait_for_http_checks_stop_callback_before_accepting_success(
    monkeypatch: pytest.MonkeyPatch,
):
    stop_values = iter([False, True])

    def get(url: str, timeout: int) -> httpx.Response:
        return httpx.Response(200, text="ready")

    monkeypatch.setattr("benchmarks.processes.httpx.get", get)

    result = wait_for_http(
        "http://example.test/health",
        timeout_seconds=300,
        stop_when=lambda: next(stop_values),
    )

    assert result["ok"] is False
    assert result["stopped"] is True
    assert result["status_code"] == 200


@pytest.mark.parametrize("status_code", [401, 404])
def test_wait_for_http_treats_non_2xx_as_not_ready(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
):
    calls = []
    monotonic_values = iter([0.0, 0.0, 2.0, 2.0])

    def get(url: str, timeout: int) -> httpx.Response:
        calls.append((url, timeout))
        return httpx.Response(status_code, text="not ready yet")

    monkeypatch.setattr("benchmarks.processes.httpx.get", get)
    monkeypatch.setattr(
        "benchmarks.processes.time.monotonic",
        lambda: next(monotonic_values),
    )
    monkeypatch.setattr("benchmarks.processes.time.sleep", lambda seconds: None)

    result = wait_for_http("http://example.test/health", timeout_seconds=1)

    assert calls == [("http://example.test/health", 2)]
    assert result["ok"] is False
    assert result["status_code"] == status_code
    assert result["response_body"] == "not ready yet"


def _wait_until(predicate, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition was not met before timeout")


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
