from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.omp_tool_loop import (
    DEFAULT_TOOL_LOOP_REPEAT_THRESHOLD,
    OmpToolLoopError,
    _detect_tool_loop,
    _load_json_events,
)


PROCESS_TERMINATION_GRACE_SECONDS = 2.0


@dataclass(frozen=True)
class _OmpSubprocessResult:
    returncode: int | None
    stdout: str
    stderr: str
    error: BaseException | None = None


def _run_omp_subprocess(
    command: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    tool_loop_threshold: int = DEFAULT_TOOL_LOOP_REPEAT_THRESHOLD,
) -> _OmpSubprocessResult:
    stdout_queue: queue.Queue[str] = queue.Queue()
    stderr_queue: queue.Queue[str] = queue.Queue()
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            bufsize=1,
        )
    except OSError as exc:
        return _OmpSubprocessResult(returncode=None, stdout="", stderr=str(exc), error=exc)

    stdout_thread = threading.Thread(target=_read_stream, args=(process.stdout, stdout_queue), daemon=True)
    stderr_thread = threading.Thread(target=_read_stream, args=(process.stderr, stderr_queue), daemon=True)
    stdout_thread.start()
    stderr_thread.start()

    deadline = time.monotonic() + float(timeout_seconds)
    while process.poll() is None:
        stdout_changed = _drain_queue(stdout_queue, stdout_chunks)
        _drain_queue(stderr_queue, stderr_chunks)
        if stdout_changed:
            tool_loop = _detect_tool_loop(_load_json_events("".join(stdout_chunks)), repeat_threshold=tool_loop_threshold)
            if tool_loop:
                error = OmpToolLoopError(tool_loop)
                _terminate_process_tree(process)
                _join_reader_threads(stdout_thread, stderr_thread)
                _drain_queue(stdout_queue, stdout_chunks)
                _drain_queue(stderr_queue, stderr_chunks)
                return _OmpSubprocessResult(
                    returncode=process.returncode,
                    stdout="".join(stdout_chunks),
                    stderr="".join(stderr_chunks),
                    error=error,
                )
        if time.monotonic() >= deadline:
            _terminate_process_tree(process)
            _join_reader_threads(stdout_thread, stderr_thread)
            _drain_queue(stdout_queue, stdout_chunks)
            _drain_queue(stderr_queue, stderr_chunks)
            stdout = "".join(stdout_chunks)
            stderr = "".join(stderr_chunks)
            error = subprocess.TimeoutExpired(command, timeout_seconds, output=stdout, stderr=stderr)
            return _OmpSubprocessResult(
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
                error=error,
            )
        time.sleep(0.05)

    _join_reader_threads(stdout_thread, stderr_thread)
    _drain_queue(stdout_queue, stdout_chunks)
    _drain_queue(stderr_queue, stderr_chunks)
    stdout = "".join(stdout_chunks)
    stderr = "".join(stderr_chunks)
    tool_loop = _detect_tool_loop(_load_json_events(stdout), repeat_threshold=tool_loop_threshold)
    if tool_loop:
        return _OmpSubprocessResult(
            returncode=process.returncode,
            stdout=stdout,
            stderr=stderr,
            error=OmpToolLoopError(tool_loop),
        )
    return _OmpSubprocessResult(returncode=process.returncode, stdout=stdout, stderr=stderr)


def _read_stream(stream: Any, output_queue: queue.Queue[str]) -> None:
    if stream is None:
        return
    try:
        for line in iter(stream.readline, ""):
            if not line:
                break
            output_queue.put(line)
    finally:
        stream.close()


def _drain_queue(output_queue: queue.Queue[str], chunks: list[str]) -> bool:
    changed = False
    while True:
        try:
            chunks.append(output_queue.get_nowait())
            changed = True
        except queue.Empty:
            return changed


def _join_reader_threads(*threads: threading.Thread) -> None:
    for thread in threads:
        thread.join(timeout=PROCESS_TERMINATION_GRACE_SECONDS)


def _terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    _signal_process_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=PROCESS_TERMINATION_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    _signal_process_group(process, signal.SIGKILL)
    try:
        process.wait(timeout=PROCESS_TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _signal_process_group(process: subprocess.Popen[Any], sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except OSError:
        try:
            process.send_signal(sig)
        except OSError:
            return
