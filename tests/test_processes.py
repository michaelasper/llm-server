import subprocess
import sys
from pathlib import Path

from benchmarks.processes import ManagedProcess, find_free_port, tail_text


def test_find_free_port_returns_bindable_port():
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 0


def test_tail_text_limits_lines():
    text = "\n".join(f"line-{i}" for i in range(10))
    assert tail_text(text, 3) == "line-7\nline-8\nline-9"


def test_managed_process_stops_running_process(tmp_path: Path):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    managed = ManagedProcess(name="sleep", command=[sys.executable], process=process, log_path=tmp_path / "sleep.log")

    result = managed.stop(timeout=1)

    assert result["forced"] is False
    assert process.poll() is not None
