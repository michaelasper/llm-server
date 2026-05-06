import json
from pathlib import Path

from benchmarks import launch_detached


class DummyProcess:
    pid = 12345


def test_launch_detached_writes_log_and_pid_record(monkeypatch, tmp_path: Path):
    popen_calls = []

    def fake_popen(*args, **kwargs):
        popen_calls.append((args, kwargs))
        return DummyProcess()

    monkeypatch.setattr(launch_detached.subprocess, "Popen", fake_popen)

    record = launch_detached.launch_detached(
        name="mlx overnight stack",
        command=["python", "-m", "benchmarks.run_experiments"],
        log_root=tmp_path,
    )

    assert record["pid"] == 12345
    assert record["log_path"].endswith(".log")
    assert record["pid_path"].endswith(".pid.json")
    assert Path(record["log_path"]).is_file()
    assert json.loads(Path(record["pid_path"]).read_text())["command"] == [
        "python",
        "-m",
        "benchmarks.run_experiments",
    ]
    assert popen_calls[0][1]["stdin"] == launch_detached.subprocess.DEVNULL
    assert popen_calls[0][1]["stderr"] == launch_detached.subprocess.STDOUT
    assert popen_calls[0][1]["start_new_session"] is True


def test_main_strips_separator_before_command(monkeypatch, tmp_path: Path):
    launched = {}

    def fake_launch_detached(*, name, command, log_root):
        launched.update(name=name, command=command, log_root=log_root)
        return {"name": name, "pid": 123, "log_path": "out.log", "pid_path": "out.pid.json"}

    monkeypatch.setattr(launch_detached, "launch_detached", fake_launch_detached)

    exit_code = launch_detached.main(
        ["--name", "overnight", "--log-root", str(tmp_path), "--", "python", "-m", "benchmarks.run_experiments"]
    )

    assert exit_code == 0
    assert launched == {
        "name": "overnight",
        "command": ["python", "-m", "benchmarks.run_experiments"],
        "log_root": tmp_path,
    }
