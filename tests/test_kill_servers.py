from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.kill_servers import collect_listeners, configured_ports, main, terminate_pids


def test_configured_ports_include_all_benchmark_engine_and_proxy_ports():
    config = load_benchmark_config(Path("configs/engines.yml"))

    assert configured_ports(config) == (
        8011,
        8012,
        8014,
        8016,
        8017,
        8021,
        8111,
        8112,
        8114,
        8116,
        8117,
        8121,
    )


def test_collect_listeners_omits_ports_without_listener_pids():
    found = collect_listeners(
        [8011, 8012, 8111],
        finder=lambda port: {
            8011: (123, 456),
            8012: (),
            8111: (456,),
        }[port],
    )

    assert found == {8011: (123, 456), 8111: (456,)}


def test_main_dry_run_lists_configured_listener_pids_without_killing(
    capsys,
    monkeypatch,
):
    killed = []

    monkeypatch.setattr(
        "benchmarks.kill_servers.find_listener_pids",
        lambda port: (4321,) if port == 8011 else (),
    )
    monkeypatch.setattr(
        "benchmarks.kill_servers.terminate_pids",
        lambda pids, timeout_seconds: killed.append((pids, timeout_seconds)),
    )

    exit_code = main(["--config", "configs/engines.yml", "--dry-run"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "port 8011: 4321" in output
    assert "Dry run" in output
    assert killed == []


def test_main_terminates_unique_listener_pids(capsys, monkeypatch):
    killed = []

    monkeypatch.setattr(
        "benchmarks.kill_servers.find_listener_pids",
        lambda port: {
            8011: (2222,),
            8111: (2222, 3333),
        }.get(port, ()),
    )
    monkeypatch.setattr(
        "benchmarks.kill_servers._pid_still_listening",
        lambda pid: True,
    )
    monkeypatch.setattr(
        "benchmarks.kill_servers.terminate_pids",
        lambda pids, timeout_seconds: killed.append((pids, timeout_seconds))
        or {"terminated": [2222, 3333], "missing": [], "killed": []},
    )

    exit_code = main(["--config", "configs/engines.yml", "--timeout-seconds", "0.25"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert killed == [((2222, 3333), 0.25)]
    assert "Sent SIGTERM to: 2222, 3333" in output


def test_terminate_pids_escalates_remaining_processes(monkeypatch):
    signals = []
    running = {99: True}

    def fake_kill(pid: int, sig: int) -> None:
        signals.append((pid, sig))
        if sig == 9:
            running[pid] = False

    def fake_pid_is_running(pid: int) -> bool:
        return running[pid]

    def fake_pid_still_listening(pid: int) -> bool:
        return running[pid]

    monotonic_values = iter([0.0, 0.0, 1.0, 1.0])
    monkeypatch.setattr("benchmarks.kill_servers.os.kill", fake_kill)
    monkeypatch.setattr("benchmarks.kill_servers._pid_is_running", fake_pid_is_running)
    monkeypatch.setattr("benchmarks.kill_servers._pid_still_listening", fake_pid_still_listening)
    monkeypatch.setattr("benchmarks.kill_servers.time.monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr("benchmarks.kill_servers.time.sleep", lambda seconds: None)

    result = terminate_pids([99], timeout_seconds=0.1)

    assert result == {"terminated": [99], "missing": [], "killed": [99]}
    assert signals == [(99, 15), (99, 9)]


def test_terminate_pids_skips_sigkill_for_recycled_pids(monkeypatch):
    signals = []
    running = {100: True}

    def fake_kill(pid: int, sig: int) -> None:
        signals.append((pid, sig))
        if sig == 9:
            running[pid] = False

    def fake_pid_is_running(pid: int) -> bool:
        return running[pid]

    def fake_pid_still_listening(pid: int) -> bool:
        return False

    monotonic_values = iter([0.0, 0.0, 1.0, 1.0])
    monkeypatch.setattr("benchmarks.kill_servers.os.kill", fake_kill)
    monkeypatch.setattr("benchmarks.kill_servers._pid_is_running", fake_pid_is_running)
    monkeypatch.setattr("benchmarks.kill_servers._pid_still_listening", fake_pid_still_listening)
    monkeypatch.setattr("benchmarks.kill_servers.time.monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr("benchmarks.kill_servers.time.sleep", lambda seconds: None)

    result = terminate_pids([100], timeout_seconds=0.1)

    assert result == {"terminated": [100], "missing": [], "killed": []}
    assert signals == [(100, 15)]
