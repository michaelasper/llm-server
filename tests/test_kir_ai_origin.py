import subprocess
from pathlib import Path

import pytest

from benchmarks import kir_ai_origin
from benchmarks.kir_ai_origin import ExportedOrigin, cargo_cache_environment, materialize_origin_main


class CapturedExec(Exception):
    def __init__(self, executable: str, command: list[str]) -> None:
        super().__init__("captured execvp")
        self.executable = executable
        self.command = command


def test_materialize_origin_main_exports_committed_origin_ref_not_dirty_checkout(tmp_path: Path):
    source_repo = tmp_path / "source"
    source_repo.mkdir()
    _git(source_repo, "init")
    _git(source_repo, "config", "user.email", "bench@example.test")
    _git(source_repo, "config", "user.name", "Bench Test")
    (source_repo / "README.md").write_text("origin-main\n")
    _git(source_repo, "add", "README.md")
    _git(source_repo, "commit", "-m", "initial")
    _git(source_repo, "branch", "-M", "main")
    _git(source_repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    origin_commit = _git(source_repo, "rev-parse", "origin/main").strip()

    (source_repo / "README.md").write_text("dirty local checkout\n")

    exported = materialize_origin_main(
        source_repo=source_repo,
        workspace=tmp_path / "export",
        revision="origin/main",
    )

    assert exported.commit == origin_commit
    assert exported.workspace == tmp_path / "export"
    assert (exported.workspace / "README.md").read_text() == "origin-main\n"
    assert exported.marker["source_repo"] == str(source_repo.resolve())
    assert exported.marker["revision"] == "origin/main"
    assert exported.marker["commit"] == origin_commit


def test_materialize_origin_main_replaces_stale_export_when_commit_changes(tmp_path: Path):
    source_repo = tmp_path / "source"
    source_repo.mkdir()
    _git(source_repo, "init")
    _git(source_repo, "config", "user.email", "bench@example.test")
    _git(source_repo, "config", "user.name", "Bench Test")
    (source_repo / "README.md").write_text("first\n")
    _git(source_repo, "add", "README.md")
    _git(source_repo, "commit", "-m", "first")
    _git(source_repo, "branch", "-M", "main")
    _git(source_repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    workspace = tmp_path / "export"
    materialize_origin_main(source_repo=source_repo, workspace=workspace, revision="origin/main")

    (workspace / "stale.txt").write_text("stale")
    (source_repo / "README.md").write_text("second\n")
    _git(source_repo, "add", "README.md")
    _git(source_repo, "commit", "-m", "second")
    _git(source_repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    exported = materialize_origin_main(source_repo=source_repo, workspace=workspace, revision="origin/main")

    assert (workspace / "README.md").read_text() == "second\n"
    assert not (workspace / "stale.txt").exists()
    assert exported.commit == _git(source_repo, "rev-parse", "origin/main").strip()


def test_cargo_cache_environment_reuses_host_rust_caches_from_source_layout(tmp_path: Path):
    home = tmp_path / "home"
    source_repo = home / "source" / "kir-ai"
    source_repo.mkdir(parents=True)
    (home / ".cargo").mkdir()
    (home / ".rustup").mkdir()

    env = cargo_cache_environment(source_repo=source_repo, env={"HOME": "/isolated/home"})

    assert env["HOME"] == "/isolated/home"
    assert env["CARGO_HOME"] == str(home / ".cargo")
    assert env["RUSTUP_HOME"] == str(home / ".rustup")


def test_cargo_cache_environment_preserves_explicit_cargo_home(tmp_path: Path):
    home = tmp_path / "home"
    source_repo = home / "source" / "kir-ai"
    source_repo.mkdir(parents=True)
    (home / ".cargo").mkdir()
    (home / ".rustup").mkdir()

    env = cargo_cache_environment(
        source_repo=source_repo,
        env={"CARGO_HOME": "/custom/cargo", "RUSTUP_HOME": "/custom/rustup"},
    )

    assert env["CARGO_HOME"] == "/custom/cargo"
    assert env["RUSTUP_HOME"] == "/custom/rustup"


def test_serve_forwards_explicit_deterministic_backend_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_repo = tmp_path / "source" / "kir-ai"
    workspace = tmp_path / "export"
    source_repo.mkdir(parents=True)
    workspace.mkdir()
    exported = ExportedOrigin(
        source_repo=source_repo,
        workspace=workspace,
        revision="origin/main",
        commit="abc123",
        marker={},
    )

    monkeypatch.setattr(kir_ai_origin, "materialize_origin_main", lambda **_: exported)
    monkeypatch.setattr(kir_ai_origin, "cargo_cache_environment", lambda **_: {})
    monkeypatch.setattr(kir_ai_origin.shutil, "which", lambda _: "cargo")
    monkeypatch.setattr(kir_ai_origin.os, "chdir", lambda _: None)

    def capture_execvp(executable: str, command: list[str]) -> None:
        raise CapturedExec(executable, command)

    monkeypatch.setattr(kir_ai_origin.os, "execvp", capture_execvp)

    with pytest.raises(CapturedExec) as captured:
        kir_ai_origin.main(
            [
                "serve",
                "--source-repo",
                str(source_repo),
                "--workspace",
                str(workspace),
                "--revision",
                "origin/main",
                "--addr",
                "127.0.0.1:8021",
                "--deterministic-test-backend",
            ]
        )

    assert captured.value.executable == "cargo"
    assert "--deterministic-test-backend" in captured.value.command
    assert captured.value.command[-1] == "--deterministic-test-backend"


def test_serve_starts_mlx_sidecar_and_forwards_inference_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source_repo = tmp_path / "source" / "kir-ai"
    workspace = tmp_path / "export"
    snapshot = (
        tmp_path
        / "hf"
        / "hub"
        / "models--mlx-community--Qwen3.5-4B-MLX-4bit"
        / "snapshots"
        / "abc123"
    )
    ref = snapshot.parent.parent / "refs" / "main"
    source_repo.mkdir(parents=True)
    workspace.mkdir()
    snapshot.mkdir(parents=True)
    ref.parent.mkdir()
    ref.write_text("abc123", encoding="utf-8")
    exported = ExportedOrigin(
        source_repo=source_repo,
        workspace=workspace,
        revision="origin/main",
        commit="abc123",
        marker={},
    )
    sidecar_commands: list[list[str]] = []
    run_calls: list[tuple[list[str], Path, object]] = []

    class FakeProcess:
        def __init__(self, command: list[str]) -> None:
            self.command = command

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: int | None = None) -> int:
            return 0

    monkeypatch.setattr(kir_ai_origin, "materialize_origin_main", lambda **_: exported)
    monkeypatch.setattr(kir_ai_origin.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        kir_ai_origin,
        "cargo_cache_environment",
        lambda **_: {"HF_HUB_CACHE": str(tmp_path / "hf" / "hub")},
    )
    monkeypatch.setattr(kir_ai_origin, "_find_free_port", lambda _: 19001)
    monkeypatch.setattr(
        kir_ai_origin,
        "_wait_for_http",
        lambda *_, **__: {"ok": True, "status_code": 200},
    )

    def fake_popen(command: list[str], **_: object) -> FakeProcess:
        sidecar_commands.append(command)
        return FakeProcess(command)

    def fake_run_with_sidecar(**kwargs: object) -> int:
        run_calls.append((kwargs["command"], kwargs["workspace"], kwargs["sidecar"]))
        return 0

    monkeypatch.setattr(kir_ai_origin.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(kir_ai_origin, "_run_kir_with_sidecar", fake_run_with_sidecar)

    result = kir_ai_origin.main(
        [
            "serve",
            "--source-repo",
            str(source_repo),
            "--workspace",
            str(workspace),
            "--revision",
            "origin/main",
            "--addr",
            "127.0.0.1:8021",
            "--model-id",
            "local-qwen35-4b",
            "--hf-snapshot",
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            "--loader",
            "mlx",
            "--family",
            "qwen",
            "--start-mlx-server",
        ]
    )

    assert result == 0
    assert sidecar_commands == [
        [
            "mlx_lm.server",
            "--model",
            str(snapshot),
            "--host",
            "127.0.0.1",
            "--port",
            "19001",
            "--chat-template-args",
            '{"enable_thinking":false}',
            "--max-tokens",
            "256",
        ]
    ]
    assert len(run_calls) == 1
    command, command_workspace, sidecar = run_calls[0]
    assert command_workspace == workspace
    assert sidecar.command == sidecar_commands[0]
    assert "--deterministic-test-backend" not in command
    assert command[command.index("--snapshot") + 1] == str(snapshot)
    assert command[command.index("--model-id") + 1] == "local-qwen35-4b"
    assert command[command.index("--loader") + 1] == "mlx"
    assert command[command.index("--family") + 1] == "qwen"
    assert command[command.index("--mlx-endpoint") + 1] == "http://127.0.0.1:19001/v1"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True)
