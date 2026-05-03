import json
from pathlib import Path

import yaml

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_config import build_provider_config, patch_omp_config
from benchmarks.omp_runner import parse_omp_json_output, run_omp_task


def test_build_provider_config_contains_openai_completion_provider():
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", "gguf/repo", "file.gguf", Path("file.gguf"), 8192)

    provider = build_provider_config(engine, model, "http://127.0.0.1:8211/v1")

    assert provider["baseUrl"] == "http://127.0.0.1:8211/v1"
    assert provider["api"] == "openai-completions"
    assert provider["models"][0]["id"] == "qwen3.5-4b"


def test_parse_omp_json_output_counts_tool_events():
    output = json.dumps(
        {
            "messages": [
                {"type": "tool_use", "name": "read"},
                {"type": "tool_use", "name": "bash"},
                {"type": "final", "content": "done"},
            ]
        }
    )

    parsed = parse_omp_json_output(output)

    assert parsed["tool_execution_count"] == 2
    assert parsed["tool_names"] == ["read", "bash"]
    assert parsed["final_text"] == "done"


def test_patch_omp_config_preserves_existing_settings_and_writes_backup_and_diff(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    config_path.write_text(
        yaml.safe_dump(
            {
                "theme": "existing",
                "providers": {"openai": {"api": "openai-chat", "baseUrl": "https://api.openai.com/v1"}},
                "enabledModels": ["openai/gpt-4.1"],
                "modelProviderOrder": ["openai"],
            },
            sort_keys=False,
        )
    )
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", "gguf/repo", "file.gguf", Path("file.gguf"), 8192)

    result = patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    patched = yaml.safe_load(config_path.read_text())
    assert patched["theme"] == "existing"
    assert patched["providers"]["openai"]["api"] == "openai-chat"
    assert patched["providers"]["bench-bench-engine"]["baseUrl"] == "http://127.0.0.1:8211/v1"
    assert "openai/gpt-4.1" in patched["enabledModels"]
    assert "bench-bench-engine/qwen3.5-4b" in patched["enabledModels"]
    assert patched["modelProviderOrder"] == ["openai", "bench-bench-engine"]
    assert Path(result["backup_path"]).read_text() == yaml.safe_dump(
        {
            "theme": "existing",
            "providers": {"openai": {"api": "openai-chat", "baseUrl": "https://api.openai.com/v1"}},
            "enabledModels": ["openai/gpt-4.1"],
            "modelProviderOrder": ["openai"],
        },
        sort_keys=False,
    )
    assert "+  bench-bench-engine:" in Path(result["diff_path"]).read_text()


def test_parse_omp_json_output_handles_plain_text():
    parsed = parse_omp_json_output("plain answer")

    assert parsed["json_ok"] is False
    assert parsed["tool_execution_count"] == 0
    assert parsed["tool_names"] == []
    assert parsed["final_text"] == "plain answer"


def test_run_omp_task_uses_isolated_subprocess_arguments(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", "gguf/repo", "file.gguf", Path("file.gguf"), 8192)
    calls = []

    class Completed:
        returncode = 0
        stdout = json.dumps({"messages": [{"type": "final", "content": "delta-42"}]})
        stderr = ""

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setattr("benchmarks.omp_runner.subprocess.run", fake_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
    )

    command, kwargs = calls[0]
    assert command[:3] == ["omp", "-p", "--mode=json"]
    assert "--session-dir" in command
    assert "bench-bench-engine/qwen3.5-4b" in command
    assert kwargs["cwd"] == tmp_path / "workspaces" / "bench-engine-qwen3.5-4b" / "read_value"
    assert kwargs["timeout"] == 30
    assert result["ok"] is True
