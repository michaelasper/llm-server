from types import SimpleNamespace

from benchmarks.omlx_setup import prepare_omlx_settings
import json


def test_prepare_omlx_settings_writes_model_settings_for_each_base_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = [
        SimpleNamespace(
            command=["omlx", "serve", "--base-path", ".cache/engines/omlx-a"],
            served_model="Qwen3.5-4B-MLX-4bit",
            model=SimpleNamespace(context_window=8192),
        ),
        SimpleNamespace(
            command=["omlx", "serve", "--base-path", ".cache/engines/omlx-a"],
            served_model="Qwen3.5-4B-MLX-4bit",
            model=SimpleNamespace(context_window=135168),
        ),
        SimpleNamespace(
            command=["omlx", "serve", "--base-path", ".cache/engines/omlx-b"],
            served_model="Qwen3.6-35B-A3B-4bit",
            model=SimpleNamespace(context_window=200000),
        ),
    ]

    written = prepare_omlx_settings(runs)

    assert written == [
        tmp_path / ".cache/engines/omlx-a/model_settings.json",
        tmp_path / ".cache/engines/omlx-b/model_settings.json",
    ]
    first = json.loads(written[0].read_text())
    second = json.loads(written[1].read_text())

    assert first["models"]["Qwen3.5-4B-MLX-4bit"]["max_context_window"] == 135168
    assert first["models"]["Qwen3.5-4B-MLX-4bit"]["enable_thinking"] is False
    assert first["models"]["Qwen3.5-4B-MLX-4bit"]["preserve_thinking"] is True
    assert second["models"]["Qwen3.6-35B-A3B-4bit"]["max_context_window"] == 200000
