from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from benchmarks.local_server import (
    _completion_text,
    _default_model_role,
    _ensure_runtime_dirs,
    _json,
    _load_yaml_mapping,
    _pid_exists,
    _process_command,
    _process_group_for_pid,
    _process_record_running,
    _safe_response_json,
    _stop_process_record,
    install_omp_config,
    load_local_server_plan,
    main,
    read_state,
    render_plan,
    status_report,
    stop_server,
    write_state,
)


def test_default_production_plan_uses_vllm_qwen35_200k_profile():
    plan = load_local_server_plan()

    assert plan.preset_name == "qwen35-vllm-200k"
    assert plan.engine.name == "vllm-mlx"
    assert plan.model.name == "qwen3.6-35b-a3b-mlx-4bit"
    assert plan.profile.name == "vllm-qwen35-frontier-200k-4096-control"
    assert plan.served_model == "local-qwen35-vllm-200k"
    assert plan.provider_name == "local-qwen35-vllm"
    assert plan.engine.port == 9011
    assert plan.engine.proxy_port == 9111
    assert "--max-kv-size" in plan.command
    assert "200000" in plan.command
    assert "--prefill-step-size" in plan.command
    assert "4096" in plan.command
    assert "--default-chat-template-kwargs" in plan.command
    assert '{"enable_thinking": false}' in plan.command
    assert plan.omp_context_window == 135168
    assert plan.omp_settings["edit.mode"] == "replace"
    assert plan.omp_settings["astGrep.enabled"] is True
    assert plan.omp_settings["astEdit.enabled"] is True
    assert "edit" in plan.omp_tools
    assert "ast_edit" not in plan.omp_tools


def test_production_plan_uses_shared_hf_cache_and_isolated_engine_home():
    plan = load_local_server_plan()
    root = Path.cwd()

    assert plan.env["HF_HOME"] == str(root / ".cache" / "huggingface")
    assert plan.env["HF_HUB_CACHE"] == str(root / ".cache" / "huggingface" / "hub")
    assert plan.env["HOME"] == str(
        root / ".cache" / "engines" / "production-qwen35-vllm-200k" / "home"
    )
    assert plan.env["XDG_CACHE_HOME"] == str(
        root / ".cache" / "engines" / "production-qwen35-vllm-200k" / "xdg"
    )


def test_render_plan_exposes_omp_default_role_and_switching_metadata():
    plan = load_local_server_plan(preset_name="qwen35-rapid-32k")

    rendered = render_plan(plan)

    assert rendered["preset"] == "qwen35-rapid-32k"
    assert rendered["engine"] == "rapid-mlx"
    assert rendered["provider_name"] == "local-qwen35-rapid"
    assert rendered["omp"]["default_model_role"] == "local-qwen35-rapid/local-qwen35-rapid-32k:low"
    assert rendered["omp"]["context_window"] == 32768
    assert rendered["cache"]["HF_HOME"].endswith("/.cache/huggingface")


def test_status_report_handles_absent_local_server(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmarks.local_server._http_health", lambda url: {"ok": False})
    monkeypatch.setattr("benchmarks.local_server.is_tcp_port_open", lambda host, port: False)
    plan = replace(load_local_server_plan(), state_dir=tmp_path)

    status = status_report(plan)

    assert status["preset"] == "qwen35-vllm-200k"
    assert status["state_present"] is False
    assert status["engine"]["healthy"] is False
    assert status["proxy"]["healthy"] is False


def test_read_state_returns_none_for_missing_file(tmp_path):
    assert read_state(tmp_path / "missing.json") is None


def test_read_state_returns_dict_from_valid_yaml(tmp_path):
    path = tmp_path / "state.yml"
    path.write_text("key: value\nnum: 42\n")
    assert read_state(path) == {"key": "value", "num": 42}


def test_read_state_returns_none_for_non_dict_content(tmp_path):
    path = tmp_path / "state.yml"
    path.write_text("[1, 2, 3]\n")
    assert read_state(path) is None


def test_write_state_creates_parent_dirs_and_writes_sorted_json(tmp_path):
    path = tmp_path / "sub" / "dir" / "state.json"
    write_state(path, {"z": 1, "a": 2})
    data = json.loads(path.read_text())
    assert data == {"a": 2, "z": 1}


def test_write_state_outputs_trailing_newline(tmp_path):
    path = tmp_path / "state.json"
    write_state(path, {"x": 1})
    assert path.read_text().endswith("\n")


def test_completion_text_extracts_content_from_valid_response():
    data = {"choices": [{"message": {"content": "hello world"}}]}
    assert _completion_text(data) == "hello world"


def test_completion_text_returns_empty_for_non_dict():
    assert _completion_text("string") == ""
    assert _completion_text(None) == ""
    assert _completion_text(42) == ""


def test_completion_text_returns_empty_for_bad_choices():
    assert _completion_text({}) == ""
    assert _completion_text({"choices": "bad"}) == ""
    assert _completion_text({"choices": []}) == ""
    assert _completion_text({"choices": [None]}) == ""


def test_completion_text_returns_empty_for_bad_message():
    assert _completion_text({"choices": [{}]}) == ""
    assert _completion_text({"choices": [{"message": "bad"}]}) == ""


def test_completion_text_returns_empty_for_non_string_content():
    assert _completion_text({"choices": [{"message": {"content": 42}}]}) == ""


def test_safe_response_json_parses_valid_json():
    response = MagicMock(spec=httpx.Response)
    response.json.return_value = {"status": "ok"}
    assert _safe_response_json(response) == {"status": "ok"}


def test_safe_response_json_returns_none_on_error():
    response = MagicMock(spec=httpx.Response)
    response.json.side_effect = ValueError("bad json")
    assert _safe_response_json(response) is None


def test_default_model_role_formats_provider_model_thinking():
    plan = load_local_server_plan(preset_name="qwen35-rapid-32k")
    assert _default_model_role(plan) == "local-qwen35-rapid/local-qwen35-rapid-32k:low"


def test_pid_exists_returns_true_for_current_process():
    assert _pid_exists(os.getpid()) is True


def test_pid_exists_returns_false_for_dead_pid(monkeypatch):
    def raise_process_lookup(pid, sig):
        raise ProcessLookupError
    monkeypatch.setattr("os.kill", raise_process_lookup)
    assert _pid_exists(99999) is False


def test_pid_exists_returns_false_on_os_error(monkeypatch):
    def raise_os_error(pid, sig):
        raise OSError("denied")
    monkeypatch.setattr("os.kill", raise_os_error)
    assert _pid_exists(99999) is False


def test_process_record_running_returns_false_for_non_dict():
    assert _process_record_running(None) is False
    assert _process_record_running("string") is False
    assert _process_record_running(42) is False


def test_process_record_running_returns_false_for_missing_pid():
    assert _process_record_running({}) is False


def test_process_record_running_returns_true_for_live_pid():
    assert _process_record_running({"pid": os.getpid()}) is True


def test_process_record_running_returns_false_for_dead_pid(monkeypatch):
    monkeypatch.setattr("benchmarks.local_server._pid_exists", lambda pid: False)
    assert _process_record_running({"pid": 99999}) is False


def test_json_returns_sorted_indented_output():
    result = _json({"z": 1, "a": 2})
    parsed = json.loads(result)
    assert parsed == {"a": 2, "z": 1}
    assert result.index('"a"') < result.index('"z"')


def test_stop_server_with_no_state_file(tmp_path):
    plan = replace(load_local_server_plan(), state_dir=tmp_path)
    result = stop_server(plan)
    assert result["ok"] is True
    assert result["state_present"] is False
    assert result["stopped"] == []


def test_stop_server_with_state_removes_file(tmp_path, monkeypatch):
    write_state(tmp_path / "state.json", {
        "engine": {"pid": 111, "pgid": 111, "name": "e", "expected_markers": []},
        "proxy": {"pid": 222, "pgid": 222, "name": "p", "expected_markers": []},
    })
    monkeypatch.setattr("benchmarks.local_server._pid_exists", lambda pid: False)
    plan = replace(load_local_server_plan(), state_dir=tmp_path)
    result = stop_server(plan)
    assert result["ok"] is True
    assert result["state_present"] is True
    assert not (tmp_path / "state.json").exists()


def test_install_omp_config(monkeypatch):
    monkeypatch.setattr(
        "benchmarks.local_server.patch_omp_config",
        lambda **kwargs: {"patched": True},
    )
    plan = load_local_server_plan(preset_name="qwen35-rapid-32k")
    result = install_omp_config(plan)
    assert result["patched"] is True


def test_main_render(capsys):
    assert main(["render", "--preset", "qwen35-vllm-200k"]) == 0
    output = capsys.readouterr().out
    assert "qwen35-vllm-200k" in output


def test_main_status(capsys, monkeypatch):
    monkeypatch.setattr("benchmarks.local_server._http_health", lambda url: {"ok": False})
    monkeypatch.setattr("benchmarks.local_server.is_tcp_port_open", lambda h, p: False)
    assert main(["status", "--preset", "qwen35-vllm-200k"]) == 0


def test_main_stop(capsys):
    assert main(["stop", "--preset", "qwen35-vllm-200k"]) == 0


def test_load_yaml_mapping(tmp_path):
    path = tmp_path / "test.yml"
    path.write_text("key: value\nnum: 42\n")
    assert _load_yaml_mapping(path) == {"key": "value", "num": 42}


def test_load_yaml_mapping_raises_on_non_mapping(tmp_path):
    path = tmp_path / "test.yml"
    path.write_text("[1, 2, 3]\n")
    with pytest.raises(ValueError):
        _load_yaml_mapping(path)


def test_render_plan_with_default_model_role():
    plan = load_local_server_plan()
    rendered = render_plan(plan)
    assert rendered["omp"]["default_model_role"] == "local-qwen35-vllm/local-qwen35-vllm-200k:low"


def test_process_command_returns_empty_on_subprocess_error(monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("ps failed")
    monkeypatch.setattr("subprocess.run", raise_error)
    assert _process_command(99999) == ""


def test_process_command_returns_stripped_output(monkeypatch):
    mock_result = MagicMock()
    mock_result.stdout = "  /usr/bin/python script.py  \n"
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: mock_result)
    assert _process_command(123) == "/usr/bin/python script.py"


def test_process_group_for_pid_on_non_posix(monkeypatch):
    monkeypatch.setattr("os.name", "nt")
    assert _process_group_for_pid(1) is None


def test_ensure_runtime_dirs(tmp_path):
    dirs = {k: tmp_path / k for k in ("state", "traces", "logs", "home", "xdg", "hf", "hub")}
    plan = replace(
        load_local_server_plan(),
        state_dir=dirs["state"],
        trace_dir=dirs["traces"],
        log_dir=dirs["logs"],
        env={
            "HOME": str(dirs["home"]),
            "XDG_CACHE_HOME": str(dirs["xdg"]),
            "HF_HOME": str(dirs["hf"]),
            "HF_HUB_CACHE": str(dirs["hub"]),
        },
    )
    _ensure_runtime_dirs(plan)
    for d in dirs.values():
        assert d.is_dir()


def test_stop_process_record_skips_non_dict():
    result = _stop_process_record(None)
    assert result["ok"] is True
    assert result["skipped"] is True


def test_stop_process_record_not_running(monkeypatch):
    monkeypatch.setattr("benchmarks.local_server._pid_exists", lambda pid: False)
    result = _stop_process_record({"pid": 999, "name": "test"})
    assert result["ok"] is True
    assert result["stopped"] is False
    assert result["reason"] == "not running"


def test_stop_process_record_pid_group_changed(monkeypatch):
    monkeypatch.setattr("benchmarks.local_server._pid_exists", lambda pid: True)
    monkeypatch.setattr("benchmarks.local_server._process_group_for_pid", lambda pid: 999)
    result = _stop_process_record({"pid": 100, "pgid": 50, "name": "test"})
    assert result["ok"] is False
    assert result["reason"] == "pid group changed"
