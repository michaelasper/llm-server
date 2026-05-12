from dataclasses import replace
from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.run_bench import (
    CONTEXT_RECALL_TOKEN_BUDGETS,
    PairRunContext,
    build_run_id,
    engine_environment,
    filter_pairs,
    main,
    run_direct_api_probes,
    run_pair,
)


def test_build_run_id_has_prefix():
    assert build_run_id().startswith("local-llm-")


def test_filter_pairs_by_model():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = filter_pairs(config.engine_model_pairs(), model_filter="qwen3.5-4b")
    assert len(pairs) == 2
    assert {pair.model.name for pair in pairs} == {"qwen3.5-4b"}


def test_engine_environment_keeps_engine_cache_repo_local(tmp_path):
    base_env = {
        "HOME": "/Users/example",
        "PROJECT_ROOT": str(tmp_path),
        "HF_HOME": "/Users/example/.cache/huggingface",
        "HF_HUB_CACHE": "/Users/example/.cache/huggingface/hub",
    }

    env = engine_environment(base_env, "vllm-mlx-qwen3.5-4b")

    assert env["HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "home")
    assert env["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "xdg")
    assert env["HF_HOME"] == str(tmp_path / ".cache" / "huggingface")
    assert env["HF_HUB_CACHE"] == str(tmp_path / ".cache" / "huggingface" / "hub")
    assert sorted(env) == ["HF_HOME", "HF_HUB_CACHE", "HOME", "PROJECT_ROOT", "XDG_CACHE_HOME"]
    assert base_env["HOME"] == "/Users/example"


def test_engine_environment_isolates_runtime_cache_by_namespace(tmp_path):
    base_env = {"HOME": "/Users/example", "PROJECT_ROOT": str(tmp_path)}

    first = engine_environment(base_env, "vllm-mlx-qwen3.5-4b")
    second = engine_environment(base_env, "rapid-mlx-qwen3.5-4b")

    assert first["HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "home")
    assert first["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "xdg")
    assert second["HOME"] == str(tmp_path / ".cache" / "engines" / "rapid-mlx-qwen3.5-4b" / "home")
    assert second["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "rapid-mlx-qwen3.5-4b" / "xdg")
    assert sorted(first) == ["HF_HOME", "HF_HUB_CACHE", "HOME", "PROJECT_ROOT", "XDG_CACHE_HOME"]
    assert sorted(second) == ["HF_HOME", "HF_HUB_CACHE", "HOME", "PROJECT_ROOT", "XDG_CACHE_HOME"]
    assert first["HF_HOME"] == second["HF_HOME"] == str(tmp_path / ".cache" / "huggingface")
    assert first["HF_HUB_CACHE"] == second["HF_HUB_CACHE"] == str(tmp_path / ".cache" / "huggingface" / "hub")


def test_run_pair_with_no_tasks_skips_proxy_and_omp(monkeypatch, tmp_path):
    config = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=tmp_path)
    pair = config.engine_model_pairs()[0]
    proxy_started = False
    omp_patched = False

    class _FakeProcess:
        pid = 12345
        returncode = None

        def poll(self):
            return None

    class _FakeManagedProcess:
        name = "engine"
        command = ["engine"]
        process = _FakeProcess()
        log_path = tmp_path / "engine.log"

    def fake_start_process(**kwargs):
        return _FakeManagedProcess()

    def fake_start_proxy_process(**kwargs):
        nonlocal proxy_started
        proxy_started = True
        raise AssertionError("proxy should not start for direct-only smoke")

    def fake_patch_omp_config(**kwargs):
        nonlocal omp_patched
        omp_patched = True
        raise AssertionError("OMP config should not be patched for direct-only smoke")

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda *args, **kwargs: {"ok": True, "elapsed_seconds": 0.01},
    )
    monkeypatch.setattr("benchmarks.run_bench.sample_process_resource_metrics", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "benchmarks.run_bench.run_direct_api_probes",
        lambda *args, **kwargs: [
            {
                "name": "chat_short",
                "ok": True,
                "status_code": 200,
                "elapsed_seconds": 0.01,
                "ttft_seconds": None,
                "output_tokens": 3,
                "tokens_per_second": 300.0,
                "response_shape": "chat.completion",
            }
        ],
    )
    monkeypatch.setattr("benchmarks.run_bench.start_proxy_process", fake_start_proxy_process)
    monkeypatch.setattr("benchmarks.run_bench.patch_omp_config", fake_patch_omp_config)
    monkeypatch.setattr("benchmarks.run_bench._stop_processes", lambda processes: [])

    result = run_pair(
        config,
        pair,
        tmp_path / "raw",
        context=PairRunContext(probe_names=("chat_short",), task_names=()),
    )

    assert result["ok"] is True
    assert result["api_results"][0]["probe"]["name"] == "chat_short"
    assert result["omp_results"] == []
    assert result["proxy_health"] == {}
    assert result["omp_config"] is None
    assert proxy_started is False
    assert omp_patched is False


def test_named_context_recall_probes_reserve_tokenizer_headroom(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def __init__(self, name):
            self.name = name

        def to_dict(self):
            return {"name": self.name, "ok": True}

    def fake_context_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe(kwargs["name"])

    monkeypatch.setattr("benchmarks.run_bench.run_context_recall_probe", fake_context_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("context_recall_32k", "context_recall_135k", "context_recall_200k"),
    )

    assert [item["name"] for item in results] == [
        "context_recall_32k",
        "context_recall_135k",
        "context_recall_200k",
    ]
    assert {call["name"]: call["target_tokens"] for call in calls} == CONTEXT_RECALL_TOKEN_BUDGETS


def test_named_streaming_context_recall_probes_measure_long_prompt_ttft(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def __init__(self, name):
            self.name = name

        def to_dict(self):
            return {"name": self.name, "ok": True, "ttft_seconds": 1.23}

    def fake_context_stream_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe(kwargs["name"])

    monkeypatch.setattr("benchmarks.run_bench.run_context_recall_stream_probe", fake_context_stream_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("context_recall_stream_32k", "context_recall_stream_135k", "context_recall_stream_200k"),
    )

    assert [item["name"] for item in results] == [
        "context_recall_stream_32k",
        "context_recall_stream_135k",
        "context_recall_stream_200k",
    ]
    assert {call["name"].replace("_stream", ""): call["target_tokens"] for call in calls} == CONTEXT_RECALL_TOKEN_BUDGETS


def test_context_lifecycle_probe_uses_200k_lifecycle_budget(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "context_lifecycle_200k", "ok": True}

    def fake_lifecycle_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_context_lifecycle_probe", fake_lifecycle_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("context_lifecycle_200k",),
    )

    assert results == [{"name": "context_lifecycle_200k", "ok": True}]
    assert calls[0]["name"] == "context_lifecycle_200k"
    assert calls[0]["target_tokens"] == 170_000
    assert calls[0]["head_marker"] == "lifecycle-cedar-200k"
    assert calls[0]["tail_marker"] == "lifecycle-maple-200k"


def test_direct_api_probes_include_adversarial_chat_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "adversarial_chat", "ok": True, "response_shape": "adversarial_chat"}

    def fake_adversarial_chat_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_adversarial_chat_probe", fake_adversarial_chat_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("adversarial_chat",),
    )

    assert results == [{"name": "adversarial_chat", "ok": True, "response_shape": "adversarial_chat"}]
    assert calls[0]["base_url"] == "http://127.0.0.1:8000/v1"
    assert calls[0]["model"] == pair.served_model
    assert calls[0]["defaults"] == config.request_defaults


def test_named_long_context_tool_and_json_probes_use_context_budgets(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    tool_calls = []
    json_calls = []

    class _FakeProbe:
        def __init__(self, name):
            self.name = name

        def to_dict(self):
            return {"name": self.name, "ok": True}

    def fake_tool_probe(**kwargs):
        tool_calls.append(kwargs)
        return _FakeProbe(kwargs["name"])

    def fake_json_probe(**kwargs):
        json_calls.append(kwargs)
        return _FakeProbe(kwargs["name"])

    monkeypatch.setattr("benchmarks.run_bench.run_tool_shape_probe", fake_tool_probe)
    monkeypatch.setattr("benchmarks.run_bench.run_json_object_probe", fake_json_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_required_135k", "json_object_135k"),
    )

    assert [item["name"] for item in results] == ["tool_required_135k", "json_object_135k"]
    assert tool_calls[0]["required"] is True
    assert tool_calls[0]["context_tokens"] == CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"]
    assert tool_calls[0]["context_marker"] == "tool-135k"
    assert json_calls[0]["context_tokens"] == CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"]
    assert json_calls[0]["context_marker"] == "json-135k"


def test_direct_api_probes_include_required_streaming_tool_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "tool_required_stream", "ok": True, "response_shape": "valid_stream_tool_calls"}

    def fake_streaming_tool_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_streaming_tool_shape_probe", fake_streaming_tool_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_required_stream",),
    )

    assert results == [{"name": "tool_required_stream", "ok": True, "response_shape": "valid_stream_tool_calls"}]
    assert calls[0]["base_url"] == "http://127.0.0.1:8000/v1"
    assert calls[0]["model"] == pair.served_model


def test_direct_api_probes_include_system_required_tool_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "tool_required_system", "ok": True, "response_shape": "valid_tool_calls"}

    def fake_tool_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_tool_shape_probe", fake_tool_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_required_system",),
    )

    assert results == [{"name": "tool_required_system", "ok": True, "response_shape": "valid_tool_calls"}]
    assert calls[0]["required"] is True
    assert "OpenAI-compatible tool calling" in calls[0]["system_prompt"]


def test_direct_api_probes_include_weather_tool_diagnostic(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "tool_required_weather", "ok": True, "response_shape": "valid_tool_calls"}

    def fake_tool_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_tool_shape_probe", fake_tool_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_required_weather",),
    )

    assert results == [{"name": "tool_required_weather", "ok": True, "response_shape": "valid_tool_calls"}]
    assert calls[0]["tool_name"] == "get_current_weather"
    assert "location" in calls[0]["tool_parameters"]["properties"]


def test_direct_api_probes_include_no_tool_choice_diagnostic(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "tool_no_choice", "ok": True, "response_shape": "valid_tool_calls"}

    def fake_tool_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_tool_shape_probe", fake_tool_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_no_choice",),
    )

    assert results == [{"name": "tool_no_choice", "ok": True, "response_shape": "valid_tool_calls"}]
    assert calls[0]["required"] is False
    assert calls[0]["include_tool_choice"] is False
    assert "reject the tool_choice parameter" in calls[0]["system_prompt"]


def test_direct_api_probes_include_deepseek_dsml_tool_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def __init__(self, name):
            self.name = name

        def to_dict(self):
            return {"name": self.name, "ok": True, "response_shape": "valid_dsml_tool_calls"}

    def fake_deepseek_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe(kwargs.get("name", "deepseek_dsml_tool_required"))

    monkeypatch.setattr("benchmarks.run_bench.run_deepseek_v4_dsml_tool_probe", fake_deepseek_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("deepseek_dsml_tool_required", "deepseek_dsml_thinking_tool_required"),
    )

    assert results == [
        {"name": "deepseek_dsml_tool_required", "ok": True, "response_shape": "valid_dsml_tool_calls"},
        {"name": "deepseek_dsml_thinking_tool_required", "ok": True, "response_shape": "valid_dsml_tool_calls"},
    ]
    assert calls[0]["base_url"] == "http://127.0.0.1:8000/v1"
    assert calls[0]["model"] == pair.served_model
    assert calls[0].get("thinking_mode") is None
    assert calls[1]["name"] == "deepseek_dsml_thinking_tool_required"
    assert calls[1]["thinking_mode"] == "thinking"


def test_direct_api_probes_include_deepseek_legacy_tool_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def to_dict(self):
            return {"name": "deepseek_legacy_tool_required", "ok": True, "response_shape": "valid_deepseek_tool_calls"}

    def fake_deepseek_probe(**kwargs):
        calls.append(kwargs)
        return _FakeProbe()

    monkeypatch.setattr("benchmarks.run_bench.run_deepseek_legacy_tool_probe", fake_deepseek_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("deepseek_legacy_tool_required",),
    )

    assert results == [
        {"name": "deepseek_legacy_tool_required", "ok": True, "response_shape": "valid_deepseek_tool_calls"}
    ]
    assert calls[0]["base_url"] == "http://127.0.0.1:8000/v1"
    assert calls[0]["model"] == pair.served_model


def test_direct_api_probes_stop_after_failed_fail_fast_probe(monkeypatch):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    calls = []

    class _FakeProbe:
        def __init__(self, name, ok=True):
            self.name = name
            self.ok = ok

        def to_dict(self):
            return {"name": self.name, "ok": self.ok}

    def fake_tool_probe(**kwargs):
        calls.append(kwargs["name"])
        return _FakeProbe(kwargs["name"], ok=False)

    def fake_json_probe(**kwargs):
        calls.append(kwargs["name"])
        return _FakeProbe(kwargs["name"], ok=True)

    def fake_context_probe(**kwargs):
        calls.append(kwargs["name"])
        return _FakeProbe(kwargs["name"], ok=True)

    monkeypatch.setattr("benchmarks.run_bench.run_tool_shape_probe", fake_tool_probe)
    monkeypatch.setattr("benchmarks.run_bench.run_json_object_probe", fake_json_probe)
    monkeypatch.setattr("benchmarks.run_bench.run_context_recall_probe", fake_context_probe)

    results = run_direct_api_probes(
        config,
        pair,
        "http://127.0.0.1:8000/v1",
        probe_names=("tool_required_32k", "json_object_32k", "context_recall_32k"),
        fail_fast_probe_names=("tool_required_32k",),
    )

    assert results == [{"name": "tool_required_32k", "ok": False}]
    assert calls == ["tool_required_32k"]


def test_run_pair_records_startup_failure_and_cleans_engine(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine")

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": False, "url": url, "error": "not ready"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_direct_api_probes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("probes should not run")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("omp should not run")),
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["failures"][0]["phase"] == "startup"
    assert result["api_results"] == []
    assert result["omp_results"] == []
    assert result["cleanup"][0]["name"] == "engine"
    assert managed.stopped is True


def test_run_pair_fails_fast_when_engine_port_is_already_listening(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]

    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: port == pair.engine.port)
    monkeypatch.setattr(
        "benchmarks.run_bench.start_process",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("engine should not start on an occupied port")),
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["failures"][0]["phase"] == "startup"
    assert result["failures"][0]["detail"]["error"] == "port_in_use"
    assert result["failures"][0]["detail"]["port"] == pair.engine.port
    assert result["api_results"] == []
    assert result["omp_results"] == []
    assert result["cleanup"] == []


def test_run_pair_treats_exited_engine_as_startup_failure(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine", returncode=42)

    def fake_start_process(**kwargs):
        managed.command = kwargs["command"]
        managed.log_path = kwargs["log_path"]
        return managed

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_direct_api_probes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("probes should not run")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("omp should not run")),
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["failures"][0]["phase"] == "startup"
    assert result["failures"][0]["returncode"] == 42
    assert result["failures"][0]["log_path"].endswith(f"{pair.engine.name}-{pair.model.name}.log")
    assert result["failures"][0]["command"] == pair.engine.command(host=config.host, model=pair.model)
    assert result["api_results"] == []
    assert result["omp_results"] == []
    assert managed.stopped is True


def test_run_pair_stops_waiting_when_engine_exits_during_health_check(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine")

    def fake_start_process(**kwargs):
        managed.command = kwargs["command"]
        managed.log_path = kwargs["log_path"]
        return managed

    def fake_wait_for_http(url, timeout_seconds, **kwargs):
        stop_when = kwargs.get("stop_when")
        assert stop_when is not None
        managed.process.returncode = 42
        assert stop_when() is True
        return {"ok": False, "url": url, "stopped": True}

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr("benchmarks.run_bench.wait_for_http", fake_wait_for_http)
    monkeypatch.setattr(
        "benchmarks.run_bench.run_direct_api_probes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("probes should not run")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("omp should not run")),
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["failures"][0]["phase"] == "startup"
    assert result["failures"][0]["returncode"] == 42
    assert result["health"]["stopped"] is True
    assert result["api_results"] == []
    assert result["omp_results"] == []


def test_run_pair_uses_engine_cwd_and_resolves_relative_executable(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.experiment_engine_model_pairs() if pair.engine.name == "swiftlm")
    managed = _FakeManaged("engine")
    start_calls = []

    def fake_start_process(**kwargs):
        start_calls.append(kwargs)
        return managed

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": False, "url": url},
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert start_calls[0]["cwd"] == Path(".cache/swiftlm/SwiftLM/.build/release")
    assert Path(start_calls[0]["command"][0]).is_absolute()
    assert start_calls[0]["command"][0].endswith(".cache/swiftlm/SwiftLM/.build/release/SwiftLM")


def test_run_pair_uses_proxy_for_omp_and_cleans_both_processes(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    start_calls = []
    patch_calls = []

    def fake_start_process(**kwargs):
        start_calls.append(kwargs)
        return managed[len(start_calls) - 1]

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr("benchmarks.run_bench.TASK_NAMES", ("read_value",))
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: patch_calls.append(kwargs) or {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is True
    assert len(start_calls) == 2
    assert start_calls[0]["env"]["HOME"].endswith(f".cache/engines/{pair.engine.name}-{pair.model.name}/home")
    assert start_calls[1]["name"] == f"proxy-{pair.engine.name}-{pair.model.name}"
    assert "--normalize-message-content" not in start_calls[1]["command"]
    assert patch_calls[0]["entries"][0][2] == f"http://{config.host}:{pair.engine.proxy_port}/v1"
    assert result["omp_results"][0]["task"] == "read_value"
    assert managed[0].stopped is True
    assert managed[1].stopped is True


def test_run_pair_uses_profile_context_and_restores_omp_config(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        profile="baseline-hermes",
        command=["rapid-mlx", "serve", "model", "--served-model-name", "served-profile"],
        served_model="served-profile",
        cache_namespace="rapid-mlx-qwen3.5-4b-baseline-hermes",
        env_overrides={"SWIFTLM_TOP_K": "6"},
        task_names=("read_value",),
        probe_names=("chat_short",),
        restore_omp_config=True,
        request_timeout_seconds=900,
        context_window=135168,
        proxy_stream_heartbeat_seconds=30.0,
        omp_provider_name="bench-rapid-profile",
        omp_provider_context_window=32768,
        omp_provider_max_tokens=2048,
        omp_compat_overrides={"supportsDeveloperRole": True},
        omp_settings_overrides={"read.summarize.enabled": True},
        omp_thinking="minimal",
        omp_tools=("read", "bash", "edit"),
        omp_disable_skills=True,
        omp_disable_rules=True,
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    start_calls = []
    probe_calls = []
    patch_calls = []
    omp_calls = []
    restore_calls = []

    def fake_start_process(**kwargs):
        start_calls.append(kwargs)
        return managed[len(start_calls) - 1]

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_direct_api_probes",
        lambda *args, **kwargs: probe_calls.append(kwargs) or [],
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.capture_omp_config",
        lambda: {"snapshot": "before"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.restore_omp_config",
        lambda snapshot: restore_calls.append(snapshot),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: patch_calls.append(kwargs) or {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: omp_calls.append(kwargs)
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "profile": context.profile,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert result["profile"] == "baseline-hermes"
    assert result["served_model"] == "served-profile"
    assert start_calls[0]["command"] == context.command
    assert start_calls[0]["env"]["HOME"].endswith(".cache/engines/rapid-mlx-qwen3.5-4b-baseline-hermes/home")
    assert start_calls[0]["env"]["SWIFTLM_TOP_K"] == "6"
    assert "rapid-mlx-qwen3.5-4b-baseline-hermes.jsonl" in " ".join(start_calls[1]["command"])
    assert start_calls[1]["command"][-2:] == ["--stream-heartbeat-seconds", "30.0"]
    assert probe_calls[0]["served_model"] == "served-profile"
    assert probe_calls[0]["probe_names"] == ("chat_short",)
    assert probe_calls[0]["request_timeout_seconds"] == 900
    assert patch_calls[0]["entries"][0].served_model == "served-profile"
    assert patch_calls[0]["entries"][0].provider_name == "bench-rapid-profile"
    assert patch_calls[0]["entries"][0].model.context_window == 135168
    assert patch_calls[0]["entries"][0].context_window == 32768
    assert patch_calls[0]["entries"][0].max_tokens == 2048
    assert patch_calls[0]["entries"][0].compat_overrides == {"supportsDeveloperRole": True}
    assert patch_calls[0]["settings_overrides"] == {"read.summarize.enabled": True}
    assert omp_calls[0]["served_model"] == "served-profile"
    assert omp_calls[0]["provider_name"] == "bench-rapid-profile"
    assert omp_calls[0]["model"].context_window == 135168
    assert omp_calls[0]["profile"] == "baseline-hermes"
    assert omp_calls[0]["thinking"] == "minimal"
    assert omp_calls[0]["tools"] == ("read", "bash", "edit")
    assert omp_calls[0]["disable_skills"] is True
    assert omp_calls[0]["disable_rules"] is True
    assert restore_calls == [{"snapshot": "before"}]


def test_run_pair_applies_task_specific_omp_tools(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_json_value", "bash_filter_count", "edit_json"),
        probe_names=(),
        omp_tools=("read", "bash", "edit", "grep"),
        omp_task_tools={
            "read_json_value": ("read",),
            "bash_filter_count": ("bash",),
            "edit_json": ("read", "edit"),
        },
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    omp_calls = []

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: omp_calls.append(kwargs)
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert [(call["task_name"], call["tools"]) for call in omp_calls] == [
        ("read_json_value", ("read",)),
        ("bash_filter_count", ("bash",)),
        ("edit_json", ("read", "edit")),
    ]


def test_run_pair_runs_post_task_probes_after_omp_tasks(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_value",),
        probe_names=("chat_short",),
        post_task_probe_names=("context_recall_200k",),
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    events = []

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )

    def fake_probes(*args, **kwargs):
        events.append(("probe", kwargs["probe_names"]))
        return [{"name": name, "ok": True} for name in kwargs["probe_names"]]

    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", fake_probes)
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: events.append(("task", kwargs["task_name"]))
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert events == [
        ("probe", ("chat_short",)),
        ("task", "read_value"),
        ("probe", ("context_recall_200k",)),
    ]
    assert [item["probe"]["phase"] for item in result["api_results"]] == ["pre_task", "post_task"]


def test_run_pair_enables_rapid_proxy_omp_message_normalization(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(task_names=("read_value",), probe_names=())
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    start_calls = []

    def fake_start_process(**kwargs):
        start_calls.append(kwargs)
        return managed[len(start_calls) - 1]

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert "--normalize-message-content" in start_calls[1]["command"]
    assert "--normalize-system-messages" in start_calls[1]["command"]


def test_run_pair_uses_context_omp_task_timeout(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_value",),
        probe_names=(),
        omp_task_timeout_seconds=123,
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    omp_calls = []

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: omp_calls.append(kwargs)
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert omp_calls[0]["timeout_seconds"] == 123


def test_run_pair_uses_retry_runner_when_context_requests_retries(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_value",),
        probe_names=(),
        omp_retry_attempts=3,
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    retry_calls = []

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: {"backup_path": "backup", "diff_path": "diff"},
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("single-attempt runner should not be used")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task_with_retries",
        lambda **kwargs: retry_calls.append(kwargs)
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
            "retry": {"enabled": True, "attempts_requested": kwargs["retry_attempts"]},
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert retry_calls[0]["retry_attempts"] == 3
    assert result["omp_results"][0]["retry"]["attempts_requested"] == 3


def test_run_pair_skips_omp_when_fail_fast_probe_fails(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_value",),
        probe_names=("tool_required", "json_object"),
        fail_fast_probes=("tool_required", "json_object"),
    )
    managed = _FakeManaged("engine")

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    def fake_probes(*args, **kwargs):
        assert kwargs["fail_fast_probe_names"] == ("tool_required", "json_object")
        return [
            {"name": "tool_required", "ok": True},
            {"name": "json_object", "ok": False, "response_shape": "text_fallback"},
        ]

    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", fake_probes)
    monkeypatch.setattr(
        "benchmarks.run_bench.start_proxy_process",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("proxy should not start after fail-fast probe")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("omp should not run after fail-fast probe")),
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is False
    assert result["failures"][0] == {"phase": "api_probe_gate", "failed_probes": ["json_object"]}
    assert result["omp_results"] == []
    assert managed.stopped is True


def test_run_pair_stops_omp_after_fail_fast_task_failure(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(
        task_names=("read_value", "edit_file"),
        probe_names=(),
        fail_fast_tasks=("read_value",),
    )
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    omp_calls = []

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr("benchmarks.run_bench.patch_omp_config", lambda **kwargs: {"backup_path": "backup"})
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: omp_calls.append(kwargs)
        or {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": False,
            "parsed": {"tool_execution_count": 0, "tool_names": []},
            "validation": {"ok": False},
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is False
    assert [call["task_name"] for call in omp_calls] == ["read_value"]
    assert result["failures"] == [{"phase": "omp_task_gate", "failed_tasks": ["read_value"]}]
    assert [item["task"] for item in result["omp_results"]] == ["read_value"]


def test_run_pair_records_process_resource_metrics(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = next(pair for pair in config.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    context = PairRunContext(task_names=("read_value",), probe_names=())
    managed = [_FakeManaged("engine"), _FakeManaged("proxy")]
    phases = []

    def fake_sample(processes, phase):
        phases.append((phase, [process.name for process in processes]))
        return [
            {
                "phase": phase,
                "process": process.name,
                "pid": getattr(process.process, "pid", None),
                "rss_bytes": 1024,
                "rss_mb": 0.001,
                "ok": True,
            }
            for process in processes
        ]

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed.pop(0))
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.sample_process_resource_metrics", fake_sample)
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr("benchmarks.run_bench.patch_omp_config", lambda **kwargs: {"backup_path": "backup"})
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda **kwargs: {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "task": kwargs["task_name"],
            "ok": True,
            "parsed": {"tool_execution_count": 1, "tool_names": ["read"]},
            "validation": {"ok": True},
        },
    )

    result = run_pair(config, pair, tmp_path, context=context)

    assert result["ok"] is True
    assert [phase for phase, _names in phases] == ["engine_startup", "api_probes", "proxy_startup", "omp_tasks"]
    assert result["resource_metrics"][0]["phase"] == "engine_startup"
    assert result["resource_metrics"][-1]["phase"] == "omp_tasks"


def test_run_pair_treats_exited_proxy_as_proxy_startup_failure(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = [_FakeManaged("engine"), _FakeManaged("proxy", returncode=13)]

    def fake_start_process(**kwargs):
        item = managed.pop(0)
        item.command = kwargs["command"]
        item.log_path = kwargs["log_path"]
        return item

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": True, "url": url},
    )
    monkeypatch.setattr("benchmarks.run_bench.run_direct_api_probes", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "benchmarks.run_bench.patch_omp_config",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("omp config should not be patched")),
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.run_omp_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("omp should not run")),
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["failures"][0]["phase"] == "proxy_startup"
    assert result["failures"][0]["returncode"] == 13
    assert result["failures"][0]["log_path"].endswith(f"proxy-{pair.engine.name}-{pair.model.name}.log")
    assert result["omp_results"] == []


def test_run_pair_cleanup_error_makes_pair_fail(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine", stop_error=RuntimeError("stop failed"))

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed)
    monkeypatch.setattr("benchmarks.run_bench.is_tcp_port_open", lambda host, port: False)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds, **kwargs: {"ok": False, "url": url, "error": "not ready"},
    )

    result = run_pair(config, pair, tmp_path)

    assert result["ok"] is False
    assert result["cleanup"][0]["error"]["message"] == "stop failed"
    assert any(failure["phase"] == "cleanup" for failure in result["failures"])


def test_main_returns_nonzero_when_any_pair_fails(monkeypatch, tmp_path):
    config = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=tmp_path)
    pair = config.engine_model_pairs()[0]
    summaries = []

    monkeypatch.setattr("benchmarks.run_bench.load_benchmark_config", lambda path: config)
    monkeypatch.setattr("benchmarks.run_bench.build_run_id", lambda: "run-1")
    monkeypatch.setattr("benchmarks.run_bench.filter_pairs", lambda pairs, model_filter: [pair])
    monkeypatch.setattr(
        "benchmarks.run_bench.run_pair",
        lambda config, pair, run_root: {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "api_results": [],
            "omp_results": [],
            "ok": False,
        },
    )
    monkeypatch.setattr(
        "benchmarks.run_bench.write_summary",
        lambda report_root, summary: summaries.append((report_root, summary)) or {},
    )

    exit_code = main(["--config", "configs/engines.yml"])

    assert exit_code == 1
    assert summaries[0][1]["pairs"][0]["ok"] is False
    assert (tmp_path / "raw" / "run-1" / f"{pair.engine.name}-{pair.model.name}.json").is_file()


def test_main_cleans_engine_cache_before_baseline_pairs(monkeypatch, tmp_path):
    project_root = tmp_path / "project"
    report_root = tmp_path / "reports"
    stale_cache = project_root / ".cache" / "engines" / "baseline-profile" / "xdg" / "cache.bin"
    model_cache = project_root / ".cache" / "huggingface" / "hub" / "model" / "weights.safetensors"
    stale_cache.parent.mkdir(parents=True)
    model_cache.parent.mkdir(parents=True)
    stale_cache.write_text("stale")
    model_cache.write_text("weights")
    config = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=report_root)
    pair = config.engine_model_pairs()[0]

    monkeypatch.setenv("PROJECT_ROOT", str(project_root))
    monkeypatch.setattr("benchmarks.run_bench.load_benchmark_config", lambda path: config)
    monkeypatch.setattr("benchmarks.run_bench.build_run_id", lambda: "run-1")
    monkeypatch.setattr("benchmarks.run_bench.filter_pairs", lambda pairs, model_filter: [pair])
    monkeypatch.setattr(
        "benchmarks.run_bench.run_pair",
        lambda config, pair, run_root: {
            "engine": pair.engine.name,
            "model": pair.model.name,
            "api_results": [],
            "omp_results": [],
            "ok": True,
        },
    )
    monkeypatch.setattr("benchmarks.run_bench.write_summary", lambda report_root, summary: {})

    exit_code = main(["--config", "configs/engines.yml"])

    assert exit_code == 0
    assert not stale_cache.exists()
    assert model_cache.read_text() == "weights"


class _FakeManaged:
    def __init__(self, name, returncode=None, stop_error=None):
        self.name = name
        self.command = [name]
        self.log_path = Path(f"{name}.log")
        self.process = _FakeProcess(returncode)
        self.stopped = False
        self.stop_error = stop_error

    def stop(self):
        if self.stop_error:
            raise self.stop_error
        self.stopped = True
        return {"name": self.name, "returncode": 0, "forced": False}


class _FakeProcess:
    def __init__(self, returncode):
        self.returncode = returncode
        self.pid = 12345

    def poll(self):
        return self.returncode
