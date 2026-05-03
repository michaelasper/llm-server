from dataclasses import replace
from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.run_bench import build_run_id, engine_environment, filter_pairs, main, run_pair


def test_build_run_id_has_prefix():
    assert build_run_id().startswith("local-llm-")


def test_filter_pairs_by_model():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = filter_pairs(config.engine_model_pairs(), model_filter="qwen3.5-4b")
    assert len(pairs) == 3
    assert {pair.model.name for pair in pairs} == {"qwen3.5-4b"}


def test_engine_environment_keeps_engine_cache_repo_local(tmp_path):
    base_env = {
        "HOME": "/Users/example",
        "PROJECT_ROOT": str(tmp_path),
        "HF_HOME": "/Users/example/.cache/huggingface",
        "HF_HUB_CACHE": "/Users/example/.cache/huggingface/hub",
        "LLAMA_CACHE": "/Users/example/.cache/llama.cpp",
    }

    env = engine_environment(base_env, "vllm-mlx-qwen3.5-4b")

    assert env["HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "home")
    assert env["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "xdg")
    assert env["HF_HOME"] == str(tmp_path / ".cache" / "huggingface")
    assert env["HF_HUB_CACHE"] == str(tmp_path / ".cache" / "huggingface" / "hub")
    assert env["LLAMA_CACHE"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "llama.cpp")
    assert base_env["HOME"] == "/Users/example"


def test_engine_environment_isolates_runtime_cache_by_namespace(tmp_path):
    base_env = {"HOME": "/Users/example", "PROJECT_ROOT": str(tmp_path)}

    first = engine_environment(base_env, "vllm-mlx-qwen3.5-4b")
    second = engine_environment(base_env, "rapid-mlx-qwen3.5-4b")

    assert first["HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "home")
    assert first["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "xdg")
    assert first["LLAMA_CACHE"] == str(tmp_path / ".cache" / "engines" / "vllm-mlx-qwen3.5-4b" / "llama.cpp")
    assert second["HOME"] == str(tmp_path / ".cache" / "engines" / "rapid-mlx-qwen3.5-4b" / "home")
    assert second["XDG_CACHE_HOME"] == str(tmp_path / ".cache" / "engines" / "rapid-mlx-qwen3.5-4b" / "xdg")
    assert second["LLAMA_CACHE"] == str(tmp_path / ".cache" / "engines" / "rapid-mlx-qwen3.5-4b" / "llama.cpp")
    assert first["HF_HOME"] == second["HF_HOME"] == str(tmp_path / ".cache" / "huggingface")
    assert first["HF_HUB_CACHE"] == second["HF_HUB_CACHE"] == str(tmp_path / ".cache" / "huggingface" / "hub")


def test_run_pair_records_startup_failure_and_cleans_engine(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine")

    monkeypatch.setattr("benchmarks.run_bench.start_process", lambda **kwargs: managed)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds: {"ok": False, "url": url, "error": "not ready"},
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


def test_run_pair_treats_exited_engine_as_startup_failure(monkeypatch, tmp_path):
    config = load_benchmark_config(Path("configs/engines.yml"))
    pair = config.engine_model_pairs()[0]
    managed = _FakeManaged("engine", returncode=42)

    def fake_start_process(**kwargs):
        managed.command = kwargs["command"]
        managed.log_path = kwargs["log_path"]
        return managed

    monkeypatch.setattr("benchmarks.run_bench.start_process", fake_start_process)
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds: {"ok": True, "url": url},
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
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds: {"ok": True, "url": url},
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
    assert patch_calls[0]["entries"][0][2] == f"http://{config.host}:{pair.engine.proxy_port}/v1"
    assert result["omp_results"][0]["task"] == "read_value"
    assert managed[0].stopped is True
    assert managed[1].stopped is True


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
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds: {"ok": True, "url": url},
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
    monkeypatch.setattr(
        "benchmarks.run_bench.wait_for_http",
        lambda url, timeout_seconds: {"ok": False, "url": url, "error": "not ready"},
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

    def poll(self):
        return self.returncode
