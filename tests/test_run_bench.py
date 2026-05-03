from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.run_bench import build_run_id, filter_pairs, run_pair


def test_build_run_id_has_prefix():
    assert build_run_id().startswith("local-llm-")


def test_filter_pairs_by_model():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = filter_pairs(config.engine_model_pairs(), model_filter="qwen3.5-4b")
    assert len(pairs) == 3
    assert {pair.model.name for pair in pairs} == {"qwen3.5-4b"}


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
    assert start_calls[1]["name"] == f"proxy-{pair.engine.name}-{pair.model.name}"
    assert patch_calls[0]["entries"][0][2] == f"http://{config.host}:{pair.engine.proxy_port}/v1"
    assert result["omp_results"][0]["task"] == "read_value"
    assert managed[0].stopped is True
    assert managed[1].stopped is True


class _FakeManaged:
    def __init__(self, name):
        self.name = name
        self.command = [name]
        self.stopped = False

    def stop(self):
        self.stopped = True
        return {"name": self.name, "returncode": 0, "forced": False}
