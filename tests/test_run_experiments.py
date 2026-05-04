import json
from dataclasses import replace
from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.experiments import ExperimentProfile, ExperimentRun
from benchmarks.run_experiments import main


def test_run_experiments_main_writes_raw_analytics_and_summary(monkeypatch, tmp_path: Path):
    benchmark = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=tmp_path)
    pair = next(pair for pair in benchmark.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    profile = ExperimentProfile(
        name="baseline-hermes",
        engine="rapid-mlx",
        command_overrides={},
    )
    run = ExperimentRun(
        mode="rapid-smoke",
        profile=profile,
        pair=pair,
        engine=pair.engine,
        model=pair.model,
        served_model="rapid-mlx-qwen3.5-4b-baseline-hermes",
        command=["rapid-mlx", "serve"],
        cache_namespace="rapid-mlx-qwen3.5-4b-baseline-hermes",
        probes=("chat_short",),
        tasks=("read_value",),
        task_timeout_seconds=240,
        env_overrides={"SWIFTLM_TOP_K": "6"},
    )
    fake_experiments = _FakeExperimentConfig([run])

    monkeypatch.setattr("benchmarks.run_experiments.load_benchmark_config", lambda path: benchmark)
    monkeypatch.setattr("benchmarks.run_experiments.load_experiment_config", lambda path: fake_experiments)
    monkeypatch.setattr("benchmarks.run_experiments.build_experiment_run_id", lambda mode: "exp-run")
    contexts = []

    def fake_run_pair(benchmark, pair, run_root, context):
        contexts.append(context)
        return {
            "engine": "rapid-mlx",
            "model": "qwen3.5-4b",
            "profile": "baseline-hermes",
            "served_model": "rapid-mlx-qwen3.5-4b-baseline-hermes",
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "cleanup": [{"name": "rapid-mlx-qwen3.5-4b-baseline-hermes", "returncode": 0}],
            "failures": [],
            "api_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "probe": {"name": "chat_short", "ok": True, "tokens_per_second": 100.0},
                }
            ],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "task": "read_value",
                    "ok": True,
                    "elapsed_seconds": 1.0,
                    "parsed": {"tool_execution_count": 1, "tool_names": ["read"]},
                    "validation": {"ok": True},
                }
            ],
            "ok": True,
        }

    monkeypatch.setattr("benchmarks.run_experiments.run_pair", fake_run_pair)

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    assert (tmp_path / "raw" / "exp-run" / "rapid-mlx-qwen3.5-4b-baseline-hermes.json").is_file()
    assert contexts[0].omp_task_timeout_seconds == 240
    assert contexts[0].env_overrides == {"SWIFTLM_TOP_K": "6"}
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    assert [record["record_type"] for record in analytics_records] == [
        "run_started",
        "profile_started",
        "process_result",
        "process_result",
        "api_probe_result",
        "omp_task_result",
        "profile_score",
        "profile_completed",
        "run_completed",
    ]
    assert analytics_records[1]["env_overrides"] == {"SWIFTLM_TOP_K": "6"}
    summary = json.loads((tmp_path / "summary" / "exp-run.json").read_text())
    assert summary["experiment_mode"] == "rapid-smoke"
    assert summary["profile_scores"][0]["profile"] == "baseline-hermes"


def test_run_experiments_records_child_failures_without_failing_completed_harness(monkeypatch, tmp_path: Path):
    benchmark = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=tmp_path)
    pair = next(pair for pair in benchmark.engine_model_pairs() if pair.engine.name == "rapid-mlx")
    profile = ExperimentProfile(
        name="baseline-hermes",
        engine="rapid-mlx",
        command_overrides={},
    )
    run = ExperimentRun(
        mode="rapid-smoke",
        profile=profile,
        pair=pair,
        engine=pair.engine,
        model=pair.model,
        served_model="rapid-mlx-qwen3.5-4b-baseline-hermes",
        command=["rapid-mlx", "serve"],
        cache_namespace="rapid-mlx-qwen3.5-4b-baseline-hermes",
        probes=("tool_shape",),
        tasks=("read_value",),
    )
    fake_experiments = _FakeExperimentConfig([run])

    monkeypatch.setattr("benchmarks.run_experiments.load_benchmark_config", lambda path: benchmark)
    monkeypatch.setattr("benchmarks.run_experiments.load_experiment_config", lambda path: fake_experiments)
    monkeypatch.setattr("benchmarks.run_experiments.build_experiment_run_id", lambda mode: "exp-run")
    monkeypatch.setattr(
        "benchmarks.run_experiments.run_pair",
        lambda benchmark, pair, run_root, context: {
            "engine": "rapid-mlx",
            "model": "qwen3.5-4b",
            "profile": "baseline-hermes",
            "served_model": "rapid-mlx-qwen3.5-4b-baseline-hermes",
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "cleanup": [],
            "failures": [],
            "api_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "probe": {
                        "name": "tool_shape",
                        "ok": False,
                        "response_shape": "text",
                        "error": "tool call shape was plain text",
                    },
                }
            ],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "task": "read_value",
                    "ok": False,
                    "elapsed_seconds": 12.0,
                    "parsed": {"tool_execution_count": 0, "tool_names": [], "final_text": "I can answer directly."},
                    "validation": {"ok": False, "reason": "expected delta-42"},
                }
            ],
            "ok": False,
        },
    )

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    completed = [record for record in analytics_records if record["record_type"] == "profile_completed"][0]
    assert completed["ok"] is False
    assert completed["failures"] == [
        "api probe tool_shape failed",
        "omp task read_value validation failed",
        "omp task read_value used no tools",
    ]
    run_completed = [record for record in analytics_records if record["record_type"] == "run_completed"][0]
    assert run_completed["ok"] is False
    assert run_completed["harness_ok"] is True


class _FakeExperimentConfig:
    metric_weights = {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25}

    def __init__(self, runs):
        self._runs = runs

    def expand_runs(self, benchmark, mode):
        return self._runs
