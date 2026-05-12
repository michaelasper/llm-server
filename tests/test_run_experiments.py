import json
from dataclasses import replace
from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.experiments import ExperimentProfile, ExperimentRun
from benchmarks.run_experiments import _profile_failures, main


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
        post_task_probes=("context_recall_200k",),
        tasks=("read_value",),
        task_timeout_seconds=240,
        fail_fast_tasks=("read_value",),
        retry_attempts=2,
        proxy_stream_heartbeat_seconds=30.0,
        env_overrides={"SWIFTLM_TOP_K": "6"},
        omp_overrides={
            "provider_name": "bench-profile",
            "provider_context_window": 32768,
            "provider_max_tokens": 2048,
            "compat": {"supportsDeveloperRole": True},
            "settings": {"read.summarize.enabled": True},
            "thinking": "minimal",
            "tools": ["read", "bash", "edit"],
            "disable_skills": True,
            "disable_rules": True,
        },
    )
    fake_experiments = _FakeExperimentConfig([run])

    monkeypatch.setattr("benchmarks.run_experiments.load_benchmark_config", lambda path: benchmark)
    monkeypatch.setattr("benchmarks.run_experiments.load_experiment_config", lambda path: fake_experiments)
    monkeypatch.setattr("benchmarks.run_experiments.build_experiment_run_id", lambda mode: "exp-run")
    monkeypatch.setattr("benchmarks.run_experiments._omp_version", lambda: "omp/14.7.0")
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
                    "retry": {"enabled": True, "attempts_requested": 2, "attempts_used": 1},
                    "attempts": [{"attempt": 1, "ok": True}],
                }
            ],
            "resource_metrics": [
                {
                    "phase": "engine_startup",
                    "process": "rapid-mlx-qwen3.5-4b-baseline-hermes",
                    "rss_bytes": 1048576,
                    "rss_mb": 1.0,
                    "ok": True,
                }
            ],
            "ok": True,
        }

    monkeypatch.setattr("benchmarks.run_experiments.run_pair", fake_run_pair)

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    assert (tmp_path / "raw" / "exp-run" / "rapid-mlx-qwen3.5-4b-baseline-hermes.json").is_file()
    assert contexts[0].omp_task_timeout_seconds == 240
    assert contexts[0].fail_fast_tasks == ("read_value",)
    assert contexts[0].omp_retry_attempts == 2
    assert contexts[0].proxy_stream_heartbeat_seconds == 30.0
    assert contexts[0].post_task_probe_names == ("context_recall_200k",)
    assert contexts[0].env_overrides == {"SWIFTLM_TOP_K": "6"}
    assert contexts[0].omp_provider_name == "bench-profile"
    assert contexts[0].omp_provider_context_window == 32768
    assert contexts[0].omp_provider_max_tokens == 2048
    assert contexts[0].omp_compat_overrides == {"supportsDeveloperRole": True}
    assert contexts[0].omp_settings_overrides == {"read.summarize.enabled": True}
    assert contexts[0].omp_thinking == "minimal"
    assert contexts[0].omp_tools == ("read", "bash", "edit")
    assert contexts[0].omp_disable_skills is True
    assert contexts[0].omp_disable_rules is True
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    assert [record["record_type"] for record in analytics_records] == [
        "run_started",
        "cache_cleanup",
        "profile_started",
        "process_result",
        "process_result",
        "api_probe_result",
        "omp_task_result",
        "omp_retry_result",
        "resource_metric",
        "profile_score",
        "profile_completed",
        "run_completed",
    ]
    assert analytics_records[1]["ok"] is True
    assert analytics_records[0]["omp_version"] == "omp/14.7.0"
    assert analytics_records[2]["env_overrides"] == {"SWIFTLM_TOP_K": "6"}
    assert analytics_records[2]["omp_overrides"]["provider_name"] == "bench-profile"
    assert analytics_records[2]["omp_overrides"]["provider_max_tokens"] == 2048
    assert analytics_records[2]["omp_overrides"]["settings"] == {"read.summarize.enabled": True}
    assert analytics_records[2]["fail_fast_tasks"] == ["read_value"]
    assert analytics_records[2]["post_task_probes"] == ["context_recall_200k"]
    assert analytics_records[2]["retry_attempts"] == 2
    assert analytics_records[7]["retry"]["attempts_requested"] == 2
    assert analytics_records[8]["metric"]["phase"] == "engine_startup"
    summary = json.loads((tmp_path / "summary" / "exp-run.json").read_text())
    assert summary["experiment_mode"] == "rapid-smoke"
    assert summary["profile_scores"][0]["profile"] == "baseline-hermes"


def test_run_experiments_triggers_bonus_tasks_without_changing_served_model(monkeypatch, tmp_path: Path):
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
        command=["rapid-mlx", "serve", "--served-model-name", "rapid-mlx-qwen3.5-4b-baseline-hermes"],
        cache_namespace="rapid-mlx-qwen3.5-4b-baseline-hermes",
        probes=("tool_required",),
        tasks=("read_value",),
        bonus_tasks=("snake_game",),
        bonus_min_score=0.9,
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
            "profile": context.profile,
            "served_model": context.served_model,
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "cleanup": [],
            "failures": [],
            "api_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": context.profile,
                    "probe": {
                        "name": "tool_required",
                        "ok": True,
                        "response_shape": "valid_tool_calls",
                        "tokens_per_second": 120.0,
                    },
                }
            ]
            if context.probe_names
            else [],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": context.profile,
                    "task": context.task_names[0],
                    "ok": True,
                    "elapsed_seconds": 1.0,
                    "parsed": {"tool_execution_count": 1, "tool_names": ["read"]},
                    "validation": {"ok": True},
                }
            ],
            "resource_metrics": [
                {"phase": "engine_startup", "process": context.profile, "rss_mb": 1.0, "ok": True}
            ],
            "ok": True,
        }

    monkeypatch.setattr("benchmarks.run_experiments.run_pair", fake_run_pair)

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    assert len(contexts) == 2
    assert contexts[0].profile == "baseline-hermes"
    assert contexts[1].profile == "baseline-hermes-bonus"
    assert contexts[1].served_model == "rapid-mlx-qwen3.5-4b-baseline-hermes"
    assert contexts[1].cache_namespace == "rapid-mlx-qwen3.5-4b-baseline-hermes-bonus"
    assert contexts[1].task_names == ("snake_game",)
    assert contexts[1].probe_names == ()
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    assert "bonus_tasks_triggered" in [record["record_type"] for record in analytics_records]
    bonus_started = [
        record
        for record in analytics_records
        if record["record_type"] == "profile_started" and record["profile"] == "baseline-hermes-bonus"
    ][0]
    assert bonus_started["served_model"] == "rapid-mlx-qwen3.5-4b-baseline-hermes"
    summary = json.loads((tmp_path / "summary" / "exp-run.json").read_text())
    assert [record["profile"] for record in summary["profile_scores"]] == [
        "baseline-hermes",
        "baseline-hermes-bonus",
    ]


def test_run_experiments_cleans_engine_cache_before_profiles(monkeypatch, tmp_path: Path):
    project_root = tmp_path / "project"
    report_root = tmp_path / "reports"
    stale_cache = project_root / ".cache" / "engines" / "stale-profile" / "home" / "cache.bin"
    model_cache = project_root / ".cache" / "huggingface" / "hub" / "model" / "weights.safetensors"
    omlx_base_path = project_root / ".cache" / "engines" / "omlx-profile"
    omlx_settings = omlx_base_path / "model_settings.json"
    stale_cache.parent.mkdir(parents=True)
    model_cache.parent.mkdir(parents=True)
    omlx_base_path.mkdir(parents=True)
    stale_cache.write_text("stale")
    model_cache.write_text("weights")
    omlx_settings.write_text('{"version": 1}\n')

    benchmark = replace(load_benchmark_config(Path("configs/engines.yml")), report_root=report_root)
    pair = next(pair for pair in benchmark.experiment_engine_model_pairs() if pair.engine.name == "omlx")
    profile = ExperimentProfile(name="omlx-profile", engine="omlx", command_overrides={})
    run = ExperimentRun(
        mode="omlx-smoke",
        profile=profile,
        pair=pair,
        engine=pair.engine,
        model=pair.model,
        served_model=pair.served_model,
        command=["omlx", "serve", "--base-path", ".cache/engines/omlx-profile"],
        cache_namespace="omlx-profile",
        probes=(),
        tasks=(),
    )
    fake_experiments = _FakeExperimentConfig([run])

    monkeypatch.setenv("PROJECT_ROOT", str(project_root))
    monkeypatch.setattr("benchmarks.run_experiments.load_benchmark_config", lambda path: benchmark)
    monkeypatch.setattr("benchmarks.run_experiments.load_experiment_config", lambda path: fake_experiments)
    monkeypatch.setattr("benchmarks.run_experiments.build_experiment_run_id", lambda mode: "exp-run")
    monkeypatch.setattr(
        "benchmarks.run_experiments.run_pair",
        lambda benchmark, pair, run_root, context: {
            "engine": "omlx",
            "model": pair.model.name,
            "profile": "omlx-profile",
            "served_model": pair.served_model,
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "cleanup": [],
            "failures": [],
            "api_results": [],
            "omp_results": [],
            "resource_metrics": [],
            "ok": True,
        },
    )

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "omlx-smoke"])

    assert exit_code == 0
    assert not stale_cache.exists()
    assert model_cache.read_text() == "weights"
    assert omlx_settings.read_text() == '{"version": 1}\n'
    analytics_records = [
        json.loads(line) for line in (report_root / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    cleanup_record = [record for record in analytics_records if record["record_type"] == "cache_cleanup"][0]
    assert cleanup_record["removed_count"] == 1
    assert cleanup_record["preserved"] == [str(omlx_settings)]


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


def test_run_experiments_marks_excessive_tool_loop_profiles_failed(monkeypatch, tmp_path: Path):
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
        probes=(),
        tasks=("fix_test_minimal",),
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
            "api_results": [],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "task": "fix_test_minimal",
                    "ok": True,
                    "elapsed_seconds": 290.0,
                    "parsed": {"tool_execution_count": 184, "tool_names": ["edit"] * 184},
                    "validation": {"ok": True},
                }
            ],
            "ok": True,
        },
    )

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    score = [record for record in analytics_records if record["record_type"] == "profile_score"][0]
    completed = [record for record in analytics_records if record["record_type"] == "profile_completed"][0]
    run_completed = [record for record in analytics_records if record["record_type"] == "run_completed"][0]
    assert score["ok"] is False
    assert completed["ok"] is False
    assert completed["failures"] == [
        "omp task fix_test_minimal tool loop: tool_execution_count 184 exceeded limit 32"
    ]
    assert run_completed["ok"] is False


def test_run_experiments_keeps_small_tool_overage_as_scored_warning(monkeypatch, tmp_path: Path):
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
        probes=(),
        tasks=("bash_fact",),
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
            "api_results": [],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "task": "bash_fact",
                    "ok": True,
                    "elapsed_seconds": 15.0,
                    "parsed": {"tool_execution_count": 5, "tool_names": ["bash"] * 5},
                    "validation": {"ok": True},
                }
            ],
            "ok": True,
        },
    )

    exit_code = main(["--config", "configs/engines.yml", "--experiments", "configs/experiments.yml", "--mode", "rapid-smoke"])

    assert exit_code == 0
    analytics_records = [
        json.loads(line) for line in (tmp_path / "raw" / "exp-run" / "analytics.jsonl").read_text().splitlines()
    ]
    score = [record for record in analytics_records if record["record_type"] == "profile_score"][0]
    completed = [record for record in analytics_records if record["record_type"] == "profile_completed"][0]
    run_completed = [record for record in analytics_records if record["record_type"] == "run_completed"][0]
    assert score["ok"] is True
    assert score["score"]["buckets"]["tool_behavior"] == 0.0
    assert completed["ok"] is True
    assert completed["failures"] == []
    assert run_completed["ok"] is True


def test_profile_failures_reports_fuzzy_tool_loop_only_for_failed_tasks():
    parsed = {
        "tool_execution_count": 7,
        "tool_names": ["edit"] * 7,
        "tool_loop_classifier": {
            "detected": True,
            "tool_name": "edit",
            "repeat_count": 3,
        },
    }

    assert _profile_failures(
        {
            "omp_results": [
                {
                    "task": "agentic_sequence",
                    "ok": True,
                    "parsed": parsed,
                    "validation": {"ok": True},
                }
            ]
        }
    ) == []

    assert _profile_failures(
        {
            "omp_results": [
                {
                    "task": "agentic_sequence",
                    "ok": False,
                    "parsed": parsed,
                    "validation": {"ok": False},
                }
            ]
        }
    ) == [
        "omp task agentic_sequence validation failed",
        "omp task agentic_sequence likely repeated failed edit tool call 3 times without progress",
    ]


class _FakeExperimentConfig:
    metric_weights = {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25}

    def __init__(self, runs):
        self._runs = runs

    def expand_runs(self, benchmark, mode):
        return self._runs
