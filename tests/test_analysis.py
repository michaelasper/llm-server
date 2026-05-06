import json
import os
from pathlib import Path

from benchmarks.analysis import (
    analyze_experiment_run,
    find_latest_experiment_run,
    main,
    render_analysis_prompt,
    write_analysis_outputs,
)


def test_analyze_experiment_run_summarizes_in_progress_profiles_without_large_output(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="rapid-smoke", run_count=2),
            _record(
                "profile_started",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-baseline",
                tasks=["read_value", "fix_test"],
                probes=["chat_short", "tool_shape"],
            ),
            _record(
                "api_probe_result",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-baseline",
                probe={
                    "name": "chat_short",
                    "ok": True,
                    "response_shape": "chat",
                    "status_code": 200,
                    "tokens_per_second": 50.0,
                },
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-baseline",
                task="fix_test",
                result={
                    "ok": False,
                    "exit_code": 0,
                    "elapsed_seconds": 125.0,
                    "stdout": "X" * 6000,
                    "stderr": "Y" * 6000,
                    "command": ["omp", "-p", "--mode=json"],
                    "parsed": {
                        "json_ok": True,
                        "tool_execution_count": 2,
                        "tool_names": ["read", "todo_write"],
                        "final_text": "Identified the bug but did not edit calculator.py.",
                    },
                    "validation": {
                        "ok": False,
                        "static_ok": False,
                        "final_text": "Identified the bug but did not edit calculator.py.",
                    },
                },
            ),
            _record(
                "profile_score",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-baseline",
                ok=False,
                score={"total": 0.61, "buckets": {"tool_behavior": 0.5, "speed": 0.4}},
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-baseline",
                ok=False,
                failures=["fix_test failed"],
            ),
            _record(
                "profile_started",
                run_id="run-1",
                profile="turboquant",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-turboquant",
            ),
        ],
    )

    analysis = analyze_experiment_run(run_root)

    assert analysis["run_id"] == "run-1"
    assert analysis["status"] == "in_progress"
    assert analysis["profile_counts"] == {"expected": 2, "started": 2, "completed": 1, "scored": 1}
    assert analysis["records_by_type"]["omp_task_result"] == 1
    assert analysis["rankings"]["overall"][0]["profile"] == "baseline"
    assert analysis["profiles"][0]["tasks"][0] == {
        "name": "fix_test",
        "ok": False,
        "exit_code": 0,
        "elapsed_seconds": 125.0,
        "validation_ok": False,
        "tool_execution_count": 2,
        "tool_names": ["read", "todo_write"],
        "final_text_excerpt": "Identified the bug but did not edit calculator.py.",
    }
    assert "fix_test failed" in analysis["failure_patterns"]["failed_tasks"][0]["failure"]
    encoded = json.dumps(analysis)
    assert "X" * 1000 not in encoded
    assert "Y" * 1000 not in encoded
    assert '"stdout"' not in encoded
    assert '"stderr"' not in encoded
    assert '"command"' not in encoded


def test_analyze_experiment_run_summarizes_assistant_turn_metrics(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="omlx-smoke", run_count=1),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="omlx-ssd-cache",
                engine="omlx",
                model="qwen3.6-27b-mlx-4bit",
                task="fix_test_minimal",
                result={
                    "ok": True,
                    "elapsed_seconds": 35.0,
                    "parsed": {
                        "tool_execution_count": 4,
                        "tool_names": ["read", "edit", "bash", "bash"],
                        "final_text": "1 passed",
                        "assistant_turn_count": 2,
                        "assistant_total_input_tokens": 22546,
                        "assistant_total_output_tokens": 57,
                        "assistant_cache_read_tokens": 22528,
                        "assistant_cache_write_tokens": 20480,
                        "assistant_turn_durations_ms": [9458, 959],
                        "assistant_ttft_ms": [1200, 501],
                    },
                    "validation": {"ok": True, "final_text": "1 passed"},
                },
            ),
        ],
    )

    task = analyze_experiment_run(run_root)["profiles"][0]["tasks"][0]

    assert task["assistant_turn_count"] == 2
    assert task["assistant_cache_read_tokens"] == 22528
    assert task["assistant_cache_write_tokens"] == 20480
    assert task["assistant_turn_duration_ms_p50"] == 5208.5
    assert task["assistant_turn_duration_ms_max"] == 9458
    assert task["assistant_ttft_ms_p50"] == 850.5


def test_analyze_experiment_run_preserves_retry_metadata_without_large_attempt_output(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="gemma-fast-retry-gate", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="vllm-gemma4-retry-ctx-32k",
                engine="vllm-mlx",
                model="gemma-4-31b-it-q4-k-m",
                served_model="gemma",
                retry_attempts=3,
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="vllm-gemma4-retry-ctx-32k",
                engine="vllm-mlx",
                model="gemma-4-31b-it-q4-k-m",
                served_model="gemma",
                task="read_json_value",
                result={
                    "ok": True,
                    "elapsed_seconds": 82.0,
                    "parsed": {"tool_execution_count": 1, "tool_names": ["read"], "final_text": "orchid-17"},
                    "validation": {"ok": True},
                    "retry": {
                        "enabled": True,
                        "attempts_requested": 3,
                        "attempts_used": 2,
                        "first_success_attempt": 2,
                        "failed_attempts": 1,
                        "total_elapsed_seconds": 82.0,
                        "time_to_success_seconds": 82.0,
                        "total_tool_execution_count": 1,
                    },
                    "attempts": [
                        {
                            "attempt": 1,
                            "ok": False,
                            "elapsed_seconds": 41.0,
                            "tool_execution_count": 0,
                            "validation": {"ok": False},
                            "final_text_excerpt": "X" * 1000,
                        },
                        {
                            "attempt": 2,
                            "ok": True,
                            "elapsed_seconds": 41.0,
                            "tool_execution_count": 1,
                            "tool_names": ["read"],
                            "validation": {"ok": True},
                            "final_text_excerpt": "orchid-17",
                        },
                    ],
                },
            ),
            _record(
                "omp_retry_result",
                run_id="run-1",
                profile="vllm-gemma4-retry-ctx-32k",
                engine="vllm-mlx",
                model="gemma-4-31b-it-q4-k-m",
                served_model="gemma",
                task="read_json_value",
                retry={"enabled": True, "attempts_requested": 3},
                attempts=[],
            ),
        ],
    )

    analysis = analyze_experiment_run(run_root)
    task = analysis["profiles"][0]["tasks"][0]

    assert analysis["records_by_type"]["omp_retry_result"] == 1
    assert task["retry"]["attempts_requested"] == 3
    assert task["retry"]["first_success_attempt"] == 2
    assert task["attempts"][0]["validation_ok"] is False
    assert task["attempts"][1]["tool_names"] == ["read"]
    assert "X" * 500 not in json.dumps(analysis)


def test_analyze_experiment_run_synthesizes_profile_failures_from_child_results(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="rapid-smoke", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="stream-interval-8",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-stream",
            ),
            _record(
                "api_probe_result",
                run_id="run-1",
                profile="stream-interval-8",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-stream",
                probe={"name": "tool_shape", "ok": False, "error": "plain text response"},
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="stream-interval-8",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-stream",
                task="read_value",
                result={
                    "ok": False,
                    "parsed": {"tool_execution_count": 0, "tool_names": [], "final_text": "delta-42"},
                    "validation": {"ok": False, "reason": "no read tool"},
                },
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="stream-interval-8",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                served_model="rapid-stream",
                ok=False,
                failures=[],
            ),
            _record("run_completed", run_id="run-1", mode="rapid-smoke", ok=False),
        ],
    )

    analysis = analyze_experiment_run(run_root)

    failed_profile = analysis["failure_patterns"]["failed_profiles"][0]
    assert failed_profile["profile"] == "stream-interval-8"
    assert failed_profile["failures"] == [
        "api probe tool_shape failed",
        "omp task read_value validation failed",
        "omp task read_value used no tools",
    ]


def test_analyze_experiment_run_classifies_omp_context_limit_failures(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="omlx-smoke", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="omlx-no-cache",
                engine="omlx",
                model="qwen3.5-4b",
                served_model="Qwen3.5-4B-MLX-4bit",
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="omlx-no-cache",
                engine="omlx",
                model="qwen3.5-4b",
                served_model="Qwen3.5-4B-MLX-4bit",
                task="read_value",
                result={
                    "ok": False,
                    "stdout": "errorMessage: 400 Prompt too long: 22003 tokens exceeds max context window of 8192 tokens",
                    "parsed": {"tool_execution_count": 0, "tool_names": [], "final_text": ""},
                    "validation": {"ok": False},
                },
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="omlx-no-cache",
                engine="omlx",
                model="qwen3.5-4b",
                served_model="Qwen3.5-4B-MLX-4bit",
                ok=False,
                failures=["omp task read_value validation failed", "omp task read_value used no tools"],
            ),
            _record("run_completed", run_id="run-1", mode="omlx-smoke", ok=False),
        ],
    )

    analysis = analyze_experiment_run(run_root)

    context_limit = analysis["failure_patterns"]["context_limit_tasks"][0]
    assert context_limit["failure"].startswith("Prompt too long: 22003 tokens exceeds max context window")
    assert analysis["failure_patterns"]["low_tool_tasks"] == []
    failed_profile = analysis["failure_patterns"]["failed_profiles"][0]
    assert failed_profile["failures"][0].startswith("omp task read_value context limit: Prompt too long")
    assert "omp task read_value used no tools" in failed_profile["failures"]


def test_render_analysis_prompt_contains_evidence_guidance_and_rankings(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="rapid-smoke", run_count=1),
            _record("run_completed", run_id="run-1", mode="rapid-smoke", ok=True),
            _record(
                "profile_score",
                run_id="run-1",
                profile="baseline",
                engine="rapid-mlx",
                model="qwen3.5-4b",
                score={"total": 0.91, "buckets": {"tool_behavior": 1.0}},
                ok=True,
            ),
        ],
    )

    prompt = render_analysis_prompt(analyze_experiment_run(run_root))

    assert "run-1" in prompt
    assert "baseline" in prompt
    assert "Use only the evidence in this analysis bundle" in prompt
    assert "Do not overfit" in prompt
    assert "Top Overall Profiles" in prompt


def test_rankings_prioritize_promotable_profiles_over_failed_higher_scores(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="vllm-mlx-large-gate", run_count=2),
            _record(
                "profile_score",
                run_id="run-1",
                profile="failed-fast",
                engine="vllm-mlx",
                model="qwen3.6-27b-mlx-4bit",
                score={"total": 0.99, "buckets": {"reliability": 0.9}},
                ok=False,
            ),
            _record(
                "profile_score",
                run_id="run-1",
                profile="passes-gate",
                engine="vllm-mlx",
                model="qwen3.6-27b-mlx-4bit",
                score={"total": 0.81, "buckets": {"reliability": 1.0}},
                ok=True,
            ),
        ],
    )

    analysis = analyze_experiment_run(run_root)
    prompt = render_analysis_prompt(analysis)

    assert analysis["rankings"]["overall"][0]["profile"] == "passes-gate"
    assert analysis["rankings"]["overall"][0]["promotable"] is True
    assert analysis["rankings"]["overall"][1]["profile"] == "failed-fast"
    assert analysis["rankings"]["overall"][1]["promotable"] is False
    assert "| Promotable |" in prompt


def test_analyze_experiment_run_flags_excessive_tool_loop_tasks(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="omlx-large-gate", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="omlx-qwen-a3b-ssd-cache-ctx-200k",
                engine="omlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="Qwen3.6-35B-A3B-4bit",
                tasks=["fix_test_minimal"],
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="omlx-qwen-a3b-ssd-cache-ctx-200k",
                engine="omlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="Qwen3.6-35B-A3B-4bit",
                task="fix_test_minimal",
                result={
                    "ok": True,
                    "elapsed_seconds": 290.0,
                    "parsed": {"tool_execution_count": 184, "tool_names": ["edit"] * 182 + ["write", "bash"]},
                    "validation": {"ok": True, "final_text": "1 passed"},
                },
            ),
            _record(
                "profile_score",
                run_id="run-1",
                profile="omlx-qwen-a3b-ssd-cache-ctx-200k",
                engine="omlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="Qwen3.6-35B-A3B-4bit",
                ok=True,
                score={"total": 0.92, "buckets": {"tool_behavior": 1.0}},
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="omlx-qwen-a3b-ssd-cache-ctx-200k",
                engine="omlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="Qwen3.6-35B-A3B-4bit",
                ok=True,
                failures=[],
            ),
            _record("run_completed", run_id="run-1", mode="omlx-large-gate", ok=True),
        ],
    )

    analysis = analyze_experiment_run(run_root)

    tool_loop = analysis["failure_patterns"]["tool_loop_tasks"][0]
    assert tool_loop["task"] == "fix_test_minimal"
    assert tool_loop["failure"] == "tool_execution_count 184 exceeded limit 32"
    assert analysis["rankings"]["overall"][0]["promotable"] is False
    failed_profile = analysis["failure_patterns"]["failed_profiles"][0]
    assert failed_profile["failures"] == ["omp task fix_test_minimal tool loop: tool_execution_count 184 exceeded limit 32"]


def test_analyze_experiment_run_reports_small_tool_overage_as_warning(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="mlx-decision-stack", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                tasks=["bash_fact"],
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                task="bash_fact",
                result={
                    "ok": True,
                    "elapsed_seconds": 15.0,
                    "parsed": {"tool_execution_count": 5, "tool_names": ["bash"] * 5},
                    "validation": {"ok": True, "final_text": "18"},
                },
            ),
            _record(
                "profile_score",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                ok=True,
                score={"total": 0.91, "buckets": {"tool_behavior": 0.92}},
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                ok=True,
                failures=[],
            ),
            _record("run_completed", run_id="run-1", mode="mlx-decision-stack", ok=True),
        ],
    )

    analysis = analyze_experiment_run(run_root)
    prompt = render_analysis_prompt(analysis)

    warning = analysis["failure_patterns"]["tool_overuse_tasks"][0]
    assert warning["task"] == "bash_fact"
    assert warning["failure"] == "tool_execution_count 5 exceeded efficiency target 4"
    assert analysis["failure_patterns"]["failed_profiles"] == []
    assert analysis["rankings"]["overall"][0]["promotable"] is True
    assert "tool-overuse" in prompt


def test_analyze_experiment_run_reclassifies_legacy_small_tool_overage_failure(tmp_path: Path):
    run_root = tmp_path / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="mlx-decision-stack", run_count=1),
            _record(
                "profile_started",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                tasks=["bash_fact"],
            ),
            _record(
                "omp_task_result",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                task="bash_fact",
                result={
                    "ok": True,
                    "elapsed_seconds": 15.0,
                    "parsed": {"tool_execution_count": 5, "tool_names": ["bash"] * 5},
                    "validation": {"ok": True, "final_text": "18"},
                },
            ),
            _record(
                "profile_score",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                ok=False,
                score={"total": 0.91, "buckets": {"tool_behavior": 0.92}},
            ),
            _record(
                "profile_completed",
                run_id="run-1",
                profile="vllm-qwen-a3b-prefill-4096-ctx-200k",
                engine="vllm-mlx",
                model="qwen3.6-35b-a3b-mlx-4bit",
                served_model="qwen-a3b-200k",
                ok=False,
                failures=["omp task bash_fact tool loop: tool_execution_count 5 exceeded limit 4"],
            ),
        ],
    )

    analysis = analyze_experiment_run(run_root)

    assert analysis["profiles"][0]["ok"] is True
    assert analysis["profiles"][0]["failures"] == []
    assert analysis["failure_patterns"]["failed_profiles"] == []
    assert analysis["failure_patterns"]["tool_overuse_tasks"][0]["task"] == "bash_fact"
    assert analysis["rankings"]["overall"][0]["promotable"] is True


def test_write_analysis_outputs_creates_json_and_prompt_files(tmp_path: Path):
    run_root = tmp_path / "benchmarks" / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="rapid-smoke", run_count=1),
            _record("run_completed", run_id="run-1", mode="rapid-smoke", ok=True),
        ],
    )

    outputs = write_analysis_outputs(run_root)

    json_path = Path(outputs["json"])
    prompt_path = Path(outputs["prompt"])
    assert json_path == tmp_path / "benchmarks" / "analysis" / "run-1.analysis.json"
    assert prompt_path == tmp_path / "benchmarks" / "analysis" / "run-1.prompt.md"
    assert json.loads(json_path.read_text())["run_id"] == "run-1"
    assert "run-1" in prompt_path.read_text()


def test_find_latest_experiment_run_uses_analytics_mtime(tmp_path: Path):
    old_path = tmp_path / "raw" / "local-llm-experiment-rapid-smoke-20260503-100000" / "analytics.jsonl"
    new_path = tmp_path / "raw" / "local-llm-experiment-rapid-smoke-20260503-110000" / "analytics.jsonl"
    _write_jsonl(old_path, [_record("run_started", run_id="old")])
    _write_jsonl(new_path, [_record("run_started", run_id="new")])
    os.utime(old_path, (1, 1))
    os.utime(new_path, (2, 2))

    assert find_latest_experiment_run(tmp_path) == new_path.parent


def test_analysis_cli_defaults_to_latest_run(tmp_path: Path, capsys):
    run_root = tmp_path / "raw" / "local-llm-experiment-rapid-smoke-20260503-110000"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            _record("run_started", run_id="run-1", mode="rapid-smoke", run_count=1),
            _record("run_completed", run_id="run-1", mode="rapid-smoke", ok=True),
        ],
    )

    exit_code = main(["--report-root", str(tmp_path), "--latest"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "run-1" in output
    assert (tmp_path / "analysis" / "run-1.analysis.json").is_file()
    assert (tmp_path / "analysis" / "run-1.prompt.md").is_file()


def _record(record_type: str, **fields):
    return {
        "schema_version": 1,
        "record_type": record_type,
        "timestamp": "2026-05-03T20:00:00+00:00",
        **fields,
    }


def _write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n", encoding="utf-8")
