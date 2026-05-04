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
