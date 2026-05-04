import json
import os
from pathlib import Path

from benchmarks.status import build_status, main, render_status


def test_render_status_shows_progress_and_prompt_readiness(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    run_root = report_root / "raw" / "run-new"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            {
                "record_type": "run_started",
                "run_id": "run-new",
                "mode": "swiftlm-smoke",
                "run_count": 3,
                "timestamp": "2026-05-03T23:10:30+00:00",
            },
            {
                "record_type": "profile_started",
                "run_id": "run-new",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-baseline",
                "served_model": "served-baseline",
                "timestamp": "2026-05-03T23:10:31+00:00",
            },
            {
                "record_type": "profile_score",
                "run_id": "run-new",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-baseline",
                "served_model": "served-baseline",
                "ok": False,
                "score": {"total": 0.5, "buckets": {"reliability": 0.9}},
                "timestamp": "2026-05-03T23:16:30+00:00",
            },
            {
                "record_type": "profile_completed",
                "run_id": "run-new",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-baseline",
                "served_model": "served-baseline",
                "ok": False,
                "failures": ["omp task fix_test validation failed"],
                "timestamp": "2026-05-03T23:16:32+00:00",
            },
            {
                "record_type": "profile_started",
                "run_id": "run-new",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-thinking",
                "served_model": "served-thinking",
                "timestamp": "2026-05-03T23:16:33+00:00",
            },
        ],
    )

    text = render_status(build_status(report_root))

    assert "Run: run-new (swiftlm-smoke) 🔄 in_progress" in text
    assert "Progress: ✅ 1/3 completed · 🔄 1 running · ⏳ 1 pending · ❌ 1 failed" in text
    assert "Ready to send: ⏳ not yet" in text
    assert "❌ swiftlm / qwen3.5-4b / swiftlm-baseline score=0.5000" in text
    assert "failure: omp task fix_test validation failed" in text
    assert "🔄 swiftlm / qwen3.5-4b / swiftlm-thinking" in text
    assert "Analysis bundle: ⚠ missing/stale" in text


def test_status_never_reports_more_completed_than_expected(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    run_root = report_root / "raw" / "run-overcomplete"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            {
                "record_type": "run_started",
                "run_id": "run-overcomplete",
                "mode": "vllm-mlx-smoke",
                "run_count": 1,
                "timestamp": "2026-05-03T23:10:30+00:00",
            },
            {
                "record_type": "profile_started",
                "run_id": "run-overcomplete",
                "engine": "vllm-mlx",
                "model": "qwen3.5-4b",
                "profile": "first",
                "served_model": "served-first",
                "timestamp": "2026-05-03T23:10:31+00:00",
            },
            {
                "record_type": "profile_completed",
                "run_id": "run-overcomplete",
                "engine": "vllm-mlx",
                "model": "qwen3.5-4b",
                "profile": "first",
                "served_model": "served-first",
                "ok": True,
                "timestamp": "2026-05-03T23:10:32+00:00",
            },
            {
                "record_type": "profile_completed",
                "run_id": "run-overcomplete",
                "engine": "vllm-mlx",
                "model": "qwen3.5-4b",
                "profile": "second",
                "served_model": "served-second",
                "ok": True,
                "timestamp": "2026-05-03T23:10:33+00:00",
            },
            {
                "record_type": "run_completed",
                "run_id": "run-overcomplete",
                "mode": "vllm-mlx-smoke",
                "ok": True,
                "timestamp": "2026-05-03T23:10:34+00:00",
            },
        ],
    )

    text = render_status(build_status(report_root))

    assert "Progress: ✅ 2/2 completed · 🔄 0 running · ⏳ 0 pending · ❌ 0 failed" in text


def test_status_shows_startup_failure_detail_from_result_json(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    run_root = report_root / "raw" / "run-startup-failed"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            {
                "record_type": "run_started",
                "run_id": "run-startup-failed",
                "mode": "swiftlm-smoke",
                "run_count": 1,
                "timestamp": "2026-05-03T23:10:30+00:00",
            },
            {
                "record_type": "profile_started",
                "run_id": "run-startup-failed",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-baseline",
                "served_model": "served-baseline",
                "timestamp": "2026-05-03T23:10:31+00:00",
            },
            {
                "record_type": "profile_completed",
                "run_id": "run-startup-failed",
                "engine": "swiftlm",
                "model": "qwen3.5-4b",
                "profile": "swiftlm-baseline",
                "served_model": "served-baseline",
                "ok": False,
                "failures": ["startup failed"],
                "timestamp": "2026-05-03T23:10:32+00:00",
            },
        ],
    )
    _write_json(
        run_root / "swiftlm-qwen3.5-4b-swiftlm-baseline.json",
        {
            "failures": [
                {
                    "phase": "startup",
                    "detail": {"error": "port_in_use", "host": "127.0.0.1", "port": 8014},
                }
            ]
        },
    )

    text = render_status(build_status(report_root))

    assert "failure: startup failed: port_in_use 127.0.0.1:8014" in text


def test_status_cli_prints_latest_run(tmp_path: Path, capsys):
    report_root = tmp_path / "benchmarks"
    run_root = report_root / "raw" / "run-1"
    _write_jsonl(
        run_root / "analytics.jsonl",
        [
            {
                "record_type": "run_started",
                "run_id": "run-1",
                "mode": "rapid-smoke",
                "run_count": 1,
                "timestamp": "2026-05-03T23:10:30+00:00",
            }
        ],
    )

    exit_code = main(["--report-root", str(report_root), "--latest"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Run: run-1 (rapid-smoke) 🔄 in_progress" in output
    assert "Ready to send: ⏳ not yet" in output


def test_status_marks_fresh_analysis_prompt(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    run_root = report_root / "raw" / "run-1"
    analytics_path = run_root / "analytics.jsonl"
    prompt_path = report_root / "analysis" / "run-1.prompt.md"
    _write_jsonl(
        analytics_path,
        [
            {
                "record_type": "run_started",
                "run_id": "run-1",
                "mode": "rapid-smoke",
                "run_count": 1,
                "timestamp": "2026-05-03T23:10:30+00:00",
            },
            {
                "record_type": "profile_completed",
                "run_id": "run-1",
                "engine": "rapid-mlx",
                "model": "qwen3.5-4b",
                "profile": "baseline",
                "ok": True,
                "timestamp": "2026-05-03T23:11:30+00:00",
            },
        ],
    )
    prompt_path.parent.mkdir(parents=True)
    prompt_path.write_text("# prompt\n", encoding="utf-8")
    fresh_time = analytics_path.stat().st_mtime + 10
    os.utime(prompt_path, (fresh_time, fresh_time))

    text = render_status(build_status(report_root))

    assert "Ready to send: ✅ yes" in text
    assert f"Analysis bundle: ✅ {prompt_path}" in text


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
