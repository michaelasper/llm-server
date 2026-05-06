import json
import os
from pathlib import Path

from fastapi.testclient import TestClient

from benchmarks.analytics_db import ingest_run
from benchmarks.dashboard import create_app, dashboard_summary, list_runs, live_run_status, profile_detail


def test_dashboard_summary_lists_runs_and_top_profiles(tmp_path: Path):
    db_path = _sample_db(tmp_path)

    summary = dashboard_summary(db_path)
    runs = list_runs(db_path)

    assert summary["run_count"] == 1
    assert summary["record_count"] == 7
    assert summary["completed_count"] == 1
    assert summary["ok_count"] == 1
    assert summary["latest_run"]["run_id"] == "run-1"
    assert summary["top_profiles"][0]["profile"] == "profile-a"
    assert summary["top_profiles"][0]["score_total"] == 0.91
    assert runs[0]["mode"] == "smoke"


def test_profile_detail_projects_tasks_probes_resources_and_failures(tmp_path: Path):
    db_path = _sample_db(tmp_path)

    detail = profile_detail(db_path, "run-1", "profile-a")

    assert detail is not None
    assert detail["score"]["ok"] is True
    assert detail["tasks"] == [
        {
            "name": "read_value",
            "ok": True,
            "elapsed_seconds": 3.25,
            "tool_execution_count": 1,
            "tool_names": ["read"],
            "validation_ok": True,
            "final_text_excerpt": "delta-42",
            "error": None,
        }
    ]
    assert detail["api_probes"][0]["name"] == "chat_short"
    assert detail["api_probes"][0]["tokens_per_second"] == 42.5
    assert detail["resources"]["peak_rss_mb"] == 1234.5
    assert detail["failures"] == []


def test_dashboard_api_serves_html_and_json(tmp_path: Path):
    db_path = _sample_db(tmp_path)
    app = create_app(db_path, report_root=tmp_path / "reports")
    client = TestClient(app)

    html = client.get("/")
    summary = client.get("/api/summary")
    live = client.get("/api/live")
    run = client.get("/api/runs/run-1")
    profile = client.get("/api/runs/run-1/profiles/profile-a")

    assert html.status_code == 200
    assert "Benchmark Dashboard" in html.text
    assert "Live Run Progress" in html.text
    assert summary.json()["run_count"] == 1
    assert live.json()["run_id"] == "run-1"
    assert run.json()["profile_count"] == 1
    assert profile.json()["score"]["profile"] == "profile-a"


def test_live_run_status_tracks_current_task_from_raw_reports(tmp_path: Path):
    report_root = tmp_path / "reports"
    run_root = report_root / "raw" / "run-live"
    _write_live_run(run_root)

    status = live_run_status(report_root, run_id="run-live")

    assert status["available"] is True
    assert status["expected"] == 2
    assert status["started"] == 1
    assert status["running"] == 1
    assert status["pending"] == 1
    profile = status["profiles"][0]
    assert profile["current_task"] == "edit_json"
    assert profile["current_attempt"] == 2
    assert profile["probe_completed_count"] == 2
    assert [(task["name"], task["status"]) for task in profile["tasks"]] == [
        ("read_json_value", "ok"),
        ("edit_json", "running"),
        ("fix_test_minimal", "pending"),
    ]


def test_dashboard_api_serves_live_status_from_raw_reports(tmp_path: Path):
    report_root = tmp_path / "reports"
    _write_live_run(report_root / "raw" / "run-live")
    app = create_app(tmp_path / "benchmarks.sqlite", report_root=report_root)
    client = TestClient(app)

    response = client.get("/api/live")

    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "run-live"
    assert payload["profiles"][0]["current_phase"] == "edit_json attempt 2"


def test_dashboard_refresh_endpoint_indexes_report_root(tmp_path: Path):
    report_root = tmp_path / "reports"
    _write_run(report_root / "raw" / "run-1")
    db_path = tmp_path / "benchmarks.sqlite"
    app = create_app(db_path, report_root=report_root)
    client = TestClient(app)

    response = client.post("/api/refresh")

    assert response.status_code == 200
    assert response.json()["indexed_runs"] == 1
    assert client.get("/api/summary").json()["run_count"] == 1


def _sample_db(tmp_path: Path) -> Path:
    report_root = tmp_path / "reports"
    run_root = report_root / "raw" / "run-1"
    _write_run(run_root)
    db_path = tmp_path / "benchmarks.sqlite"
    ingest_run(db_path, run_root)
    return db_path


def _write_run(run_root: Path) -> None:
    run_root.mkdir(parents=True)
    records = [
        {
            "record_type": "run_started",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:00+00:00",
            "mode": "smoke",
        },
        {
            "record_type": "api_probe_result",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:01+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "probe": {
                "name": "chat_short",
                "ok": True,
                "elapsed_seconds": 1.5,
                "tokens_per_second": 42.5,
                "output_tokens": 64,
                "response_shape": "chat",
            },
        },
        {
            "record_type": "omp_task_result",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:02+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "task": "read_value",
            "result": {
                "ok": True,
                "elapsed_seconds": 3.25,
                "parsed": {
                    "tool_execution_count": 1,
                    "tool_names": ["read"],
                    "final_text": "delta-42",
                },
                "validation": {"ok": True},
            },
        },
        {
            "record_type": "resource_metric",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:03+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "metric": {
                "phase": "omp_tasks",
                "process": "vllm-mlx-profile-a",
                "rss_mb": 1234.5,
                "system_memory_mb": 262144,
            },
        },
        {
            "record_type": "profile_score",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:04+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "ok": True,
            "score": {
                "total": 0.91,
                "buckets": {
                    "reliability": 1.0,
                    "tool_behavior": 0.9,
                    "speed": 0.74,
                    "resource_behavior": 1.0,
                },
            },
        },
        {
            "record_type": "profile_completed",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:05+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "ok": True,
            "failures": [],
        },
        {
            "record_type": "run_completed",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:00:06+00:00",
            "ok": True,
        },
    ]
    run_root.joinpath("analytics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def _write_live_run(run_root: Path) -> None:
    run_root.mkdir(parents=True)
    records = [
        {
            "record_type": "run_started",
            "run_id": "run-live",
            "timestamp": "2026-05-05T21:00:00+00:00",
            "mode": "live-smoke",
            "run_count": 2,
        },
        {
            "record_type": "profile_started",
            "run_id": "run-live",
            "timestamp": "2026-05-05T21:00:01+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "served_model": "vllm-mlx-qwen-profile-a",
            "retry_attempts": 3,
            "probes": ["chat_short", "tool_required"],
            "tasks": ["read_json_value", "edit_json", "fix_test_minimal"],
        },
        {
            "record_type": "api_probe_result",
            "run_id": "run-live",
            "timestamp": "2026-05-05T21:00:02+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "probe": {
                "name": "chat_short",
                "ok": True,
                "elapsed_seconds": 1.25,
                "tokens_per_second": 31.0,
                "response_shape": "chat",
            },
        },
        {
            "record_type": "omp_task_result",
            "run_id": "run-live",
            "timestamp": "2026-05-05T21:00:03+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "task": "read_json_value",
            "result": {
                "ok": True,
                "elapsed_seconds": 4.0,
                "parsed": {"tool_execution_count": 1, "tool_names": ["read"]},
                "validation": {"ok": True},
            },
        },
    ]
    run_root.joinpath("analytics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    sessions_root = run_root / "omp-sessions"
    first = sessions_root / "vllm-mlx-qwen-profile-a-edit_json-attempt-1"
    second = sessions_root / "vllm-mlx-qwen-profile-a-edit_json-attempt-2"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    os.utime(first, (1_777_000_000, 1_777_000_000))
    os.utime(second, (1_777_000_100, 1_777_000_100))
