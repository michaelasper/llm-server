import json
import sqlite3
from pathlib import Path

from benchmarks.analytics_db import ingest_report_root, ingest_run


def test_ingest_run_writes_run_summary_and_json_records(tmp_path: Path):
    run_root = tmp_path / "reports" / "raw" / "run-1"
    run_root.mkdir(parents=True)
    records = [
        {"record_type": "run_started", "run_id": "run-1", "timestamp": "2026-05-04T10:00:00+00:00", "mode": "smoke"},
        {
            "record_type": "profile_score",
            "run_id": "run-1",
            "timestamp": "2026-05-04T10:01:00+00:00",
            "engine": "vllm-mlx",
            "model": "qwen",
            "profile": "profile-a",
            "ok": True,
        },
        {"record_type": "run_completed", "run_id": "run-1", "timestamp": "2026-05-04T10:02:00+00:00", "ok": True},
    ]
    (run_root / "analytics.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n")
    db_path = tmp_path / "benchmarks.sqlite"

    result = ingest_run(db_path, run_root)

    assert result == {"run_id": "run-1", "record_count": 3}
    with sqlite3.connect(db_path) as db:
        run = db.execute("select run_id, mode, status, ok, raw_path from runs").fetchone()
        rows = db.execute("select record_type, profile, json_extract(payload_json, '$.ok') from records order by id").fetchall()
    assert run == ("run-1", "smoke", "completed", 1, str(run_root))
    assert rows == [
        ("run_started", None, None),
        ("profile_score", "profile-a", 1),
        ("run_completed", None, 1),
    ]


def test_ingest_report_root_indexes_all_runs(tmp_path: Path):
    report_root = tmp_path / "reports"
    for name in ("run-a", "run-b"):
        run_root = report_root / "raw" / name
        run_root.mkdir(parents=True)
        (run_root / "analytics.jsonl").write_text(
            json.dumps({"record_type": "run_started", "run_id": name, "timestamp": "2026-05-04T10:00:00+00:00"})
            + "\n"
        )

    results = ingest_report_root(report_root / "benchmarks.sqlite", report_root)

    assert [result["run_id"] for result in results] == ["run-a", "run-b"]
