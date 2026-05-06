from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


DEFAULT_REPORT_ROOT = Path("reports/benchmarks")
DEFAULT_DB_PATH = DEFAULT_REPORT_ROOT / "benchmarks.sqlite"


def ingest_run(db_path: Path, run_root: Path) -> dict[str, Any]:
    analytics_path = run_root / "analytics.jsonl"
    if not analytics_path.is_file():
        raise FileNotFoundError(f"No analytics.jsonl found under {run_root}")
    records = _read_jsonl(analytics_path)
    if not records:
        raise ValueError(f"No analytics records found in {analytics_path}")

    run_id = str(records[0].get("run_id") or run_root.name)
    started = _first_record(records, "run_started")
    completed = _last_record(records, "run_completed")
    mode = str((started or completed or {}).get("mode") or "")
    status = "completed" if completed else "in_progress"
    ok = _bool_or_none((completed or {}).get("ok")) if completed else None
    first_ts = str(records[0].get("timestamp") or "")
    last_ts = str(records[-1].get("timestamp") or "")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as db:
        _init_db(db)
        db.execute("delete from records where run_id = ?", (run_id,))
        db.execute(
            """
            insert into runs(run_id, mode, status, ok, first_timestamp, last_timestamp, raw_path)
            values (?, ?, ?, ?, ?, ?, ?)
            on conflict(run_id) do update set
                mode = excluded.mode,
                status = excluded.status,
                ok = excluded.ok,
                first_timestamp = excluded.first_timestamp,
                last_timestamp = excluded.last_timestamp,
                raw_path = excluded.raw_path
            """,
            (run_id, mode, status, ok, first_ts, last_ts, str(run_root)),
        )
        db.executemany(
            """
            insert into records(run_id, timestamp, record_type, engine, model, profile, payload_json)
            values (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    str(record.get("timestamp") or ""),
                    str(record.get("record_type") or "unknown"),
                    _optional_text(record.get("engine")),
                    _optional_text(record.get("model")),
                    _optional_text(record.get("profile")),
                    json.dumps(record, sort_keys=True),
                )
                for record in records
            ],
        )
    return {"run_id": run_id, "record_count": len(records)}


def ingest_report_root(db_path: Path, report_root: Path) -> list[dict[str, Any]]:
    raw_root = report_root / "raw"
    if not raw_root.is_dir():
        return []
    results = []
    for analytics_path in sorted(raw_root.glob("*/analytics.jsonl")):
        results.append(ingest_run(db_path, analytics_path.parent))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index benchmark analytics JSONL into SQLite.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--all", action="store_true", help="Index every run under report-root/raw.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.all:
        results = ingest_report_root(args.db, args.report_root)
    else:
        run_root = args.run_root or (args.report_root / "raw" / args.run_id if args.run_id else _latest_run_root(args.report_root))
        results = [ingest_run(args.db, run_root)]

    for result in results:
        print(f"Indexed {result['run_id']} ({result['record_count']} records)")
    print(f"SQLite: {args.db}")
    return 0


def _init_db(db: sqlite3.Connection) -> None:
    db.execute(
        """
        create table if not exists runs (
            run_id text primary key,
            mode text,
            status text not null,
            ok integer,
            first_timestamp text,
            last_timestamp text,
            raw_path text not null
        )
        """
    )
    db.execute(
        """
        create table if not exists records (
            id integer primary key autoincrement,
            run_id text not null references runs(run_id) on delete cascade,
            timestamp text,
            record_type text not null,
            engine text,
            model text,
            profile text,
            payload_json text not null
        )
        """
    )
    db.execute("create index if not exists idx_records_run_type on records(run_id, record_type)")
    db.execute("create index if not exists idx_records_profile on records(engine, model, profile)")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            records.append(value)
    return records


def _first_record(records: list[dict[str, Any]], record_type: str) -> dict[str, Any] | None:
    for record in records:
        if record.get("record_type") == record_type:
            return record
    return None


def _last_record(records: list[dict[str, Any]], record_type: str) -> dict[str, Any] | None:
    for record in reversed(records):
        if record.get("record_type") == record_type:
            return record
    return None


def _latest_run_root(report_root: Path) -> Path:
    candidates = [path.parent for path in (report_root / "raw").glob("*/analytics.jsonl")]
    if not candidates:
        raise FileNotFoundError(f"No experiment analytics found under {report_root / 'raw'}")
    return max(candidates, key=lambda path: ((path / "analytics.jsonl").stat().st_mtime, path.name))


def _optional_text(value: Any) -> str | None:
    return str(value) if value is not None else None


def _bool_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return 1 if bool(value) else 0


if __name__ == "__main__":
    raise SystemExit(main())
