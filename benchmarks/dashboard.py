from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from benchmarks.analytics_db import DEFAULT_DB_PATH, DEFAULT_REPORT_ROOT, ingest_report_root


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def create_app(
    db_path: Path = DEFAULT_DB_PATH,
    *,
    report_root: Path = DEFAULT_REPORT_ROOT,
    refresh_on_start: bool = False,
) -> FastAPI:
    if refresh_on_start:
        ingest_report_root(db_path, report_root)

    app = FastAPI(title="Benchmark Dashboard")
    app.state.db_path = db_path
    app.state.report_root = report_root

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "db_path": str(app.state.db_path), "db_exists": app.state.db_path.is_file()}

    @app.get("/api/summary")
    def api_summary() -> dict[str, Any]:
        return dashboard_summary(app.state.db_path)

    @app.get("/api/runs")
    def api_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        return {"runs": list_runs(app.state.db_path, limit=limit)}

    @app.get("/api/runs/{run_id}")
    def api_run(run_id: str) -> dict[str, Any]:
        run = run_detail(app.state.db_path, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return run

    @app.get("/api/runs/{run_id}/profiles")
    def api_run_profiles(run_id: str) -> dict[str, Any]:
        if get_run(app.state.db_path, run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return {"profiles": profile_scores(app.state.db_path, run_id=run_id)}

    @app.get("/api/runs/{run_id}/profiles/{profile:path}")
    def api_profile(run_id: str, profile: str) -> dict[str, Any]:
        detail = profile_detail(app.state.db_path, run_id, profile)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Profile not found: {profile}")
        return detail

    @app.get("/api/live")
    def api_live() -> dict[str, Any]:
        try:
            return live_run_status(app.state.report_root)
        except FileNotFoundError:
            return {"available": False, "run_id": None, "profiles": []}

    @app.get("/api/live/{run_id}")
    def api_live_run(run_id: str) -> dict[str, Any]:
        try:
            return live_run_status(app.state.report_root, run_id=run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from None

    @app.post("/api/refresh")
    def api_refresh() -> dict[str, Any]:
        results = ingest_report_root(app.state.db_path, app.state.report_root)
        return {"indexed_runs": len(results), "results": results}

    return app


def dashboard_summary(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {
            "db_path": str(db_path),
            "db_exists": False,
            "run_count": 0,
            "record_count": 0,
            "completed_count": 0,
            "ok_count": 0,
            "latest_run": None,
            "top_profiles": [],
        }

    with _connect(db_path) as db:
        run_count = _scalar_int(db, "select count(*) from runs")
        record_count = _scalar_int(db, "select count(*) from records")
        completed_count = _scalar_int(db, "select count(*) from runs where status = 'completed'")
        ok_count = _scalar_int(db, "select count(*) from runs where ok = 1")
        latest = db.execute(
            """
            select run_id, mode, status, ok, first_timestamp, last_timestamp, raw_path
            from runs
            order by first_timestamp desc, run_id desc
            limit 1
            """
        ).fetchone()

    return {
        "db_path": str(db_path),
        "db_exists": True,
        "run_count": run_count,
        "record_count": record_count,
        "completed_count": completed_count,
        "ok_count": ok_count,
        "latest_run": _run_row(latest) if latest else None,
        "top_profiles": profile_scores(db_path, limit=10),
    }


def list_runs(db_path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    with _connect(db_path) as db:
        rows = db.execute(
            """
            select run_id, mode, status, ok, first_timestamp, last_timestamp, raw_path
            from runs
            order by first_timestamp desc, run_id desc
            limit ?
            """,
            (limit,),
        ).fetchall()
    return [_run_row(row) for row in rows]


def get_run(db_path: Path, run_id: str) -> dict[str, Any] | None:
    if not db_path.is_file():
        return None
    with _connect(db_path) as db:
        row = db.execute(
            """
            select run_id, mode, status, ok, first_timestamp, last_timestamp, raw_path
            from runs
            where run_id = ?
            """,
            (run_id,),
        ).fetchone()
    return _run_row(row) if row else None


def run_detail(db_path: Path, run_id: str) -> dict[str, Any] | None:
    run = get_run(db_path, run_id)
    if run is None:
        return None
    with _connect(db_path) as db:
        counts = {
            row["record_type"]: row["count"]
            for row in db.execute(
                "select record_type, count(*) as count from records where run_id = ? group by record_type",
                (run_id,),
            ).fetchall()
        }
    profiles = profile_scores(db_path, run_id=run_id)
    failures = [profile for profile in profiles if not profile.get("ok")]
    return {
        **run,
        "record_counts": counts,
        "profile_count": len(profiles),
        "failed_profile_count": len(failures),
        "profiles": profiles,
    }


def profile_scores(db_path: Path, *, run_id: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    sql = "select run_id, timestamp, payload_json from records where record_type = 'profile_score'"
    params: list[Any] = []
    if run_id:
        sql += " and run_id = ?"
        params.append(run_id)
    sql += " order by timestamp desc, id desc"
    with _connect(db_path) as db:
        rows = db.execute(sql, params).fetchall()

    profiles = [_profile_score_row(row["run_id"], row["timestamp"], _json(row["payload_json"])) for row in rows]
    profiles.sort(
        key=lambda profile: (
            profile.get("ok") is True,
            _float(profile.get("score_total"), default=-1.0),
            str(profile.get("timestamp") or ""),
        ),
        reverse=True,
    )
    return profiles[:limit] if limit is not None else profiles


def profile_detail(db_path: Path, run_id: str, profile: str) -> dict[str, Any] | None:
    scores = [item for item in profile_scores(db_path, run_id=run_id) if item.get("profile") == profile]
    if not scores:
        return None
    with _connect(db_path) as db:
        records = [
            _json(row["payload_json"])
            for row in db.execute(
                """
                select payload_json
                from records
                where run_id = ? and profile = ?
                order by timestamp, id
                """,
                (run_id, profile),
            ).fetchall()
        ]
    return {
        "score": scores[0],
        "api_probes": [_api_probe(record) for record in records if record.get("record_type") == "api_probe_result"],
        "tasks": [_task_result(record) for record in records if record.get("record_type") == "omp_task_result"],
        "resources": _resource_summary(records),
        "failures": _profile_failures(records),
    }


def live_run_status(report_root: Path, *, run_id: str | None = None) -> dict[str, Any]:
    run_root = _live_run_root(report_root, run_id=run_id)
    analytics_path = run_root / "analytics.jsonl"
    records = _read_jsonl(analytics_path)
    if not records:
        raise FileNotFoundError(f"No analytics records found under {run_root}")

    run_started = _first_record(records, "run_started")
    run_completed = _last_record(records, "run_completed")
    profiles = _live_profiles(records, run_root)
    expected = int((run_started or {}).get("run_count") or len(profiles))
    completed = sum(1 for profile in profiles if profile.get("status") == "completed")
    running = sum(1 for profile in profiles if profile.get("status") in {"running", "scored"})
    failed = sum(1 for profile in profiles if profile.get("ok") is False and profile.get("status") == "completed")
    return {
        "available": True,
        "run_id": str((run_started or records[0]).get("run_id") or run_root.name),
        "mode": (run_started or run_completed or {}).get("mode"),
        "status": "completed" if run_completed else "in_progress",
        "ok": _bool(run_completed.get("ok")) if run_completed else None,
        "expected": expected,
        "started": len(profiles),
        "completed": completed,
        "running": running,
        "pending": max(0, expected - len(profiles)),
        "failed": failed,
        "first_timestamp": records[0].get("timestamp"),
        "last_timestamp": records[-1].get("timestamp"),
        "raw_path": str(run_root),
        "analytics_path": str(analytics_path),
        "profiles": profiles,
    }


def _live_run_root(report_root: Path, *, run_id: str | None) -> Path:
    raw_root = report_root / "raw"
    if run_id:
        run_root = raw_root / run_id
        if (run_root / "analytics.jsonl").is_file():
            return run_root
        raise FileNotFoundError(f"No analytics.jsonl found for {run_id}")

    if not raw_root.is_dir():
        raise FileNotFoundError(f"No benchmark raw report directory found under {report_root}")
    candidates = [path.parent for path in raw_root.glob("*/analytics.jsonl")]
    if not candidates:
        raise FileNotFoundError(f"No analytics.jsonl files found under {raw_root}")
    return max(candidates, key=lambda path: ((path / "analytics.jsonl").stat().st_mtime, path.name))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _first_record(records: list[dict[str, Any]], record_type: str) -> dict[str, Any] | None:
    return next((record for record in records if record.get("record_type") == record_type), None)


def _last_record(records: list[dict[str, Any]], record_type: str) -> dict[str, Any] | None:
    return next((record for record in reversed(records) if record.get("record_type") == record_type), None)


def _live_profiles(records: list[dict[str, Any]], run_root: Path) -> list[dict[str, Any]]:
    profiles: dict[tuple[str, str, str], dict[str, Any]] = {}
    order: list[tuple[str, str, str]] = []
    for record in records:
        record_type = record.get("record_type")
        if record_type not in {
            "profile_started",
            "process_result",
            "api_probe_result",
            "omp_task_result",
            "omp_retry_result",
            "profile_score",
            "profile_completed",
            "resource_metric",
        }:
            continue
        profile = _live_profile(profiles, order, record)
        if record_type == "profile_started":
            profile["status"] = "running"
            profile["started_at"] = record.get("timestamp")
            profile["served_model"] = record.get("served_model")
            profile["cache_namespace"] = record.get("cache_namespace")
            profile["context_window"] = record.get("context_window")
            profile["request_timeout_seconds"] = record.get("request_timeout_seconds")
            profile["retry_attempts"] = record.get("retry_attempts")
            profile["probes_requested"] = _string_values(record.get("probes"))
            profile["tasks_requested"] = _string_values(record.get("tasks"))
            profile["fail_fast_probes"] = _string_values(record.get("fail_fast_probes"))
            profile["fail_fast_tasks"] = _string_values(record.get("fail_fast_tasks"))
        elif record_type == "process_result":
            profile["processes"].append(_process_result(record))
        elif record_type == "api_probe_result":
            probe = _api_probe(record)
            name = probe.get("name")
            if name:
                profile["api_probe_results"][name] = probe
        elif record_type in {"omp_task_result", "omp_retry_result"}:
            task = _task_result(record)
            name = task.get("name")
            if name:
                existing = profile["task_results"].get(name)
                profile["task_results"][name] = _merge_task_results(existing, task)
        elif record_type == "profile_score":
            profile["score"] = _profile_score_row(str(record.get("run_id") or ""), str(record.get("timestamp") or ""), record)
            profile["ok"] = _bool(record.get("ok"))
            if profile.get("status") != "completed":
                profile["status"] = "scored"
        elif record_type == "profile_completed":
            profile["status"] = "completed"
            profile["ok"] = _bool(record.get("ok"))
            profile["completed_at"] = record.get("timestamp")
            failures = record.get("failures")
            profile["failures"] = [str(value) for value in failures] if isinstance(failures, list) else []
        elif record_type == "resource_metric":
            metric = record.get("metric") if isinstance(record.get("metric"), dict) else {}
            rss = _float(metric.get("rss_mb"), default=None)
            if rss is not None and (profile.get("peak_rss_mb") is None or rss > profile["peak_rss_mb"]):
                profile["peak_rss_mb"] = _round(rss)

    live_profiles: list[dict[str, Any]] = []
    for key in order:
        profile = profiles[key]
        _enrich_live_profile(profile, _profile_session_attempts(run_root, profile))
        live_profiles.append(profile)
    return live_profiles


def _live_profile(
    profiles: dict[tuple[str, str, str], dict[str, Any]],
    order: list[tuple[str, str, str]],
    record: dict[str, Any],
) -> dict[str, Any]:
    engine = str(record.get("engine") or "unknown")
    model = str(record.get("model") or "unknown")
    profile_name = str(record.get("profile") or "unknown")
    key = (engine, model, profile_name)
    if key not in profiles:
        profiles[key] = {
            "engine": engine,
            "model": model,
            "profile": profile_name,
            "served_model": record.get("served_model"),
            "status": "observed",
            "ok": None,
            "score": None,
            "started_at": None,
            "completed_at": None,
            "cache_namespace": None,
            "context_window": None,
            "request_timeout_seconds": None,
            "retry_attempts": None,
            "probes_requested": [],
            "tasks_requested": [],
            "fail_fast_probes": [],
            "fail_fast_tasks": [],
            "api_probe_results": {},
            "task_results": {},
            "processes": [],
            "failures": [],
            "peak_rss_mb": None,
        }
        order.append(key)
    return profiles[key]


def _process_result(record: dict[str, Any]) -> dict[str, Any]:
    health = record.get("health") if isinstance(record.get("health"), dict) else {}
    cleanup = record.get("cleanup") if isinstance(record.get("cleanup"), dict) else {}
    return {
        "process": record.get("process"),
        "ok": _bool(health.get("ok")),
        "health_elapsed_seconds": _round(health.get("elapsed_seconds")),
        "returncode": cleanup.get("returncode"),
        "forced": _bool(cleanup.get("forced")),
    }


def _merge_task_results(existing: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    if existing is None:
        return incoming
    merged = {**existing, **{key: value for key, value in incoming.items() if value is not None}}
    if existing.get("attempts") and not incoming.get("attempts"):
        merged["attempts"] = existing["attempts"]
    elif incoming.get("attempts") and not existing.get("attempts"):
        merged["attempts"] = incoming["attempts"]
    elif incoming.get("attempts"):
        merged["attempts"] = incoming["attempts"]
    if existing.get("retry") and not incoming.get("retry"):
        merged["retry"] = existing["retry"]
    return merged


def _profile_session_attempts(run_root: Path, profile: dict[str, Any]) -> list[dict[str, Any]]:
    sessions_root = run_root / "omp-sessions"
    if not sessions_root.is_dir():
        return []
    run_name = _profile_run_name(profile)
    prefix = f"{run_name}-"
    attempts: list[dict[str, Any]] = []
    for path in sessions_root.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        suffix = path.name[len(prefix) :]
        if "-attempt-" not in suffix:
            continue
        task_name, attempt_text = suffix.rsplit("-attempt-", 1)
        try:
            attempt = int(attempt_text)
        except ValueError:
            continue
        stat = path.stat()
        attempts.append(
            {
                "task": task_name,
                "attempt": attempt,
                "session_dir": str(path),
                "mtime": stat.st_mtime,
            }
        )
    attempts.sort(key=lambda item: (str(item["task"]), int(item["attempt"])))
    return attempts


def _profile_run_name(profile: dict[str, Any]) -> str:
    return "-".join(
        str(profile.get(key) or "")
        for key in ("engine", "model", "profile")
        if str(profile.get(key) or "")
    )


def _enrich_live_profile(profile: dict[str, Any], sessions: list[dict[str, Any]]) -> None:
    task_results = profile.pop("task_results")
    api_probe_results = profile.pop("api_probe_results")
    session_tasks = [str(session["task"]) for session in sessions]
    task_names = _dedupe([*profile.get("tasks_requested", []), *task_results.keys(), *session_tasks])
    probe_names = _dedupe([*profile.get("probes_requested", []), *api_probe_results.keys()])
    latest_session = max(sessions, key=lambda item: float(item["mtime"]), default=None)

    tasks: list[dict[str, Any]] = []
    for task_name in task_names:
        task_sessions = [session for session in sessions if session["task"] == task_name]
        result = task_results.get(task_name)
        if result:
            task = {**result, "status": "ok" if result.get("ok") else "failed"}
        elif task_sessions:
            latest_task_session = max(task_sessions, key=lambda item: (int(item["attempt"]), float(item["mtime"])))
            is_current = latest_session is not None and latest_task_session["session_dir"] == latest_session["session_dir"]
            task = {
                "name": task_name,
                "ok": None,
                "status": "running" if profile.get("status") in {"running", "scored"} and is_current else "started",
                "attempt": latest_task_session["attempt"],
                "session_dir": latest_task_session["session_dir"],
                "attempts_seen": len(task_sessions),
            }
        else:
            task = {"name": task_name, "ok": None, "status": "pending"}
        tasks.append(task)

    probes: list[dict[str, Any]] = []
    sessions_started = bool(sessions)
    for index, probe_name in enumerate(probe_names):
        probe = api_probe_results.get(probe_name)
        if probe:
            probes.append({**probe, "status": "ok" if probe.get("ok") else "failed"})
        elif sessions_started:
            probes.append({"name": probe_name, "ok": None, "status": "done_unflushed"})
        elif profile.get("status") in {"running", "scored"} and index == 0:
            probes.append({"name": probe_name, "ok": None, "status": "running"})
        else:
            probes.append({"name": probe_name, "ok": None, "status": "pending"})

    current_task = None
    current_attempt = None
    if profile.get("status") in {"running", "scored"} and latest_session is not None:
        current_task = latest_session["task"]
        current_attempt = latest_session["attempt"]

    if profile.get("status") == "completed":
        current_phase = "completed"
    elif current_task:
        current_phase = f"{current_task} attempt {current_attempt}"
    elif profile.get("status") in {"running", "scored"}:
        current_phase = "startup / api probes"
    else:
        current_phase = "pending"

    completed_tasks = sum(1 for task in tasks if task.get("status") in {"ok", "failed"})
    failed_tasks = sum(1 for task in tasks if task.get("status") == "failed")
    profile.update(
        {
            "current_phase": current_phase,
            "current_task": current_task,
            "current_attempt": current_attempt,
            "api_probes": probes,
            "tasks": tasks,
            "probe_total_count": len(probes),
            "probe_completed_count": sum(1 for probe in probes if probe.get("status") in {"ok", "failed", "done_unflushed"}),
            "probe_failed_count": sum(1 for probe in probes if probe.get("status") == "failed"),
            "task_total_count": len(tasks),
            "task_started_count": sum(1 for task in tasks if task.get("status") != "pending"),
            "task_completed_count": completed_tasks,
            "task_failed_count": failed_tasks,
        }
    )


def _dedupe(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _string_values(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item is not None]


def _connect(db_path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    return db


def _scalar_int(db: sqlite3.Connection, sql: str) -> int:
    value = db.execute(sql).fetchone()[0]
    return int(value or 0)


def _run_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "mode": row["mode"],
        "status": row["status"],
        "ok": _bool(row["ok"]),
        "first_timestamp": row["first_timestamp"],
        "last_timestamp": row["last_timestamp"],
        "raw_path": row["raw_path"],
    }


def _profile_score_row(run_id: str, timestamp: str, payload: dict[str, Any]) -> dict[str, Any]:
    score = payload.get("score") if isinstance(payload.get("score"), dict) else {}
    buckets = score.get("buckets") if isinstance(score.get("buckets"), dict) else {}
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "engine": payload.get("engine"),
        "model": payload.get("model"),
        "profile": payload.get("profile"),
        "served_model": payload.get("served_model"),
        "ok": _bool(payload.get("ok")),
        "score_total": _round(score.get("total")),
        "reliability": _round(buckets.get("reliability")),
        "tool_behavior": _round(buckets.get("tool_behavior")),
        "speed": _round(buckets.get("speed")),
        "resource_behavior": _round(buckets.get("resource_behavior")),
    }


def _api_probe(record: dict[str, Any]) -> dict[str, Any]:
    probe = record.get("probe") if isinstance(record.get("probe"), dict) else {}
    return {
        "name": probe.get("name"),
        "ok": _bool(probe.get("ok")),
        "elapsed_seconds": _round(probe.get("elapsed_seconds")),
        "tokens_per_second": _round(probe.get("tokens_per_second")),
        "output_tokens": probe.get("output_tokens"),
        "response_shape": probe.get("response_shape"),
        "error": probe.get("error"),
    }


def _task_result(record: dict[str, Any]) -> dict[str, Any]:
    result = record.get("result") if isinstance(record.get("result"), dict) else record
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    validation = result.get("validation") if isinstance(result.get("validation"), dict) else {}
    retry = result.get("retry") if isinstance(result.get("retry"), dict) else {}
    task_ok = result.get("ok")
    if task_ok is None and retry:
        task_ok = retry.get("first_success_attempt") is not None
    task = {
        "name": record.get("task") or result.get("task"),
        "ok": _bool(task_ok),
        "elapsed_seconds": _round(result.get("elapsed_seconds")),
        "tool_execution_count": parsed.get("tool_execution_count"),
        "tool_names": parsed.get("tool_names") if isinstance(parsed.get("tool_names"), list) else [],
        "validation_ok": _bool(validation.get("ok")),
        "final_text_excerpt": _truncate(parsed.get("final_text") or result.get("final_text_excerpt"), 240),
        "error": validation.get("error") or result.get("failure"),
    }
    if retry:
        task["retry"] = {
            "attempts_requested": retry.get("attempts_requested"),
            "attempts_used": retry.get("attempts_used"),
            "first_success_attempt": retry.get("first_success_attempt"),
            "failed_attempts": retry.get("failed_attempts"),
            "time_to_success_seconds": _round(retry.get("time_to_success_seconds")),
            "total_elapsed_seconds": _round(retry.get("total_elapsed_seconds")),
        }
        if task["elapsed_seconds"] is None:
            task["elapsed_seconds"] = _round(retry.get("total_elapsed_seconds"))
    attempts = result.get("attempts")
    if isinstance(attempts, list):
        task["attempts"] = [_attempt_result(item) for item in attempts if isinstance(item, dict)]
        if task["tool_execution_count"] is None:
            task["tool_execution_count"] = sum(
                int(attempt.get("tool_execution_count") or 0)
                for attempt in attempts
                if isinstance(attempt, dict)
            )
    return task


def _attempt_result(attempt: dict[str, Any]) -> dict[str, Any]:
    return {
        "attempt": attempt.get("attempt"),
        "ok": _bool(attempt.get("ok")),
        "elapsed_seconds": _round(attempt.get("elapsed_seconds")),
        "tool_execution_count": attempt.get("tool_execution_count"),
        "tool_names": attempt.get("tool_names") if isinstance(attempt.get("tool_names"), list) else [],
        "final_text_excerpt": _truncate(attempt.get("final_text_excerpt"), 180),
        "error": attempt.get("error") or attempt.get("stderr_excerpt"),
    }


def _resource_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    peak_rss = None
    for record in records:
        if record.get("record_type") != "resource_metric":
            continue
        metric = record.get("metric") if isinstance(record.get("metric"), dict) else {}
        sample = {
            "phase": metric.get("phase"),
            "process": metric.get("process"),
            "rss_mb": _round(metric.get("rss_mb")),
            "system_memory_mb": _round(metric.get("system_memory_mb")),
        }
        samples.append(sample)
        rss = _float(metric.get("rss_mb"), default=None)
        if rss is not None and (peak_rss is None or rss > peak_rss):
            peak_rss = rss
    return {"peak_rss_mb": _round(peak_rss), "samples": samples}


def _profile_failures(records: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for record in records:
        if record.get("record_type") != "profile_completed":
            continue
        values = record.get("failures")
        if isinstance(values, list):
            failures.extend(str(value) for value in values)
    return failures


def _json(value: str) -> dict[str, Any]:
    parsed = json.loads(value)
    return parsed if isinstance(parsed, dict) else {}


def _bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _float(value: Any, *, default: float | None = 0.0) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _round(value: Any) -> float | None:
    numeric = _float(value, default=None)
    return round(numeric, 4) if numeric is not None else None


def _truncate(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "..."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the benchmark SQLite dashboard.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--refresh-on-start", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    app = create_app(args.db, report_root=args.report_root, refresh_on_start=args.refresh_on_start)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Benchmark Dashboard</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #1d2430;
      --muted: #637083;
      --border: #d7dce3;
      --accent: #126c62;
      --bad: #b42318;
      --warn: #a15c00;
      --ok: #067647;
      --shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.4 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 2;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 20px;
      border-bottom: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(10px);
    }
    h1 { margin: 0; font-size: 18px; font-weight: 650; }
    h2 { margin: 0 0 10px; font-size: 14px; font-weight: 650; }
    button, select {
      min-height: 34px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      padding: 0 10px;
      font: inherit;
    }
    button.primary {
      border-color: var(--accent);
      background: var(--accent);
      color: #fff;
    }
    main {
      display: grid;
      grid-template-columns: minmax(280px, 420px) minmax(0, 1fr);
      gap: 16px;
      padding: 16px;
    }
    section {
      min-width: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--panel);
      box-shadow: var(--shadow);
    }
    .section-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      padding: 12px 14px;
    }
    .metric {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfd;
    }
    .metric span { display: block; color: var(--muted); font-size: 12px; }
    .metric strong { display: block; margin-top: 4px; font-size: 20px; }
    .split { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; }
    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }
    th, td {
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: middle;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    th {
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
      background: #fbfcfd;
    }
    tr[role="button"] { cursor: pointer; }
    tr[role="button"]:hover { background: #eef6f4; }
    .status {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 54px;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 650;
      background: #eef2f6;
      color: var(--muted);
    }
    .status.ok { background: #dcfae6; color: var(--ok); }
    .status.bad { background: #fee4e2; color: var(--bad); }
    .status.warn { background: #fff1d6; color: var(--warn); }
    .body-pad { padding: 12px 14px; }
    .muted { color: var(--muted); }
    .live-overview {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 8px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      background: #fbfcfd;
    }
    .live-stat {
      min-width: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
      background: #fff;
    }
    .live-stat span { display: block; color: var(--muted); font-size: 11px; }
    .live-stat strong { display: block; margin-top: 2px; font-size: 16px; }
    .progress-list {
      display: grid;
      gap: 10px;
    }
    .profile-progress {
      min-width: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fff;
      overflow: hidden;
    }
    .progress-top {
      display: grid;
      grid-template-columns: minmax(180px, 1.4fr) minmax(150px, 1fr) minmax(160px, 1fr) auto;
      gap: 10px;
      align-items: center;
      padding: 10px;
      border-bottom: 1px solid var(--border);
      background: #fbfcfd;
    }
    .progress-title {
      min-width: 0;
      font-weight: 650;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .progress-subtitle {
      min-width: 0;
      color: var(--muted);
      font-size: 12px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .progress-counts {
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      padding: 10px;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      max-width: 100%;
      min-height: 26px;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 7px;
      background: #f8fafc;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .chip b {
      max-width: 210px;
      overflow: hidden;
      text-overflow: ellipsis;
      color: var(--text);
    }
    .chip.ok { border-color: #b7e4c7; background: #ecfdf3; color: var(--ok); }
    .chip.failed { border-color: #fecdca; background: #fff1f0; color: var(--bad); }
    .chip.running { border-color: #8bd5cb; background: #e9f8f6; color: var(--accent); }
    .chip.started, .chip.done_unflushed { border-color: #fedf89; background: #fffbeb; color: var(--warn); }
    .chip.pending { color: #7a8796; }
    .chip .meta { color: inherit; opacity: 0.82; }
    .live-empty {
      padding: 12px 14px;
      color: var(--muted);
    }
    .detail-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .mini {
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      background: #fff;
    }
    .mini h3 {
      margin: 0;
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .live-overview { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .progress-top { grid-template-columns: 1fr; }
      .detail-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Benchmark Dashboard</h1>
    <div>
      <button id="refreshDb">Refresh DB</button>
      <button class="primary" id="reload">Reload</button>
    </div>
  </header>
  <main>
    <div class="split">
      <section>
        <div class="section-head"><h2>Runs</h2><span id="dbPath" class="muted mono"></span></div>
        <div class="metrics" id="metrics"></div>
        <table>
          <thead><tr><th style="width: 42%">Run</th><th>Mode</th><th style="width: 82px">OK</th></tr></thead>
          <tbody id="runs"></tbody>
        </table>
      </section>
    </div>
    <div class="split">
      <section>
        <div class="section-head">
          <h2>Live Run Progress</h2>
          <span id="liveMeta" class="muted mono"></span>
        </div>
        <div class="live-overview" id="liveOverview"></div>
        <div class="body-pad">
          <div id="liveProfiles" class="progress-list"></div>
        </div>
      </section>
      <section>
        <div class="section-head">
          <h2 id="runTitle">Profiles</h2>
          <span id="runMeta" class="muted"></span>
        </div>
        <table>
          <thead><tr><th style="width: 26%">Profile</th><th>Engine</th><th>Score</th><th>Tools</th><th>Speed</th><th style="width: 70px">OK</th></tr></thead>
          <tbody id="profiles"></tbody>
        </table>
      </section>
      <section>
        <div class="section-head"><h2 id="profileTitle">Profile Detail</h2><span id="profileMeta" class="muted"></span></div>
        <div class="body-pad detail-grid">
          <div class="mini">
            <h3>Tasks</h3>
            <table><thead><tr><th>Task</th><th>Tools</th><th>Time</th><th>OK</th></tr></thead><tbody id="tasks"></tbody></table>
          </div>
          <div class="mini">
            <h3>API Probes</h3>
            <table><thead><tr><th>Probe</th><th>Time</th><th>Tok/s</th><th>OK</th></tr></thead><tbody id="probes"></tbody></table>
          </div>
        </div>
      </section>
    </div>
  </main>
  <script>
    const state = { runId: null, profile: null };
    const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
    const fmt = (value, digits = 3) => value === null || value === undefined ? "" : Number(value).toFixed(digits);
    const status = (ok) => ok === true ? '<span class="status ok">OK</span>' : ok === false ? '<span class="status bad">Fail</span>' : '<span class="status warn">Live</span>';
    const short = (value) => value ? String(value).replace(/^local-llm-experiment-/, "") : "";
    async function getJson(path, options) {
      const response = await fetch(path, options);
      if (!response.ok) throw new Error(await response.text());
      return response.json();
    }
    async function load() {
      const [summary, runs, live] = await Promise.all([getJson('/api/summary'), getJson('/api/runs?limit=80'), getJson('/api/live')]);
      renderLive(live);
      document.getElementById('dbPath').textContent = summary.db_exists ? summary.db_path : 'missing db';
      document.getElementById('metrics').innerHTML = [
        ['Runs', summary.run_count],
        ['Records', summary.record_count],
        ['Completed', summary.completed_count],
        ['OK Runs', summary.ok_count],
      ].map(([label, value]) => `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`).join('');
      document.getElementById('runs').innerHTML = runs.runs.map(run => `
        <tr role="button" data-run="${run.run_id}">
          <td class="mono" title="${run.run_id}">${short(run.run_id)}</td>
          <td title="${run.mode || ''}">${run.mode || ''}</td>
          <td>${status(run.ok)}</td>
        </tr>`).join('');
      document.querySelectorAll('#runs tr').forEach(row => row.addEventListener('click', () => selectRun(row.dataset.run)));
      if (!state.runId && runs.runs.length) await selectRun(runs.runs[0].run_id);
      else if (state.runId) await selectRun(state.runId);
    }
    async function refreshLive() {
      renderLive(await getJson('/api/live'));
    }
    function renderLive(live) {
      const meta = document.getElementById('liveMeta');
      const overview = document.getElementById('liveOverview');
      const profiles = document.getElementById('liveProfiles');
      if (!live.available) {
        meta.textContent = 'no raw run';
        overview.innerHTML = '';
        profiles.innerHTML = '<div class="live-empty">No live benchmark run found.</div>';
        return;
      }
      meta.textContent = `${short(live.run_id)} · ${live.status || ''} · ${live.last_timestamp || ''}`;
      overview.innerHTML = [
        ['Expected', live.expected],
        ['Started', live.started],
        ['Running', live.running],
        ['Completed', live.completed],
        ['Pending', live.pending],
        ['Failed', live.failed],
      ].map(([label, value]) => `<div class="live-stat"><span>${label}</span><strong>${value ?? 0}</strong></div>`).join('');
      profiles.innerHTML = (live.profiles || []).map(renderLiveProfile).join('') || '<div class="live-empty">No profiles have started yet.</div>';
    }
    function renderLiveProfile(profile) {
      const score = profile.score && profile.score.score_total !== null && profile.score.score_total !== undefined ? ` · score ${fmt(profile.score.score_total)}` : '';
      const resources = profile.peak_rss_mb ? ` · RSS ${fmt(profile.peak_rss_mb, 0)} MB` : '';
      const retries = profile.retry_attempts ? ` · retry x${profile.retry_attempts}` : '';
      const tasks = (profile.tasks || []).map(renderTaskChip).join('');
      const probes = (profile.api_probes || []).map(renderProbeChip).join('');
      const statusClass = profile.ok === true ? 'ok' : profile.ok === false ? 'bad' : 'warn';
      return `
        <div class="profile-progress">
          <div class="progress-top">
            <div>
              <div class="progress-title mono" title="${escapeHtml(profile.profile)}">${escapeHtml(profile.profile)}</div>
              <div class="progress-subtitle" title="${escapeHtml(profile.model)}">${escapeHtml(profile.engine)} · ${escapeHtml(profile.model)}${score}${resources}</div>
            </div>
            <div>
              <div class="progress-title">${escapeHtml(profile.current_phase || profile.status || '')}</div>
              <div class="progress-subtitle">${escapeHtml(profile.served_model || '')}</div>
            </div>
            <div class="progress-counts">
              probes ${profile.probe_completed_count ?? 0}/${profile.probe_total_count ?? 0} ·
              tasks ${profile.task_completed_count ?? 0}/${profile.task_total_count ?? 0} done ·
              ${profile.task_started_count ?? 0} started${retries}
            </div>
            <div><span class="status ${statusClass}">${escapeHtml(profile.status || 'live')}</span></div>
          </div>
          <div class="chip-row" aria-label="tasks">${tasks || '<span class="muted">No tasks declared.</span>'}</div>
          <div class="chip-row" aria-label="api probes">${probes || '<span class="muted">No probes declared.</span>'}</div>
        </div>`;
    }
    function renderTaskChip(task) {
      const statusName = task.status || (task.ok === true ? 'ok' : task.ok === false ? 'failed' : 'pending');
      const elapsed = task.elapsed_seconds ? ` ${fmt(task.elapsed_seconds, 1)}s` : '';
      const attempt = task.retry?.attempts_used ? ` #${task.retry.attempts_used}/${task.retry.attempts_requested || task.retry.attempts_used}` : task.attempt ? ` #${task.attempt}` : '';
      const failures = task.retry?.failed_attempts ? ` ${task.retry.failed_attempts} failed` : '';
      const tools = task.tool_execution_count !== null && task.tool_execution_count !== undefined ? ` ${task.tool_execution_count} tools` : '';
      const attemptSummary = Array.isArray(task.attempts) ? task.attempts.map(item => `attempt ${item.attempt}: ${item.ok ? 'ok' : 'fail'}${item.elapsed_seconds ? ` ${fmt(item.elapsed_seconds, 1)}s` : ''}`).join(' | ') : '';
      const title = [task.error, task.final_text_excerpt, attemptSummary, task.session_dir].filter(Boolean).join(' | ');
      return `<span class="chip ${escapeHtml(statusName)}" title="${escapeHtml(title)}"><b>${escapeHtml(task.name || '')}</b><span class="meta">${escapeHtml(attempt + elapsed + failures + tools)}</span></span>`;
    }
    function renderProbeChip(probe) {
      const statusName = probe.status || (probe.ok === true ? 'ok' : probe.ok === false ? 'failed' : 'pending');
      const speed = probe.tokens_per_second ? ` ${fmt(probe.tokens_per_second, 1)} tok/s` : '';
      const elapsed = probe.elapsed_seconds ? ` ${fmt(probe.elapsed_seconds, 1)}s` : '';
      return `<span class="chip ${escapeHtml(statusName)}" title="${escapeHtml(probe.error || probe.response_shape || '')}"><b>${escapeHtml(probe.name || '')}</b><span class="meta">${escapeHtml(elapsed + speed)}</span></span>`;
    }
    async function selectRun(runId) {
      state.runId = runId;
      state.profile = null;
      const run = await getJson(`/api/runs/${encodeURIComponent(runId)}`);
      document.getElementById('runTitle').textContent = short(run.run_id);
      document.getElementById('runMeta').textContent = `${run.mode || ''} · ${run.status || ''}`;
      document.getElementById('profiles').innerHTML = run.profiles.map(profile => `
        <tr role="button" data-profile="${encodeURIComponent(profile.profile)}">
          <td class="mono" title="${profile.profile || ''}">${profile.profile || ''}</td>
          <td>${profile.engine || ''}</td>
          <td>${fmt(profile.score_total)}</td>
          <td>${fmt(profile.tool_behavior)}</td>
          <td>${fmt(profile.speed)}</td>
          <td>${status(profile.ok)}</td>
        </tr>`).join('');
      document.querySelectorAll('#profiles tr').forEach(row => row.addEventListener('click', () => selectProfile(decodeURIComponent(row.dataset.profile))));
      if (run.profiles.length) await selectProfile(run.profiles[0].profile);
      else clearProfile();
    }
    async function selectProfile(profile) {
      state.profile = profile;
      const detail = await getJson(`/api/runs/${encodeURIComponent(state.runId)}/profiles/${encodeURIComponent(profile)}`);
      document.getElementById('profileTitle').textContent = profile;
      document.getElementById('profileMeta').textContent = `peak RSS ${fmt(detail.resources.peak_rss_mb, 1)} MB`;
      document.getElementById('tasks').innerHTML = detail.tasks.map(task => `
        <tr title="${task.final_text_excerpt || task.error || ''}">
          <td>${task.name || ''}</td>
          <td>${task.tool_execution_count ?? ''}</td>
          <td>${fmt(task.elapsed_seconds, 1)}s</td>
          <td>${status(task.ok)}</td>
        </tr>`).join('');
      document.getElementById('probes').innerHTML = detail.api_probes.map(probe => `
        <tr title="${probe.error || ''}">
          <td>${probe.name || ''}</td>
          <td>${fmt(probe.elapsed_seconds, 1)}s</td>
          <td>${fmt(probe.tokens_per_second, 2)}</td>
          <td>${status(probe.ok)}</td>
        </tr>`).join('');
    }
    function clearProfile() {
      document.getElementById('profileTitle').textContent = 'Profile Detail';
      document.getElementById('profileMeta').textContent = '';
      document.getElementById('tasks').innerHTML = '';
      document.getElementById('probes').innerHTML = '';
    }
    document.getElementById('reload').addEventListener('click', load);
    document.getElementById('refreshDb').addEventListener('click', async () => {
      await getJson('/api/refresh', { method: 'POST' });
      await load();
    });
    load().catch(error => {
      document.getElementById('runMeta').textContent = error.message;
    });
    setInterval(() => {
      refreshLive().catch(error => {
        document.getElementById('liveMeta').textContent = error.message;
      });
    }, 5000);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
