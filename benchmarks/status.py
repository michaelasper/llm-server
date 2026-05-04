from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from benchmarks.analysis import analyze_experiment_run, find_latest_experiment_run


DEFAULT_REPORT_ROOT = Path("reports/benchmarks")


def build_status(
    report_root: Path = DEFAULT_REPORT_ROOT,
    *,
    run_root: Path | None = None,
    run_id: str | None = None,
    latest: bool = True,
) -> dict[str, Any]:
    selected_run_root = _resolve_run_root(report_root, run_root=run_root, run_id=run_id, latest=latest)
    analysis = analyze_experiment_run(selected_run_root)
    counts = _dict(analysis.get("profile_counts"))
    profiles = _profiles_by_state(_profiles(analysis))
    _enrich_profile_failure_details(profiles, selected_run_root)
    analytics_path = selected_run_root / "analytics.jsonl"
    prompt_path = report_root / "analysis" / f"{analysis.get('run_id')}.prompt.md"
    prompt_fresh = prompt_path.is_file() and prompt_path.stat().st_mtime >= analytics_path.stat().st_mtime
    failed_completed = sum(1 for profile in profiles["completed"] if profile.get("ok") is False)
    return {
        "analysis": analysis,
        "run_root": selected_run_root,
        "analytics_path": analytics_path,
        "prompt_path": prompt_path,
        "prompt_fresh": prompt_fresh,
        "expected": int(counts.get("expected") or 0),
        "started": int(counts.get("started") or 0),
        "completed": int(counts.get("completed") or 0),
        "scored": int(counts.get("scored") or 0),
        "running": len(profiles["running"]),
        "pending": max(0, int(counts.get("expected") or 0) - int(counts.get("started") or 0)),
        "failed": failed_completed,
        "profiles": profiles,
    }


def render_status(status: Mapping[str, Any]) -> str:
    analysis = _dict(status.get("analysis"))
    status_text = _status_symbol(_text(analysis.get("status")), ok=analysis.get("ok"))
    lines = [
        f"Run: {_text(analysis.get('run_id'))} ({_text(analysis.get('mode'))}) {status_text}",
        (
            "Progress: ✅ {completed}/{expected} completed · 🔄 {running} running · "
            "⏳ {pending} pending · ❌ {failed} failed"
        ).format(
            completed=status.get("completed", 0),
            expected=status.get("expected", 0),
            running=status.get("running", 0),
            pending=status.get("pending", 0),
            failed=status.get("failed", 0),
        ),
        f"Last update: {_text(_dict(analysis.get('timestamps')).get('last'))}",
        f"Run root: {status.get('run_root')}",
        "",
        _ready_line(status),
        _analysis_line(status),
    ]
    profile_lines = _profile_lines(_dict(status.get("profiles")))
    if profile_lines:
        lines.extend(["", "Profiles:", *profile_lines])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show compact status for a benchmark experiment run.")
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--latest", action="store_true", help="Use the newest raw experiment run.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    try:
        status = build_status(
            args.report_root,
            run_root=args.run_root,
            run_id=args.run_id,
            latest=args.latest or not (args.run_root or args.run_id),
        )
    except FileNotFoundError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(render_status(status), end="")
    return 0


def _resolve_run_root(report_root: Path, *, run_root: Path | None, run_id: str | None, latest: bool) -> Path:
    if run_root:
        return run_root
    if run_id:
        return report_root / "raw" / run_id
    if latest:
        return find_latest_experiment_run(report_root)
    raise FileNotFoundError("No run selected")


def _profiles_by_state(profiles: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    completed = [profile for profile in profiles if profile.get("status") == "completed"]
    running = [profile for profile in profiles if profile.get("status") in {"running", "scored"}]
    observed = [profile for profile in profiles if profile.get("status") == "observed"]
    return {"completed": completed, "running": running, "observed": observed}


def _profile_lines(profiles: Mapping[str, Any]) -> list[str]:
    lines = []
    completed = _profile_list(profiles.get("completed"))
    running = _profile_list(profiles.get("running"))
    for profile in completed[:8]:
        symbol = "✅" if profile.get("ok") else "❌"
        score = _score_text(profile)
        lines.append(f"{symbol} {_profile_name(profile)}{score}")
        failures = _string_list(profile.get("failures"))
        if failures:
            lines.append(f"   failure: {failures[0]}")
    for profile in running[:4]:
        lines.append(f"🔄 {_profile_name(profile)}")
    return lines


def _enrich_profile_failure_details(profiles: Mapping[str, Any], run_root: Path) -> None:
    for profile_list in profiles.values():
        for profile in _profile_list(profile_list):
            detail = _startup_failure_detail(profile, run_root)
            if not detail:
                continue
            failures = _string_list(profile.get("failures"))
            profile["failures"] = [detail, *failures[1:]] if failures else [detail]


def _startup_failure_detail(profile: Mapping[str, Any], run_root: Path) -> str | None:
    failures = _string_list(profile.get("failures"))
    if "startup failed" not in failures[:1]:
        return None

    result_path = run_root / (
        f"{_text(profile.get('engine'))}-{_text(profile.get('model'))}-{_text(profile.get('profile'))}.json"
    )
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None

    for failure in _list(_dict(result).get("failures")):
        if not isinstance(failure, dict) or failure.get("phase") != "startup":
            continue
        detail = _dict(failure.get("detail"))
        error = _text(detail.get("error"))
        if not error:
            continue
        if error == "port_in_use":
            host = _text(detail.get("host"))
            port = _text(detail.get("port"))
            endpoint = f" {host}:{port}" if host and port else ""
            return f"startup failed: {error}{endpoint}"
        return f"startup failed: {error}"
    return None


def _ready_line(status: Mapping[str, Any]) -> str:
    completed = int(status.get("completed") or 0)
    running = int(status.get("running") or 0)
    pending = int(status.get("pending") or 0)
    if completed <= 0 or running > 0 or pending > 0:
        return "Ready to send: ⏳ not yet"
    if status.get("prompt_fresh"):
        return "Ready to send: ✅ yes"
    return "Ready to send: ✅ yes, refresh analysis first"


def _analysis_line(status: Mapping[str, Any]) -> str:
    prompt_path = status.get("prompt_path")
    if status.get("prompt_fresh"):
        return f"Analysis bundle: ✅ {prompt_path}"
    return f"Analysis bundle: ⚠ missing/stale ({prompt_path})"


def _status_symbol(value: str, *, ok: Any) -> str:
    if value == "completed":
        return "✅ completed" if ok else "❌ completed"
    return "🔄 in_progress"


def _score_text(profile: Mapping[str, Any]) -> str:
    total = _dict(profile.get("score")).get("total")
    return f" score={total:.4f}" if isinstance(total, (float, int)) else ""


def _profile_name(profile: Mapping[str, Any]) -> str:
    return " / ".join(
        value
        for value in (
            _text(profile.get("engine")),
            _text(profile.get("model")),
            _text(profile.get("profile")),
        )
        if value
    )


def _profiles(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [profile for profile in analysis.get("profiles", []) if isinstance(profile, dict)]


def _profile_list(value: Any) -> list[dict[str, Any]]:
    return [profile for profile in value if isinstance(profile, dict)] if isinstance(value, list) else []


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _text(value: Any) -> str:
    return "" if value is None else str(value)


if __name__ == "__main__":
    raise SystemExit(main())
