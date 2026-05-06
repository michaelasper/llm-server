from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from benchmarks.task_quality import excessive_tool_failure, tool_efficiency_warning


DEFAULT_REPORT_ROOT = Path("reports/benchmarks")
MAX_EXCERPT_CHARS = 360


def analyze_experiment_run(run_root: Path) -> dict[str, Any]:
    analytics_path = run_root / "analytics.jsonl"
    if not analytics_path.is_file():
        raise FileNotFoundError(f"No analytics.jsonl found under {run_root}")

    records = _read_jsonl(analytics_path)
    run_started = _last_record(records, "run_started")
    run_completed = _last_record(records, "run_completed")
    run_id = str((run_started or {}).get("run_id") or (records[0].get("run_id") if records else run_root.name))
    mode = (run_started or run_completed or {}).get("mode")
    records_by_type = Counter(str(record.get("record_type", "unknown")) for record in records)
    profiles = _summarize_profiles(records)
    profile_list = list(profiles.values())
    _normalize_profile_outcomes(profile_list)
    failure_patterns = _failure_patterns(profile_list)
    rankings = _rankings(profile_list)

    profile_counts = _profile_counts(run_started, records_by_type, profile_list)

    return {
        "schema_version": 1,
        "analysis_version": 1,
        "run_id": run_id,
        "mode": mode,
        "run_root": str(run_root),
        "analytics_path": str(analytics_path),
        "status": "completed" if run_completed else "in_progress",
        "ok": bool(run_completed.get("ok")) if run_completed else None,
        "timestamps": {
            "first": records[0].get("timestamp") if records else None,
            "last": records[-1].get("timestamp") if records else None,
        },
        "records_by_type": dict(sorted(records_by_type.items())),
        "profile_counts": profile_counts,
        "rankings": rankings,
        "failure_patterns": failure_patterns,
        "profiles": profile_list,
    }


def render_analysis_prompt(analysis: Mapping[str, Any]) -> str:
    lines = [
        "# LLM Inference Tuning Analysis Request",
        "",
        "Use only the evidence in this analysis bundle. Do not infer facts from outside this run.",
        "Do not overfit to a single task failure; separate repeatable patterns from one-off noise.",
        "",
        "## Run",
        "",
        f"- Run ID: {_text(analysis.get('run_id'))}",
        f"- Mode: {_text(analysis.get('mode'))}",
        f"- Status: {_text(analysis.get('status'))}",
        f"- Overall OK: {_text(analysis.get('ok'))}",
        "",
        "## Profile Counts",
        "",
        _profile_counts_table(_dict(analysis.get("profile_counts"))),
        "",
        "## Top Overall Profiles",
        "",
        _ranking_table(_list(_dict(analysis.get("rankings")).get("overall"))),
        "",
        "## Main Failure Patterns",
        "",
        _failure_table(_dict(analysis.get("failure_patterns"))),
        "",
        "## Analysis Tasks",
        "",
        "1. Identify which profile should be promoted for the next run, and explain the evidence.",
        "2. Identify profiles that preserve direct API compatibility but damage OMP tool behavior.",
        "3. Identify speed/resource wins that are not worth their reliability cost.",
        "4. Recommend the next small experiment changes for vllm-mlx, rapid-mlx, and SwiftLM.",
        "",
        "## Analysis Bundle",
        "",
        "```json",
        json.dumps(analysis, indent=2, sort_keys=True),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_analysis_outputs(run_root: Path, output_root: Path | None = None) -> dict[str, str]:
    analysis = analyze_experiment_run(run_root)
    analysis_dir = output_root or _default_analysis_dir(run_root)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    run_id = _safe_path_component(str(analysis.get("run_id", run_root.name)))
    json_path = analysis_dir / f"{run_id}.analysis.json"
    prompt_path = analysis_dir / f"{run_id}.prompt.md"
    json_path.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prompt_path.write_text(render_analysis_prompt(analysis), encoding="utf-8")
    return {"json": str(json_path), "prompt": str(prompt_path)}


def find_latest_experiment_run(report_root: Path = DEFAULT_REPORT_ROOT) -> Path:
    candidates = [path.parent for path in (report_root / "raw").glob("*/analytics.jsonl")]
    if not candidates:
        raise FileNotFoundError(f"No experiment analytics found under {report_root / 'raw'}")
    return max(candidates, key=lambda path: ((path / "analytics.jsonl").stat().st_mtime, path.name))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an LLM-ready analysis bundle from experiment analytics.")
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--latest", action="store_true", help="Analyze the newest raw experiment run.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    try:
        run_root = _resolve_run_root(args.report_root, run_root=args.run_root, run_id=args.run_id, latest=args.latest)
        outputs = write_analysis_outputs(run_root)
        analysis = json.loads(Path(outputs["json"]).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        print(str(error), file=sys.stderr)
        return 1

    print(f"Analyzed {analysis['run_id']} ({analysis['status']})")
    print(f"JSON: {outputs['json']}")
    print(f"Prompt: {outputs['prompt']}")
    return 0


def _resolve_run_root(report_root: Path, *, run_root: Path | None, run_id: str | None, latest: bool) -> Path:
    if run_root:
        return run_root
    if run_id:
        return report_root / "raw" / run_id
    if latest or not run_id:
        return find_latest_experiment_run(report_root)
    raise FileNotFoundError("No run selected")


def _summarize_profiles(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for record in records:
        record_type = record.get("record_type")
        if record_type not in {
            "profile_started",
            "api_probe_result",
            "omp_task_result",
            "resource_metric",
            "profile_score",
            "profile_completed",
        }:
            continue

        profile = _profile_for(profiles, record)
        if record_type == "profile_started":
            profile["status"] = "running"
            profile["probes_requested"] = _string_list(record.get("probes"))
            profile["tasks_requested"] = _string_list(record.get("tasks"))
            profile["fail_fast_probes"] = _string_list(record.get("fail_fast_probes"))
            continue

        if record_type == "api_probe_result":
            profile["api_probes"].append(_summarize_probe(_dict(record.get("probe"))))
            continue

        if record_type == "omp_task_result":
            profile["tasks"].append(_summarize_task(record))
            continue

        if record_type == "resource_metric":
            profile["resource_metrics"].append(_summarize_resource_metric(_dict(record.get("metric"))))
            continue

        if record_type == "profile_score":
            profile["score"] = _dict(record.get("score"))
            profile["ok"] = bool(record.get("ok"))
            profile["promotable"] = _is_promotable(profile)
            if profile.get("status") != "completed":
                profile["status"] = "scored"
            continue

        if record_type == "profile_completed":
            profile["status"] = "completed"
            profile["ok"] = bool(record.get("ok"))
            profile["failures"] = _string_list(record.get("failures"))
            profile["promotable"] = _is_promotable(profile)

    return profiles


def _profile_for(profiles: dict[str, dict[str, Any]], record: Mapping[str, Any]) -> dict[str, Any]:
    key = _profile_key(record)
    if key not in profiles:
        profiles[key] = {
            "profile": _text(record.get("profile")),
            "engine": _text(record.get("engine")),
            "model": _text(record.get("model")),
            "served_model": _text(record.get("served_model")),
            "status": "observed",
            "ok": None,
            "score": {},
            "probes_requested": [],
            "tasks_requested": [],
            "fail_fast_probes": [],
            "api_probes": [],
            "tasks": [],
            "resource_metrics": [],
            "failures": [],
            "promotable": False,
        }
    profile = profiles[key]
    for field in ("profile", "engine", "model", "served_model"):
        if not profile.get(field) and record.get(field):
            profile[field] = _text(record.get(field))
    return profile


def _profile_key(record: Mapping[str, Any]) -> str:
    return "|".join(_text(record.get(field)) for field in ("engine", "model", "profile", "served_model"))


def _summarize_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "name": _text(probe.get("name")),
        "ok": bool(probe.get("ok")),
    }
    for field in ("phase", "response_shape", "status_code", "output_tokens", "tokens_per_second", "ttft_seconds", "elapsed_seconds"):
        if probe.get(field) is not None:
            summary[field] = probe.get(field)
    error = _excerpt(probe.get("error"))
    if error:
        summary["error_excerpt"] = error
    return summary


def _summarize_task(record: Mapping[str, Any]) -> dict[str, Any]:
    result = _dict(record.get("result"))
    parsed = _dict(result.get("parsed"))
    validation = _dict(result.get("validation"))
    summary: dict[str, Any] = {
        "name": _text(record.get("task") or result.get("task")),
        "ok": bool(result.get("ok")),
    }
    for field in ("exit_code", "elapsed_seconds"):
        if result.get(field) is not None:
            summary[field] = result.get(field)
    if validation:
        summary["validation_ok"] = bool(validation.get("ok"))
    if parsed.get("tool_execution_count") is not None:
        summary["tool_execution_count"] = parsed.get("tool_execution_count")
    retry = _dict(result.get("retry"))
    if retry:
        summary["retry"] = {
            key: retry.get(key)
            for key in (
                "enabled",
                "attempts_requested",
                "attempts_used",
                "first_success_attempt",
                "failed_attempts",
                "total_elapsed_seconds",
                "time_to_success_seconds",
                "total_tool_execution_count",
            )
            if retry.get(key) is not None
        }
    attempts = [_summarize_attempt(_dict(attempt)) for attempt in _list(result.get("attempts"))]
    if attempts:
        summary["attempts"] = attempts
    for field in (
        "assistant_turn_count",
        "assistant_total_input_tokens",
        "assistant_total_output_tokens",
        "assistant_cache_read_tokens",
        "assistant_cache_write_tokens",
    ):
        if parsed.get(field) is not None:
            summary[field] = parsed.get(field)
    durations = _number_list(parsed.get("assistant_turn_durations_ms"))
    if durations:
        summary["assistant_turn_duration_ms_p50"] = _percentile(durations, 0.5)
        summary["assistant_turn_duration_ms_p90"] = _percentile(durations, 0.9)
        summary["assistant_turn_duration_ms_max"] = max(durations)
    ttfts = _number_list(parsed.get("assistant_ttft_ms"))
    if ttfts:
        summary["assistant_ttft_ms_p50"] = _percentile(ttfts, 0.5)
        summary["assistant_ttft_ms_p90"] = _percentile(ttfts, 0.9)
        summary["assistant_ttft_ms_max"] = max(ttfts)
    tool_names = _string_list(parsed.get("tool_names"))
    if tool_names:
        summary["tool_names"] = tool_names
    final_text = _excerpt(validation.get("final_text") or parsed.get("final_text"))
    if final_text:
        summary["final_text_excerpt"] = final_text
    error = _excerpt(result.get("error") or validation.get("error") or parsed.get("error_message"))
    if not error:
        error = _context_limit_excerpt(result.get("stdout") or result.get("stderr"))
    if error:
        summary["error_excerpt"] = error
    return summary


def _summarize_attempt(attempt: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "attempt": attempt.get("attempt"),
        "ok": bool(attempt.get("ok")),
    }
    for field in ("elapsed_seconds", "exit_code", "tool_execution_count"):
        if attempt.get(field) is not None:
            summary[field] = attempt.get(field)
    validation = _dict(attempt.get("validation"))
    if validation:
        summary["validation_ok"] = bool(validation.get("ok"))
    tool_names = _string_list(attempt.get("tool_names"))
    if tool_names:
        summary["tool_names"] = tool_names
    final_text = _excerpt(attempt.get("final_text_excerpt"))
    if final_text:
        summary["final_text_excerpt"] = final_text
    error = _excerpt(attempt.get("error") or attempt.get("stderr_excerpt"))
    if error:
        summary["error_excerpt"] = error
    return summary


def _summarize_resource_metric(metric: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "phase": _text(metric.get("phase")),
        "process": _text(metric.get("process")),
        "ok": bool(metric.get("ok")),
    }
    for field in ("pid", "process_group_id", "rss_bytes", "rss_mb", "system_memory_mb", "scope"):
        if metric.get(field) is not None:
            summary[field] = metric.get(field)
    error = _excerpt(metric.get("error"))
    if error:
        summary["error_excerpt"] = error
    return summary


def _rankings(profiles: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    scored = [_ranking_entry(profile) for profile in profiles if _dict(profile.get("score")).get("total") is not None]
    scored.sort(key=_ranking_sort_key)
    buckets = ("reliability", "tool_behavior", "speed", "resource_behavior")
    by_bucket = {
        bucket: sorted(scored, key=lambda item, name=bucket: _bucket_sort_key(item, name))[:5]
        for bucket in buckets
    }
    return {"overall": scored[:10], "by_bucket": by_bucket}


def _profile_counts(
    run_started: Mapping[str, Any] | None,
    records_by_type: Counter[str],
    profiles: list[dict[str, Any]],
) -> dict[str, int]:
    observed = len(profiles)
    started = max(records_by_type.get("profile_started", 0), observed)
    completed = sum(1 for profile in profiles if profile.get("status") == "completed")
    scored = sum(1 for profile in profiles if _dict(profile.get("score")).get("total") is not None)
    configured_expected = int((run_started or {}).get("run_count") or 0)
    expected = max(configured_expected, started, completed, scored)
    return {
        "expected": expected,
        "started": started,
        "completed": completed,
        "scored": scored,
    }


def _bucket_value(item: Mapping[str, Any], name: str) -> float:
    value = _dict(item.get("buckets")).get(name)
    return float(value) if isinstance(value, (int, float)) else -1.0


def _ranking_sort_key(item: Mapping[str, Any]) -> tuple[bool, bool, float]:
    return (not bool(item.get("promotable")), item.get("ok") is not True, -float(item.get("total") or 0.0))


def _bucket_sort_key(item: Mapping[str, Any], name: str) -> tuple[bool, bool, float]:
    return (not bool(item.get("promotable")), item.get("ok") is not True, -_bucket_value(item, name))


def _ranking_entry(profile: Mapping[str, Any]) -> dict[str, Any]:
    score = _dict(profile.get("score"))
    return {
        "profile": profile.get("profile"),
        "engine": profile.get("engine"),
        "model": profile.get("model"),
        "served_model": profile.get("served_model"),
        "ok": profile.get("ok"),
        "promotable": _is_promotable(profile),
        "total": score.get("total"),
        "buckets": _dict(score.get("buckets")),
    }


def _is_promotable(profile: Mapping[str, Any]) -> bool:
    if profile.get("ok") is not True:
        return False
    for task in _list(profile.get("tasks")):
        if _task_context_limit_failure(task):
            continue
        if task.get("tool_execution_count") == 0:
            return False
        if _task_tool_loop_failure(task):
            return False
    return True


def _normalize_profile_outcomes(profiles: list[dict[str, Any]]) -> None:
    for profile in profiles:
        recorded = _string_list(profile.get("failures"))
        synthesized = _synthesized_profile_failures(profile)
        hard_recorded = [
            failure for failure in recorded if not _legacy_tool_overuse_warning_failure(profile, failure)
        ]
        hard_failures = _dedupe([*hard_recorded, *synthesized])
        profile["failures"] = hard_failures

        if profile.get("ok") is False and recorded and not hard_failures:
            profile["ok"] = True
        elif hard_failures:
            profile["ok"] = False

        profile["promotable"] = _is_promotable(profile)


def _legacy_tool_overuse_warning_failure(profile: Mapping[str, Any], failure: str) -> bool:
    if "tool_execution_count" not in failure or "exceeded limit" not in failure:
        return False
    for task in _list(profile.get("tasks")):
        warning = _task_tool_overuse_warning(task)
        task_name = _text(task.get("name"))
        tool_count = task.get("tool_execution_count")
        if not warning or not task_name or tool_count is None:
            continue
        if task_name in failure and f"tool_execution_count {tool_count}" in failure:
            return True
    return False


def _failure_patterns(profiles: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    failed_tasks: list[dict[str, Any]] = []
    low_tool_tasks: list[dict[str, Any]] = []
    tool_loop_tasks: list[dict[str, Any]] = []
    tool_overuse_tasks: list[dict[str, Any]] = []
    context_limit_tasks: list[dict[str, Any]] = []
    api_failures: list[dict[str, Any]] = []
    failed_profiles: list[dict[str, Any]] = []

    for profile in profiles:
        for probe in _list(profile.get("api_probes")):
            if probe.get("ok"):
                continue
            api_failures.append(
                {
                    "profile": profile.get("profile"),
                    "engine": profile.get("engine"),
                    "model": profile.get("model"),
                    "probe": probe.get("name"),
                    "failure": probe.get("error_excerpt") or f"{probe.get('name')} failed",
                }
            )

        for task in _list(profile.get("tasks")):
            tool_count = task.get("tool_execution_count")
            context_limit = _task_context_limit_failure(task)
            tool_loop = _task_tool_loop_failure(task)
            tool_overuse = _task_tool_overuse_warning(task)
            if context_limit:
                context_limit_tasks.append(_task_pattern(profile, task, context_limit))
            elif tool_count == 0:
                low_tool_tasks.append(_task_pattern(profile, task, "tool_execution_count was 0"))
            elif tool_loop:
                tool_loop_tasks.append(_task_pattern(profile, task, tool_loop))
            elif tool_overuse:
                tool_overuse_tasks.append(_task_pattern(profile, task, tool_overuse))
            if task.get("ok"):
                continue
            failed_tasks.append(_task_pattern(profile, task, _task_failure_text(profile, task)))

        synthesized = _synthesized_profile_failures(profile)
        if profile.get("ok") is False or synthesized:
            recorded = _string_list(profile.get("failures"))
            failures = _dedupe([*synthesized, *recorded])
            failed_profiles.append(
                {
                    "profile": profile.get("profile"),
                    "engine": profile.get("engine"),
                    "model": profile.get("model"),
                    "failures": failures,
                }
            )

    return {
        "failed_tasks": failed_tasks,
        "low_tool_tasks": low_tool_tasks,
        "tool_loop_tasks": tool_loop_tasks,
        "tool_overuse_tasks": tool_overuse_tasks,
        "context_limit_tasks": context_limit_tasks,
        "api_failures": api_failures,
        "failed_profiles": failed_profiles,
    }


def _synthesized_profile_failures(profile: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    for probe in _list(profile.get("api_probes")):
        if not probe.get("ok"):
            failures.append(f"api probe {_text(probe.get('name')) or 'unknown'} failed")
    for task in _list(profile.get("tasks")):
        task_name = _text(task.get("name")) or "unknown"
        context_limit = _task_context_limit_failure(task)
        if not task.get("ok"):
            if context_limit:
                failures.append(f"omp task {task_name} context limit: {context_limit}")
            elif task.get("validation_ok") is False:
                failures.append(f"omp task {task_name} validation failed")
            elif task.get("error_excerpt"):
                failures.append(f"omp task {task_name} errored")
            else:
                failures.append(f"omp task {task_name} failed")
        if task.get("tool_execution_count") == 0 and not context_limit:
            failures.append(f"omp task {task_name} used no tools")
        tool_loop = _task_tool_loop_failure(task)
        if tool_loop and not context_limit:
            failures.append(f"omp task {task_name} tool loop: {tool_loop}")
    return _dedupe(failures)


def _task_pattern(profile: Mapping[str, Any], task: Mapping[str, Any], failure: str) -> dict[str, Any]:
    return {
        "profile": profile.get("profile"),
        "engine": profile.get("engine"),
        "model": profile.get("model"),
        "task": task.get("name"),
        "failure": failure,
    }


def _task_failure_text(profile: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    task_name = str(task.get("name", "task"))
    context_limit = _task_context_limit_failure(task)
    if context_limit:
        return context_limit
    for failure in _string_list(profile.get("failures")):
        if task_name and task_name in failure:
            return failure
    if task.get("error_excerpt"):
        return str(task.get("error_excerpt"))
    if task.get("validation_ok") is False:
        return f"{task_name} validation failed"
    return f"{task_name} failed"


def _profile_has_context_limit(profile: Mapping[str, Any]) -> bool:
    return any(_task_context_limit_failure(task) for task in _list(profile.get("tasks")))


def _task_context_limit_failure(task: Mapping[str, Any]) -> str:
    return _context_limit_excerpt(task.get("error_excerpt"))


def _task_tool_loop_failure(task: Mapping[str, Any]) -> str:
    return excessive_tool_failure(task.get("name"), task.get("tool_execution_count"))


def _task_tool_overuse_warning(task: Mapping[str, Any]) -> str:
    return tool_efficiency_warning(task.get("name"), task.get("tool_execution_count"))


def _context_limit_excerpt(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.replace("\\n", " ").split())
    if "Prompt too long" not in compact and "max context window" not in compact:
        return ""
    start = compact.find("Prompt too long")
    if start < 0:
        start = compact.find("max context window")
    end = compact.find("raw-http-request", start)
    if end < 0:
        end = start + 180
    repeated = compact.find("Prompt too long", start + len("Prompt too long"))
    if repeated > 0:
        end = min(end, repeated)
    return compact[start:end].rstrip()


def _profile_counts_table(counts: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            "| Expected | Started | Completed | Scored |",
            "|---:|---:|---:|---:|",
            f"| {counts.get('expected', 0)} | {counts.get('started', 0)} | {counts.get('completed', 0)} | {counts.get('scored', 0)} |",
        ]
    )


def _ranking_table(items: list[dict[str, Any]]) -> str:
    if not items:
        return "_No scored profiles yet._"
    lines = [
        "| Rank | Engine | Model | Profile | Score | Reliability | Tools | Speed | Resources | OK | Promotable |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for index, item in enumerate(items[:8], start=1):
        buckets = _dict(item.get("buckets"))
        lines.append(
            "| {rank} | {engine} | {model} | {profile} | {total} | {reliability} | {tools} | {speed} | {resources} | {ok} | {promotable} |".format(
                rank=index,
                engine=_cell(item.get("engine")),
                model=_cell(item.get("model")),
                profile=_cell(item.get("profile")),
                total=_number(item.get("total")),
                reliability=_number(buckets.get("reliability")),
                tools=_number(buckets.get("tool_behavior")),
                speed=_number(buckets.get("speed")),
                resources=_number(buckets.get("resource_behavior")),
                ok=_cell(item.get("ok")),
                promotable=_cell(item.get("promotable")),
            )
        )
    return "\n".join(lines)


def _failure_table(patterns: Mapping[str, Any]) -> str:
    failed_tasks = _list(patterns.get("failed_tasks"))
    api_failures = _list(patterns.get("api_failures"))
    low_tool_tasks = _list(patterns.get("low_tool_tasks"))
    tool_loop_tasks = _list(patterns.get("tool_loop_tasks"))
    tool_overuse_tasks = _list(patterns.get("tool_overuse_tasks"))
    context_limit_tasks = _list(patterns.get("context_limit_tasks"))
    if (
        not failed_tasks
        and not api_failures
        and not low_tool_tasks
        and not tool_loop_tasks
        and not tool_overuse_tasks
        and not context_limit_tasks
    ):
        return "_No failures recorded yet._"

    lines = ["| Kind | Engine | Model | Profile | Probe/Task | Signal |", "|---|---|---|---|---|---|"]
    for item in context_limit_tasks[:10]:
        lines.append(_pattern_row("context-limit", item, item.get("task")))
    for item in failed_tasks[:10]:
        lines.append(_pattern_row("task", item, item.get("task")))
    for item in api_failures[:10]:
        lines.append(_pattern_row("api", item, item.get("probe")))
    for item in low_tool_tasks[:10]:
        lines.append(_pattern_row("low-tool", item, item.get("task")))
    for item in tool_loop_tasks[:10]:
        lines.append(_pattern_row("tool-loop", item, item.get("task")))
    for item in tool_overuse_tasks[:10]:
        lines.append(_pattern_row("tool-overuse", item, item.get("task")))
    return "\n".join(lines)


def _pattern_row(kind: str, item: Mapping[str, Any], name: Any) -> str:
    return "| {kind} | {engine} | {model} | {profile} | {name} | {failure} |".format(
        kind=_cell(kind),
        engine=_cell(item.get("engine")),
        model=_cell(item.get("model")),
        profile=_cell(item.get("profile")),
        name=_cell(name),
        failure=_cell(item.get("failure")),
    )


def _default_analysis_dir(run_root: Path) -> Path:
    if run_root.parent.name == "raw":
        return run_root.parent.parent / "analysis"
    return run_root.parent / "analysis"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            records.append(record)
    return records


def _last_record(records: list[dict[str, Any]], record_type: str) -> dict[str, Any] | None:
    for record in reversed(records):
        if record.get("record_type") == record_type:
            return record
    return None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _number_list(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    return [float(item) for item in value if isinstance(item, (int, float)) and not isinstance(item, bool)]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + ((ordered[upper] - ordered[lower]) * fraction), 3)


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _excerpt(value: Any, limit: int = MAX_EXCERPT_CHARS) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _safe_path_component(value: str) -> str:
    return "".join(character if character.isalnum() or character in "._-" else "_" for character in value).strip("._-") or "unknown"


def _cell(value: Any) -> str:
    return _text(value).replace("|", "\\|").replace("\n", " ")


def _number(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else ""


if __name__ == "__main__":
    raise SystemExit(main())
