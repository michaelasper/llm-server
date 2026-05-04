from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.config import load_benchmark_config
from benchmarks.experiments import AnalyticsWriter, load_experiment_config, score_profile_result
from benchmarks.report import write_summary
from benchmarks.run_bench import PairRunContext, benchmark_environment, run_pair


def build_experiment_run_id(mode: str) -> str:
    safe_mode = "".join(character if character.isalnum() or character in "._-" else "_" for character in mode)
    return "local-llm-experiment-" + safe_mode.strip("._-") + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    benchmark = load_benchmark_config(args.config)
    experiments = load_experiment_config(args.experiments)
    runs = experiments.expand_runs(benchmark, args.mode)
    run_id = build_experiment_run_id(args.mode)
    run_root = benchmark.report_root / "raw" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    analytics = AnalyticsWriter(run_root / "analytics.jsonl", run_id=run_id)
    analytics.write("run_started", mode=args.mode, run_count=len(runs), experiments_config=str(args.experiments))

    pair_results: list[dict[str, Any]] = []
    api_results: list[dict[str, Any]] = []
    omp_results: list[dict[str, Any]] = []
    profile_scores: list[dict[str, Any]] = []

    for run in runs:
        analytics.write(
            "profile_started",
            mode=args.mode,
            profile=run.profile.name,
            engine=run.engine.name,
            model=run.model.name,
            served_model=run.served_model,
            cache_namespace=run.cache_namespace,
            env_overrides=dict(run.env_overrides),
            probes=list(run.probes),
            tasks=list(run.tasks),
        )
        result = run_pair(
            benchmark,
            run.pair,
            run_root,
            context=PairRunContext(
                profile=run.profile.name,
                command=run.command,
                served_model=run.served_model,
                cache_namespace=run.cache_namespace,
                env_overrides=run.env_overrides,
                task_names=run.tasks,
                probe_names=run.probes,
                restore_omp_config=True,
                omp_task_timeout_seconds=run.task_timeout_seconds,
            ),
        )
        score = score_profile_result(result, experiments.metric_weights)
        result["score"] = score
        result_path = run_root / f"{run.name}.json"
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pair_results.append(result)
        api_results.extend(result["api_results"])
        omp_results.extend(result["omp_results"])
        score_record = {
            "profile": run.profile.name,
            "engine": run.engine.name,
            "model": run.model.name,
            "served_model": run.served_model,
            "score": score,
            "ok": bool(result.get("ok")),
        }
        profile_scores.append(score_record)
        _write_result_records(analytics, result=result, score_record=score_record)

    harness_ok = _experiment_harness_ok(pair_results)
    analytics.write(
        "run_completed",
        mode=args.mode,
        ok=all(bool(result.get("ok")) for result in pair_results),
        harness_ok=harness_ok,
    )
    write_summary(
        benchmark.report_root,
        {
            "run_id": run_id,
            "experiment_mode": args.mode,
            "environment": benchmark_environment(),
            "pairs": pair_results,
            "api_results": api_results,
            "omp_results": omp_results,
            "profile_scores": profile_scores,
            "analytics_path": str(run_root / "analytics.jsonl"),
        },
    )
    return 0 if harness_ok else 1


def _write_result_records(
    analytics: AnalyticsWriter,
    *,
    result: dict[str, Any],
    score_record: dict[str, Any],
) -> None:
    base = {
        "profile": result.get("profile"),
        "engine": result.get("engine"),
        "model": result.get("model"),
        "served_model": result.get("served_model"),
    }
    analytics.write("process_result", **base, process="engine", health=result.get("health"), cleanup=_cleanup_for(result, "engine"))
    analytics.write("process_result", **base, process="proxy", health=result.get("proxy_health"), cleanup=_cleanup_for(result, "proxy"))
    for item in result.get("api_results", []):
        analytics.write("api_probe_result", **base, probe=item.get("probe"))
    for item in result.get("omp_results", []):
        analytics.write("omp_task_result", **base, task=item.get("task"), result=item)
    analytics.write("profile_score", **score_record)
    analytics.write("profile_completed", **base, ok=bool(result.get("ok")), failures=_profile_failures(result))


def _cleanup_for(result: dict[str, Any], name_part: str) -> dict[str, Any] | None:
    for item in result.get("cleanup", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", ""))
        if name_part == "engine" and not name.startswith("proxy-"):
            return item
        if name_part == "proxy" and name.startswith("proxy-"):
            return item
    return None


def _profile_failures(result: dict[str, Any]) -> list[str]:
    failures = [_failure_text(item) for item in result.get("failures", [])]
    for item in result.get("api_results", []):
        probe = item.get("probe") if isinstance(item, dict) else None
        if isinstance(probe, dict) and not probe.get("ok"):
            failures.append(f"api probe {_name_or_unknown(probe.get('name'))} failed")
    for item in result.get("omp_results", []):
        if not isinstance(item, dict):
            continue
        task = _name_or_unknown(item.get("task"))
        validation = item.get("validation") if isinstance(item.get("validation"), dict) else {}
        parsed = item.get("parsed") if isinstance(item.get("parsed"), dict) else {}
        if not item.get("ok"):
            if validation and validation.get("ok") is False:
                failures.append(f"omp task {task} validation failed")
            elif item.get("error"):
                failures.append(f"omp task {task} errored")
            else:
                failures.append(f"omp task {task} failed")
        if parsed.get("tool_execution_count") == 0:
            failures.append(f"omp task {task} used no tools")
    return _dedupe(failure for failure in failures if failure)


def _experiment_harness_ok(results: list[dict[str, Any]]) -> bool:
    if not results:
        return False
    harness_failure_phases = {"cleanup", "omp_restore", "omp_setup"}
    for result in results:
        for failure in result.get("failures", []):
            if isinstance(failure, dict) and failure.get("phase") in harness_failure_phases:
                return False
    return True


def _failure_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return str(item)
    phase = item.get("phase")
    error = item.get("error")
    if isinstance(error, dict):
        error_type = error.get("type")
        if phase and error_type:
            return f"{phase} failed with {error_type}"
        if error_type:
            return f"failed with {error_type}"
    if phase:
        return f"{phase} failed"
    return json.dumps(item, sort_keys=True)


def _name_or_unknown(value: Any) -> str:
    return str(value) if value else "unknown"


def _dedupe(values) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
