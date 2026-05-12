from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.cache_cleanup import clean_engine_caches, project_root_from_environment
from benchmarks.config import load_benchmark_config
from benchmarks.experiments import AnalyticsWriter, load_experiment_config, score_profile_result
from benchmarks.report import write_summary
from benchmarks.run_bench import PairRunContext, benchmark_environment, run_pair
from benchmarks.task_quality import excessive_tool_failure
from benchmarks.utils import dedupe_simple, optional_int_strict, optional_string, string_tuple


def build_experiment_run_id(mode: str) -> str:
    if not mode or not mode.strip():
        raise ValueError("mode must be a non-empty string")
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
    project_root = project_root_from_environment()
    run_id = build_experiment_run_id(args.mode)
    run_root = benchmark.report_root / "raw" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    analytics = AnalyticsWriter(run_root / "analytics.jsonl", run_id=run_id)
    analytics.write(
        "run_started",
        mode=args.mode,
        run_count=len(runs),
        experiments_config=str(args.experiments),
        omp_version=_omp_version(),
    )
    try:
        cache_cleanup = clean_engine_caches(project_root, preserve_paths=_experiment_cache_preserve_paths(runs, project_root))
    except Exception as exc:
        analytics.write(
            "cache_cleanup",
            ok=False,
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        analytics.write("run_completed", mode=args.mode, ok=False, harness_ok=False)
        return 1
    analytics.write("cache_cleanup", **cache_cleanup)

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
            post_task_probes=list(run.post_task_probes),
            tasks=list(run.tasks),
            fail_fast_probes=list(run.fail_fast_probes),
            fail_fast_tasks=list(run.fail_fast_tasks),
            request_timeout_seconds=run.request_timeout_seconds,
            proxy_stream_heartbeat_seconds=run.proxy_stream_heartbeat_seconds,
            context_window=run.context_window,
            retry_attempts=run.retry_attempts,
            omp_overrides=_json_safe_omp_overrides(run.omp_overrides),
        )
        omp_overrides = run.omp_overrides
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
                post_task_probe_names=run.post_task_probes,
                restore_omp_config=True,
                omp_task_timeout_seconds=run.task_timeout_seconds,
                fail_fast_probes=run.fail_fast_probes,
                fail_fast_tasks=run.fail_fast_tasks,
                request_timeout_seconds=run.request_timeout_seconds,
                proxy_stream_heartbeat_seconds=run.proxy_stream_heartbeat_seconds,
                context_window=run.context_window,
                omp_provider_name=optional_string(omp_overrides.get("provider_name")),
                omp_provider_context_window=optional_int_strict(omp_overrides.get("provider_context_window")),
                omp_provider_max_tokens=optional_int_strict(omp_overrides.get("provider_max_tokens")),
                omp_compat_overrides=_mapping_or_none(omp_overrides.get("compat")),
                omp_settings_overrides=_mapping_or_none(omp_overrides.get("settings")),
                omp_thinking=_optional_string_or_none_value(omp_overrides, "thinking", default="low"),
                omp_tools=string_tuple(omp_overrides.get("tools")) or None,
                omp_task_tools=_task_tools_mapping(omp_overrides.get("task_tools")) or None,
                omp_disable_skills=bool(omp_overrides.get("disable_skills")),
                omp_disable_rules=bool(omp_overrides.get("disable_rules")),
                omp_disable_extensions=bool(omp_overrides.get("disable_extensions")),
                omp_disable_title=bool(omp_overrides.get("disable_title")),
                omp_retry_attempts=run.retry_attempts,
            ),
        )
        profile_failures = _profile_failures(result)
        if profile_failures:
            result["ok"] = False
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
        bonus_result = _run_bonus_tasks_if_qualified(
            benchmark=benchmark,
            run=run,
            run_root=run_root,
            analytics=analytics,
            score=score,
            result_ok=bool(result.get("ok")),
            metric_weights=experiments.metric_weights,
        )
        if bonus_result is not None:
            bonus_score_record = bonus_result["score_record"]
            pair_results.append(bonus_result["result"])
            api_results.extend(bonus_result["result"].get("api_results", []))
            omp_results.extend(bonus_result["result"].get("omp_results", []))
            profile_scores.append(bonus_score_record)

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


def _run_bonus_tasks_if_qualified(
    *,
    benchmark: Any,
    run: Any,
    run_root: Path,
    analytics: AnalyticsWriter,
    score: dict[str, Any],
    result_ok: bool,
    metric_weights: dict[str, float],
) -> dict[str, Any] | None:
    if not run.bonus_tasks:
        return None
    total = score.get("total")
    min_score = run.bonus_min_score if run.bonus_min_score is not None else 1.0
    qualifies = result_ok and isinstance(total, (int, float)) and float(total) >= min_score
    if not qualifies:
        analytics.write(
            "bonus_tasks_skipped",
            profile=run.profile.name,
            engine=run.engine.name,
            model=run.model.name,
            served_model=run.served_model,
            score=score,
            result_ok=result_ok,
            min_score=min_score,
            bonus_tasks=list(run.bonus_tasks),
        )
        return None

    bonus_profile = f"{run.profile.name}-bonus"
    analytics.write(
        "bonus_tasks_triggered",
        profile=run.profile.name,
        bonus_profile=bonus_profile,
        engine=run.engine.name,
        model=run.model.name,
        served_model=run.served_model,
        score=score,
        min_score=min_score,
        bonus_tasks=list(run.bonus_tasks),
    )
    analytics.write(
        "profile_started",
        mode=run.mode,
        profile=bonus_profile,
        bonus_of=run.profile.name,
        engine=run.engine.name,
        model=run.model.name,
        served_model=run.served_model,
        cache_namespace=f"{run.cache_namespace}-bonus",
        env_overrides=dict(run.env_overrides),
        probes=[],
        post_task_probes=[],
        tasks=list(run.bonus_tasks),
        fail_fast_probes=[],
        fail_fast_tasks=list(run.bonus_tasks),
        request_timeout_seconds=run.request_timeout_seconds,
        proxy_stream_heartbeat_seconds=run.proxy_stream_heartbeat_seconds,
        context_window=run.context_window,
        retry_attempts=run.retry_attempts,
        omp_overrides=_json_safe_omp_overrides(run.omp_overrides),
    )
    omp_overrides = run.omp_overrides
    result = run_pair(
        benchmark,
        run.pair,
        run_root,
        context=PairRunContext(
            profile=bonus_profile,
            command=run.command,
            served_model=run.served_model,
            cache_namespace=f"{run.cache_namespace}-bonus",
            env_overrides=run.env_overrides,
            task_names=run.bonus_tasks,
            probe_names=(),
            post_task_probe_names=(),
            restore_omp_config=True,
            omp_task_timeout_seconds=run.task_timeout_seconds,
            fail_fast_probes=(),
            fail_fast_tasks=run.bonus_tasks,
            request_timeout_seconds=run.request_timeout_seconds,
            proxy_stream_heartbeat_seconds=run.proxy_stream_heartbeat_seconds,
            context_window=run.context_window,
            omp_provider_name=optional_string(omp_overrides.get("provider_name")),
            omp_provider_context_window=optional_int_strict(omp_overrides.get("provider_context_window")),
            omp_provider_max_tokens=optional_int_strict(omp_overrides.get("provider_max_tokens")),
            omp_compat_overrides=_mapping_or_none(omp_overrides.get("compat")),
            omp_settings_overrides=_mapping_or_none(omp_overrides.get("settings")),
            omp_thinking=_optional_string_or_none_value(omp_overrides, "thinking", default="low"),
            omp_tools=string_tuple(omp_overrides.get("tools")) or None,
            omp_task_tools=_task_tools_mapping(omp_overrides.get("task_tools")) or None,
            omp_disable_skills=bool(omp_overrides.get("disable_skills")),
            omp_disable_rules=bool(omp_overrides.get("disable_rules")),
            omp_disable_extensions=bool(omp_overrides.get("disable_extensions")),
            omp_disable_title=bool(omp_overrides.get("disable_title")),
            omp_retry_attempts=run.retry_attempts,
        ),
    )
    profile_failures = _profile_failures(result)
    if profile_failures:
        result["ok"] = False
    bonus_score = score_profile_result(result, metric_weights)
    result["score"] = bonus_score
    result_path = run_root / f"{run.engine.name}-{run.model.name}-{bonus_profile}.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    score_record = {
        "profile": bonus_profile,
        "bonus_of": run.profile.name,
        "engine": run.engine.name,
        "model": run.model.name,
        "served_model": run.served_model,
        "score": bonus_score,
        "ok": bool(result.get("ok")),
    }
    _write_result_records(analytics, result=result, score_record=score_record)
    return {"result": result, "score_record": score_record}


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
        retry = item.get("retry") if isinstance(item, dict) else None
        if isinstance(retry, dict) and retry.get("enabled"):
            analytics.write(
                "omp_retry_result",
                **base,
                task=item.get("task"),
                retry=retry,
                attempts=item.get("attempts", []),
            )
    for item in result.get("resource_metrics", []):
        analytics.write("resource_metric", **base, metric=item)
    analytics.write("profile_score", **score_record)
    analytics.write("profile_completed", **base, ok=bool(result.get("ok")), failures=_profile_failures(result))


def _experiment_cache_preserve_paths(runs: list[Any], project_root: Path) -> list[Path]:
    paths: list[Path] = []
    for run in runs:
        if getattr(run.engine, "name", None) != "omlx":
            continue
        base_path = _argument_value(run.command, "--base-path")
        if not base_path:
            continue
        path = Path(base_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        paths.append(path / "model_settings.json")
    return paths


def _argument_value(command: list[str], flag: str) -> str | None:
    try:
        index = command.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return command[index + 1]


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
        context_limit = _context_limit_failure(item, parsed)
        if not item.get("ok"):
            if context_limit:
                failures.append(f"omp task {task} context limit: {context_limit}")
            elif validation and validation.get("ok") is False:
                failures.append(f"omp task {task} validation failed")
            elif item.get("error"):
                failures.append(f"omp task {task} errored")
            else:
                failures.append(f"omp task {task} failed")
        if parsed.get("tool_execution_count") == 0 and not context_limit:
            failures.append(f"omp task {task} used no tools")
        detected_tool_loop = parsed.get("tool_loop")
        if isinstance(detected_tool_loop, dict) and detected_tool_loop.get("detected") and not context_limit:
            tool_name = _name_or_unknown(detected_tool_loop.get("tool_name"))
            repeat_count = detected_tool_loop.get("repeat_count")
            failures.append(f"omp task {task} repeated failed {tool_name} tool call {repeat_count} times")
        classified_tool_loop = parsed.get("tool_loop_classifier")
        if (
            not (isinstance(detected_tool_loop, dict) and detected_tool_loop.get("detected"))
            and isinstance(classified_tool_loop, dict)
            and classified_tool_loop.get("detected")
            and not item.get("ok")
            and not context_limit
        ):
            tool_name = _name_or_unknown(classified_tool_loop.get("tool_name"))
            repeat_count = classified_tool_loop.get("repeat_count")
            failures.append(f"omp task {task} likely repeated failed {tool_name} tool call {repeat_count} times without progress")
        tool_loop = excessive_tool_failure(task, parsed.get("tool_execution_count"))
        if tool_loop and not context_limit:
            failures.append(f"omp task {task} tool loop: {tool_loop}")
    return dedupe_simple(failure for failure in failures if failure)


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


def _context_limit_failure(result: dict[str, Any], parsed: dict[str, Any]) -> str:
    messages = [
        parsed.get("error_message"),
        result.get("stdout"),
        result.get("stderr"),
    ]
    error = result.get("error")
    if isinstance(error, dict):
        messages.append(error.get("message"))
    for message in messages:
        excerpt = _context_limit_excerpt(message)
        if excerpt:
            return excerpt
    return ""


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




def _omp_version() -> str | None:
    try:
        completed = subprocess.run(
            ["omp", "--version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    version = (completed.stdout or completed.stderr).strip().splitlines()
    return version[0] if version else None


def _optional_string_or_none_value(mapping: dict[str, Any], key: str, *, default: str | None) -> str | None:
    if key not in mapping:
        return default
    value = mapping[key]
    if value is None:
        return None
    return value if isinstance(value, str) else default




def _mapping_or_none(value: Any) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, dict) else None




def _task_tools_mapping(value: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        return {}
    return {str(task_name): string_tuple(tools) for task_name, tools in value.items()}


def _json_safe_omp_overrides(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result = dict(value)
    if isinstance(result.get("tools"), tuple):
        result["tools"] = list(result["tools"])
    if isinstance(result.get("task_tools"), dict):
        result["task_tools"] = {
            str(task_name): list(tools) if isinstance(tools, tuple) else tools
            for task_name, tools in result["task_tools"].items()
        }
    return result




if __name__ == "__main__":
    raise SystemExit(main())
