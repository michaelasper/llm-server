from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.utils import as_dict, as_list_of_dicts, string_list_strict


def _ok(value: bool) -> str:
    return "PASS" if value else "FAIL"


def render_markdown_report(summary: dict[str, Any]) -> str:
    run_id = _cell(summary.get("run_id", "unknown"))
    lines = [f"# Local LLM Benchmark {run_id}", ""]

    api_results = as_list_of_dicts(summary.get("api_results"))
    omp_results = as_list_of_dicts(summary.get("omp_results"))
    profile_scores = as_list_of_dicts(summary.get("profile_scores"))
    lines += [
        "## Overview",
        "",
        "| Direct API Probes | OMP Tasks |",
        "|---:|---:|",
        f"| {len(api_results)} | {len(omp_results)} |",
        "",
    ]

    if profile_scores:
        lines += [
            "## Experiment Profile Rankings",
            "",
            "| Rank | Profile | Engine | Model | Score | Reliability | Tool Behavior | Speed | Resource Behavior | OK | Promotable |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for rank, item in enumerate(_ranked_profile_scores(profile_scores), start=1):
            score = as_dict(item.get("score"))
            buckets = as_dict(score.get("buckets"))
            lines.append(
                "| {rank} | {profile} | {engine} | {model} | {total} | {reliability} | {tools} | {speed} | {resource} | {ok} | {promotable} |".format(
                    rank=rank,
                    profile=_cell(item.get("profile")),
                    engine=_cell(item.get("engine")),
                    model=_cell(item.get("model")),
                    total=_format_number(score.get("total")),
                    reliability=_format_number(buckets.get("reliability")),
                    tools=_format_number(buckets.get("tool_behavior")),
                    speed=_format_number(buckets.get("speed")),
                    resource=_format_number(buckets.get("resource_behavior")),
                    ok=_cell(item.get("ok")),
                    promotable=_cell(_profile_score_promotable(item)),
                )
            )
        lines.append("")

    api_has_profiles = any(item.get("profile") for item in api_results)
    omp_has_profiles = any(item.get("profile") for item in omp_results)
    lines += [
        "## Direct API Results",
        "",
        _api_header(api_has_profiles),
        _api_separator(api_has_profiles),
    ]
    for item in api_results:
        probe = as_dict(item.get("probe"))
        cells = [
            _cell(item.get("engine")),
            _cell(item.get("model")),
            *([_cell(item.get("profile"))] if api_has_profiles else []),
            _cell(probe.get("name")),
            _ok(bool(probe.get("ok"))),
            _cell(probe.get("response_shape")),
            _cell(probe.get("status_code")),
            _cell(probe.get("output_tokens")),
            _format_number(probe.get("tokens_per_second")),
            _format_number(probe.get("ttft_seconds")),
            _cell(probe.get("error")),
        ]
        lines.append(_row(cells))

    lines += [
        "",
        "## OMP Harness Results",
        "",
        _omp_header(omp_has_profiles),
        _omp_separator(omp_has_profiles),
    ]
    for item in omp_results:
        parsed = as_dict(item.get("parsed"))
        validation = as_dict(item.get("validation"))
        cells = [
            _cell(item.get("engine")),
            _cell(item.get("model")),
            *([_cell(item.get("profile"))] if omp_has_profiles else []),
            _cell(item.get("task")),
            _ok(bool(item.get("ok"))),
            _cell(", ".join(string_list_strict(parsed.get("tool_names")))),
            _cell(parsed.get("tool_execution_count")),
            _ok(bool(validation.get("ok"))) if validation else "",
            _format_number(item.get("elapsed_seconds")),
            _snake_result(item),
        ]
        lines.append(_row(cells))

    lines += [
        "",
        "## Recommendation Input",
        "",
        "Use this report to compare direct API compatibility, tool-call shape, OMP task success, tool usage, and Snake generation before selecting an engine for the next trial.",
    ]
    return "\n".join(lines) + "\n"


def write_summary(report_root: Path, summary: dict[str, Any]) -> dict[str, str]:
    summary_dir = report_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(summary.get("run_id", "unknown"))
    json_path = summary_dir / f"{run_id}.json"
    markdown_path = summary_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}



def _format_number(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else ""


def _cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _api_header(has_profiles: bool) -> str:
    if has_profiles:
        return "| Engine | Model | Profile | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |"
    return "| Engine | Model | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |"


def _api_separator(has_profiles: bool) -> str:
    if has_profiles:
        return "|---|---|---|---|---|---|---:|---:|---:|---:|---|"
    return "|---|---|---|---|---|---:|---:|---:|---:|---|"


def _omp_header(has_profiles: bool) -> str:
    if has_profiles:
        return "| Engine | Model | Profile | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |"
    return "| Engine | Model | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |"


def _omp_separator(has_profiles: bool) -> str:
    if has_profiles:
        return "|---|---|---|---|---|---|---:|---|---:|---|"
    return "|---|---|---|---|---|---:|---|---:|---|"


def _ranked_profile_scores(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=_profile_score_sort_key)


def _profile_score_sort_key(item: dict[str, Any]) -> tuple[bool, float]:
    total = as_dict(item.get("score")).get("total", 0)
    return (not _profile_score_promotable(item), -float(total if isinstance(total, (int, float)) else 0.0))


def _profile_score_promotable(item: dict[str, Any]) -> bool:
    return item.get("ok") is True


def _snake_result(item: dict[str, Any]) -> str:
    if item.get("task") != "snake_game":
        return ""
    validation = as_dict(item.get("validation"))
    if not validation:
        return _ok(bool(item.get("ok")))
    if validation.get("ok"):
        return "PASS"
    missing = validation.get("missing_files")
    if isinstance(missing, list) and missing:
        return _cell(f"FAIL missing {', '.join(str(name) for name in missing)}")
    signals = validation.get("js_signals")
    if isinstance(signals, dict):
        failed = [name for name, ok in signals.items() if not ok]
        if failed:
            return _cell(f"FAIL signals: {', '.join(failed)}")
    return "FAIL"
