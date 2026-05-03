from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _ok(value: bool) -> str:
    return "PASS" if value else "FAIL"


def render_markdown_report(summary: dict[str, Any]) -> str:
    run_id = _cell(summary.get("run_id", "unknown"))
    lines = [f"# Local LLM Benchmark {run_id}", ""]

    api_results = _list(summary.get("api_results"))
    omp_results = _list(summary.get("omp_results"))
    lines += [
        "## Overview",
        "",
        "| Direct API Probes | OMP Tasks |",
        "|---:|---:|",
        f"| {len(api_results)} | {len(omp_results)} |",
        "",
    ]

    lines += [
        "## Direct API Results",
        "",
        "| Engine | Model | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |",
        "|---|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for item in api_results:
        probe = _dict(item.get("probe"))
        lines.append(
            "| {engine} | {model} | {name} | {ok} | {shape} | {status} | {tokens} | {tps} | {ttft} | {error} |".format(
                engine=_cell(item.get("engine")),
                model=_cell(item.get("model")),
                name=_cell(probe.get("name")),
                ok=_ok(bool(probe.get("ok"))),
                shape=_cell(probe.get("response_shape")),
                status=_cell(probe.get("status_code")),
                tokens=_cell(probe.get("output_tokens")),
                tps=_format_number(probe.get("tokens_per_second")),
                ttft=_format_number(probe.get("ttft_seconds")),
                error=_cell(probe.get("error")),
            )
        )

    lines += [
        "",
        "## OMP Harness Results",
        "",
        "| Engine | Model | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |",
        "|---|---|---|---|---|---:|---|---:|---|",
    ]
    for item in omp_results:
        parsed = _dict(item.get("parsed"))
        validation = _dict(item.get("validation"))
        lines.append(
            "| {engine} | {model} | {task} | {ok} | {tools} | {tool_count} | {validation} | {seconds} | {snake} |".format(
                engine=_cell(item.get("engine")),
                model=_cell(item.get("model")),
                task=_cell(item.get("task")),
                ok=_ok(bool(item.get("ok"))),
                tools=_cell(", ".join(_string_list(parsed.get("tool_names")))),
                tool_count=_cell(parsed.get("tool_execution_count")),
                validation=_ok(bool(validation.get("ok"))) if validation else "",
                seconds=_format_number(item.get("elapsed_seconds")),
                snake=_snake_result(item),
            )
        )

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


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _format_number(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else ""


def _cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def _snake_result(item: dict[str, Any]) -> str:
    if item.get("task") != "snake_game":
        return ""
    validation = _dict(item.get("validation"))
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
