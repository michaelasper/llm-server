from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from benchmarks.experiments import AnalyticsWriter
from benchmarks.processes import (
    is_tcp_port_open,
    sample_process_resource_metrics,
    start_process,
    wait_for_http,
)
from benchmarks.run_bench import benchmark_environment


DEFAULT_MODE = "llamacpp-mtp-pr-prompts"
DEFAULT_SERVER = Path(".cache/llama.cpp-mtp-pr/build/bin/llama-server")
DEFAULT_MODEL = Path(".cache/gguf/qwen3.6-35ba3b-mtp/Qwen3.6-35BA3B-MTP.gguf")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8018


@dataclass(frozen=True)
class PromptCase:
    name: str
    prompt: str


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    draft_n: int | None


PROMPTS: tuple[PromptCase, ...] = (
    PromptCase(
        "code_python",
        "Write a Python function that returns the n-th Fibonacci number using memoization. Include a docstring.",
    ),
    PromptCase(
        "code_cpp",
        "Write a C++ template function `clamp(x, lo, hi)` that returns x clamped to [lo, hi]. No std::clamp.",
    ),
    PromptCase(
        "explain_concept",
        "Explain how speculative decoding works in large language model inference, in three short paragraphs.",
    ),
    PromptCase(
        "summarize",
        "Summarize in two sentences: The Industrial Revolution began in Britain in the late 18th century, "
        "transforming manufacturing through mechanization, steam power, and the factory system. It spread "
        "to continental Europe and North America during the 19th century.",
    ),
    PromptCase("qa_factual", "Q: What are the four fundamental forces of physics?\nA:"),
    PromptCase("translation", "Translate to French: 'The quick brown fox jumps over the lazy dog.'"),
    PromptCase("creative_short", "Write a four-line poem about an old lighthouse."),
    PromptCase(
        "stepwise_math",
        "Solve step by step: A train leaves station A at 60 km/h. Two hours later, a second train leaves "
        "the same station on the same track at 90 km/h. How long until the second train catches the first?",
    ),
    PromptCase(
        "long_code_review",
        "You are reviewing a backend service that has been suffering intermittent latency spikes "
        "in production. Below is the relevant code and a description of the system. After reading "
        "carefully, produce a structured review with three sections: (1) likely root causes ranked "
        "by probability, (2) concrete code or configuration changes you would make first, "
        "(3) what telemetry you would add to confirm the diagnosis.\n\n"
        "System description: a Python FastAPI service in front of a Postgres 15 database, deployed "
        "as four replicas behind an nginx load balancer. Each request reads a user record, fetches "
        "their last 50 events from a partitioned events table, computes an aggregate score, writes "
        "the score back to the user row, and returns a JSON response. Average payload is 4 KB. "
        "p50 latency is 35 ms; p99 spikes to 1.8 seconds approximately every 90 seconds in a "
        "regular pattern. The spikes correlate with elevated Postgres CPU but not with elevated "
        "Postgres connection count. The application pool is sized at 20 connections per replica. "
        "PgBouncer is in front of Postgres in transaction pooling mode with a pool size of 50.\n\n"
        "Code excerpt - the hot endpoint:\n"
        "```python\n@app.post('/score/{user_id}')\nasync def score(user_id: int, payload: ScoreRequest):\n"
        "    async with db.transaction() as tx:\n        user = await tx.fetchrow(\n"
        "            'SELECT id, tier, last_score FROM users WHERE id = $1 FOR UPDATE',\n            user_id,\n        )\n"
        "        if user is None:\n            raise HTTPException(404)\n        events = await tx.fetch(\n"
        "            'SELECT type, weight, ts FROM events '\n            'WHERE user_id = $1 ORDER BY ts DESC LIMIT 50',\n            user_id,\n        )\n"
        "        new_score = compute_score(user['tier'], events, payload.signals)\n"
        "        await tx.execute(\n            'UPDATE users SET last_score = $1, updated_at = now() WHERE id = $2',\n            new_score, user_id,\n        )\n"
        "        await tx.execute(\n            'INSERT INTO score_history (user_id, score, ts) VALUES ($1, $2, now())',\n            user_id, new_score,\n        )\n"
        "    await cache.set(f'score:{user_id}', new_score, ex=300)\n"
        "    metrics.histogram('score.latency_ms').observe((time.time() - start) * 1000)\n"
        "    return {'user_id': user_id, 'score': new_score}\n```\n\n"
        "Schema notes: `users` is ~50M rows, `events` is partitioned by month with ~2B rows total "
        "and a btree index on `(user_id, ts DESC)`. `score_history` is unpartitioned, ~800M rows, "
        "with a single index on `user_id`. Postgres autovacuum is at default settings. There is "
        "a nightly batch job that rebuilds materialized views starting at 02:00 UTC; spikes occur "
        "throughout the day, not just during the batch window. Connection pooling metrics show "
        "PgBouncer waiting connections occasionally hit 8-12 during spikes but never saturate. "
        "CPU on the FastAPI replicas stays below 30% even during spikes. Network round-trip time "
        "between the application and Postgres is consistently 0.4 ms.\n\nBegin your review now.",
    ),
)

PROFILE_SPECS: dict[str, ProfileSpec] = {
    "baseline": ProfileSpec("baseline", None),
    "mtp2": ProfileSpec("mtp2", 2),
    "mtp3": ProfileSpec("mtp3", 3),
}


def build_run_id(mode: str) -> str:
    safe_mode = "".join(character if character.isalnum() or character in "._-" else "_" for character in mode)
    return "local-llm-experiment-" + safe_mode.strip("._-") + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def build_server_command(
    *,
    server: Path,
    model: Path,
    host: str,
    port: int,
    ctx_size: int,
    profile: ProfileSpec,
    alias: str,
    batch_size: int = 4096,
    ubatch_size: int = 1024,
) -> list[str]:
    command = [
        str(server),
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(port),
        "--alias",
        alias,
        "--ctx-size",
        str(ctx_size),
        "--n-gpu-layers",
        "999",
        "--parallel",
        "1",
        "--cont-batching",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--batch-size",
        str(batch_size),
        "--ubatch-size",
        str(ubatch_size),
        "--chat-template-kwargs",
        '{"preserve_thinking": true}',
        "--metrics",
    ]
    if profile.draft_n is not None:
        command.extend(["--spec-type", "mtp", "--spec-draft-n-max", str(profile.draft_n)])
    return command


def run_prompt_suite(
    *,
    base_url: str,
    prompts: tuple[PromptCase, ...] = PROMPTS,
    n_predict: int = 192,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    results = [
        run_prompt_case(
            base_url=base_url,
            prompt_case=prompt_case,
            n_predict=n_predict,
            timeout_seconds=timeout_seconds,
        )
        for prompt_case in prompts
    ]
    return {"results": results, "aggregate": aggregate_prompt_results(results), "ok": all(item["ok"] for item in results)}


def run_prompt_case(
    *,
    base_url: str,
    prompt_case: PromptCase,
    n_predict: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    started = time.monotonic()
    payload = {
        "prompt": prompt_case.prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "stream": False,
    }
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(f"{base_url.rstrip('/')}/completion", json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        return {
            "name": prompt_case.name,
            "ok": False,
            "wall_s": round(time.monotonic() - started, 3),
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }

    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    predicted_n = _optional_int(timings.get("predicted_n"))
    predicted_per_second = _optional_float(timings.get("predicted_per_second"))
    draft_n = _optional_int(timings.get("draft_n")) or 0
    draft_n_accepted = _optional_int(timings.get("draft_n_accepted")) or 0
    return {
        "name": prompt_case.name,
        "ok": predicted_n is not None and predicted_per_second is not None,
        "wall_s": round(time.monotonic() - started, 3),
        "predicted_n": predicted_n,
        "predicted_per_second": predicted_per_second,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "accept_rate": round(draft_n_accepted / draft_n, 4) if draft_n else None,
    }


def aggregate_prompt_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total_predicted = sum(int(item.get("predicted_n") or 0) for item in results)
    total_draft = sum(int(item.get("draft_n") or 0) for item in results)
    total_draft_accepted = sum(int(item.get("draft_n_accepted") or 0) for item in results)
    wall_s_total = round(sum(float(item.get("wall_s") or 0.0) for item in results), 3)
    return {
        "n_requests": len(results),
        "total_predicted": total_predicted,
        "total_draft": total_draft,
        "total_draft_accepted": total_draft_accepted,
        "aggregate_accept_rate": round(total_draft_accepted / total_draft, 4) if total_draft else None,
        "wall_s_total": wall_s_total,
        "average_predicted_per_second": round(total_predicted / wall_s_total, 4) if wall_s_total > 0 else None,
    }


def compare_profiles(profile_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = next((item for item in profile_results if item["profile"] == "baseline"), None)
    if baseline is None:
        return []
    baseline_aggregate = baseline.get("aggregate") if isinstance(baseline.get("aggregate"), dict) else {}
    baseline_wall = _optional_float(baseline_aggregate.get("wall_s_total"))
    comparisons: list[dict[str, Any]] = []
    for item in profile_results:
        if item["profile"] == "baseline":
            continue
        aggregate = item.get("aggregate") if isinstance(item.get("aggregate"), dict) else {}
        wall = _optional_float(aggregate.get("wall_s_total"))
        comparisons.append(
            {
                "profile": item["profile"],
                "speedup_vs_baseline": round(baseline_wall / wall, 4) if baseline_wall and wall else None,
                "aggregate_accept_rate": aggregate.get("aggregate_accept_rate"),
                "wall_s_total": aggregate.get("wall_s_total"),
                "baseline_wall_s_total": baseline_aggregate.get("wall_s_total"),
                "total_draft": aggregate.get("total_draft"),
                "total_draft_accepted": aggregate.get("total_draft_accepted"),
            }
        )
    return comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run llama.cpp PR #22673 MTP prompt benchmark.")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report-root", type=Path, default=Path("reports/benchmarks"))
    parser.add_argument("--mode", default=DEFAULT_MODE)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ctx-size", type=int, default=32768)
    parser.add_argument("--n-predict", type=int, default=192)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument(
        "--profile",
        action="append",
        choices=tuple(PROFILE_SPECS),
        help="Profile to run. Repeatable. Defaults to baseline, mtp2, mtp3.",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    selected_profiles = tuple(args.profile or ("baseline", "mtp2", "mtp3"))
    run_id = build_run_id(args.mode)
    run_root = args.report_root / "raw" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    analytics = AnalyticsWriter(run_root / "analytics.jsonl", run_id=run_id)
    analytics.write(
        "run_started",
        mode=args.mode,
        run_count=len(selected_profiles),
        benchmark="llama.cpp PR #22673 MTP prompt suite",
        source_pr="https://github.com/ggml-org/llama.cpp/pull/22673",
        source_gist="https://gist.github.com/am17an/228edfb84ed082aa88e3865d6fa27090",
        environment=benchmark_environment(),
    )

    profile_results: list[dict[str, Any]] = []
    for profile_name in selected_profiles:
        profile = PROFILE_SPECS[profile_name]
        profile_result = run_profile(
            profile=profile,
            server=args.server,
            model=args.model,
            host=args.host,
            port=args.port,
            ctx_size=args.ctx_size,
            n_predict=args.n_predict,
            timeout_seconds=args.timeout_seconds,
            run_root=run_root,
            analytics=analytics,
        )
        profile_results.append(profile_result)

    comparisons = compare_profiles(profile_results)
    for comparison in comparisons:
        analytics.write("mtp_prompt_comparison", **comparison)

    write_markdown_report(
        report_root=args.report_root,
        run_id=run_id,
        profile_results=profile_results,
        comparisons=comparisons,
        source_pr="https://github.com/ggml-org/llama.cpp/pull/22673",
        source_gist="https://gist.github.com/am17an/228edfb84ed082aa88e3865d6fa27090",
    )
    ok = all(bool(item.get("ok")) for item in profile_results)
    analytics.write("run_completed", mode=args.mode, ok=ok, harness_ok=True)
    return 0 if ok else 1


def run_profile(
    *,
    profile: ProfileSpec,
    server: Path,
    model: Path,
    host: str,
    port: int,
    ctx_size: int,
    n_predict: int,
    timeout_seconds: int,
    run_root: Path,
    analytics: AnalyticsWriter,
) -> dict[str, Any]:
    alias = f"llamacpp-mtp-pr-{profile.name}"
    command = build_server_command(
        server=server,
        model=model,
        host=host,
        port=port,
        ctx_size=ctx_size,
        profile=profile,
        alias=alias,
    )
    base = {"profile": profile.name, "engine": "llama.cpp", "model": model.name, "served_model": alias}
    analytics.write(
        "profile_started",
        **base,
        command=command,
        draft_n=profile.draft_n,
        prompt_count=len(PROMPTS),
        n_predict=n_predict,
        context_window=ctx_size,
    )
    cleanup: list[dict[str, object]] = []
    resource_metrics: list[dict[str, Any]] = []
    process = None
    health: dict[str, Any] = {}
    suite: dict[str, Any] = {"results": [], "aggregate": {}, "ok": False}
    failures: list[dict[str, Any]] = []
    try:
        if is_tcp_port_open(host, port):
            failures.append({"phase": "startup", "error": "port_in_use", "host": host, "port": port})
        elif not server.is_file():
            failures.append({"phase": "startup", "error": "server_missing", "path": str(server)})
        elif not model.is_file():
            failures.append({"phase": "startup", "error": "model_missing", "path": str(model)})
        else:
            process = start_process(
                name=f"llamacpp-mtp-pr-{profile.name}",
                command=command,
                log_path=run_root / "logs" / f"llamacpp-mtp-pr-{profile.name}.log",
                cwd=Path.cwd(),
                env=os.environ,
            )
            health = wait_for_http(
                f"http://{host}:{port}/v1/models",
                timeout_seconds,
                stop_when=lambda: process is not None and process.process.poll() is not None,
            )
            resource_metrics.extend(sample_process_resource_metrics([process], "startup"))
            if not health.get("ok"):
                failures.append({"phase": "startup", "detail": health})
            else:
                suite = run_prompt_suite(
                    base_url=f"http://{host}:{port}",
                    n_predict=n_predict,
                    timeout_seconds=timeout_seconds,
                )
                resource_metrics.extend(sample_process_resource_metrics([process], "prompt_suite"))
                for result in suite["results"]:
                    analytics.write("mtp_prompt_result", **base, prompt=result)
                analytics.write("mtp_prompt_aggregate", **base, aggregate=suite["aggregate"], ok=suite["ok"])
                if not suite["ok"]:
                    failures.append({"phase": "prompt_suite", "failed_prompts": _failed_prompt_names(suite["results"])})
    except Exception as exc:
        failures.append({"phase": "runtime", "error": {"type": type(exc).__name__, "message": str(exc)}})
    finally:
        if process is not None:
            cleanup.append(process.stop())
        for metric in resource_metrics:
            analytics.write("resource_metric", **base, metric=metric)
        analytics.write("process_result", **base, process="engine", health=health, cleanup=cleanup[0] if cleanup else None)
        for item in cleanup:
            if item.get("error"):
                failures.append({"phase": "cleanup", "detail": item})

    ok = not failures and bool(suite.get("ok"))
    result = {
        **base,
        "ok": ok,
        "draft_n": profile.draft_n,
        "command": command,
        "health": health,
        "results": suite["results"],
        "aggregate": suite["aggregate"],
        "resource_metrics": resource_metrics,
        "cleanup": cleanup,
        "failures": failures,
    }
    (run_root / f"llamacpp-mtp-pr-{profile.name}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    analytics.write("profile_completed", **base, ok=ok, failures=failures)
    return result


def write_markdown_report(
    *,
    report_root: Path,
    run_id: str,
    profile_results: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    source_pr: str,
    source_gist: str,
) -> Path:
    analysis_root = report_root / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    path = analysis_root / f"{run_id}.prompt.md"
    lines = [
        f"# {run_id}",
        "",
        "## Scope",
        "",
        f"- PR: {source_pr}",
        f"- Prompt suite: {source_gist}",
        "- Profiles: baseline, MTP draft-n=2, MTP draft-n=3",
        "",
        "## Aggregate",
        "",
        "| Profile | OK | Wall s | Avg tok/s | Accept rate | Draft | Accepted | Speedup vs baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparison_by_profile = {item["profile"]: item for item in comparisons}
    for result in profile_results:
        aggregate = result.get("aggregate") if isinstance(result.get("aggregate"), dict) else {}
        comparison = comparison_by_profile.get(result["profile"], {})
        lines.append(
            "| {profile} | {ok} | {wall} | {tps} | {accept} | {draft} | {accepted} | {speedup} |".format(
                profile=result["profile"],
                ok="yes" if result.get("ok") else "no",
                wall=_display_number(aggregate.get("wall_s_total")),
                tps=_display_number(aggregate.get("average_predicted_per_second")),
                accept=_display_number(aggregate.get("aggregate_accept_rate")),
                draft=aggregate.get("total_draft", ""),
                accepted=aggregate.get("total_draft_accepted", ""),
                speedup=_display_number(comparison.get("speedup_vs_baseline")),
            )
        )
    lines.extend(["", "## Prompt Results", ""])
    for result in profile_results:
        lines.extend(
            [
                f"### {result['profile']}",
                "",
                "| Prompt | OK | Pred | Tok/s | Draft | Accepted | Accept rate | Wall s |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in result.get("results", []):
            lines.append(
                "| {name} | {ok} | {pred} | {tps} | {draft} | {accepted} | {accept} | {wall} |".format(
                    name=item.get("name", ""),
                    ok="yes" if item.get("ok") else "no",
                    pred=item.get("predicted_n", ""),
                    tps=_display_number(item.get("predicted_per_second")),
                    draft=item.get("draft_n", ""),
                    accepted=item.get("draft_n_accepted", ""),
                    accept=_display_number(item.get("accept_rate")),
                    wall=_display_number(item.get("wall_s")),
                )
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _failed_prompt_names(results: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("name")) for item in results if not item.get("ok")]


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _display_number(value: Any) -> str:
    numeric = _optional_float(value)
    if numeric is None:
        return ""
    return f"{numeric:.4g}"


if __name__ == "__main__":
    raise SystemExit(main())
