from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import httpx

from benchmarks.openai_probe import estimate_tokens
from benchmarks.processes import (
    ManagedProcess,
    find_free_port,
    sample_process_resource_metrics,
    start_process,
    wait_for_http,
)
from benchmarks.run_bench import engine_environment


CACHE_DEBUG_PATTERN = re.compile(
    r"prompt_cache_save|mid_prefill_cache|cache_fetch|cache_store|stored=|key=",
    re.IGNORECASE,
)
DEFAULT_MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
DEFAULT_SERVED_MODEL = "rapid-prefix-cache-debug-qwen35"
FIXED_ASSISTANT_REPLY = "OK"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return run_debug_repro(args)


def run_debug_repro(args: argparse.Namespace) -> int:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.run_root / f"rapid-prefix-cache-debug-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    port = args.port or find_free_port()
    server_log_path = run_dir / "server.log"
    cache_log_path = run_dir / "cache-debug.log"
    summary_json_path = run_dir / "summary.json"
    summary_md_path = run_dir / "summary.md"
    cache_namespace = args.cache_namespace or run_dir.name

    command = build_rapid_command(
        executable=args.rapid_executable,
        model=args.model,
        host=args.host,
        port=port,
        served_model=args.served_model,
        extra_server_args=args.extra_server_arg,
    )
    env = build_debug_environment(os.environ, cache_namespace)
    process: ManagedProcess | None = None
    health: dict[str, Any] = {}
    turns: list[dict[str, Any]] = []
    resource_metrics: list[dict[str, Any]] = []
    cleanup: dict[str, Any] | None = None
    startup_error: str | None = None

    try:
        process = start_process(
            name="rapid-prefix-cache-debug",
            command=command,
            log_path=server_log_path,
            cwd=Path.cwd(),
            env=env,
        )
        health = wait_for_http(
            f"http://{args.host}:{port}/v1/models",
            args.startup_timeout_seconds,
            stop_when=lambda: process.process.poll() is not None,
        )
        if health.get("ok"):
            turns, resource_metrics = run_growing_prefix_turns(
                base_url=f"http://{args.host}:{port}/v1",
                served_model=args.served_model,
                turns=args.turns,
                initial_token_target=args.initial_token_target,
                append_token_target=args.append_token_target,
                max_tokens=args.max_tokens,
                request_timeout_seconds=args.request_timeout_seconds,
                process=process,
            )
    except Exception as exc:
        startup_error = repr(exc)
    finally:
        if process is not None:
            cleanup = process.stop(timeout=args.stop_timeout_seconds)

    server_log = _read_text(server_log_path)
    cache_lines = filter_cache_debug_lines(server_log)
    cache_log_path.write_text("\n".join(cache_lines) + ("\n" if cache_lines else ""), encoding="utf-8")

    summary = build_summary(
        args=args,
        run_dir=run_dir,
        cache_namespace=cache_namespace,
        command=command,
        port=port,
        health=health,
        startup_error=startup_error,
        turns=turns,
        resource_metrics=resource_metrics,
        cleanup=cleanup,
        server_log_path=server_log_path,
        cache_log_path=cache_log_path,
        summary_json_path=summary_json_path,
        summary_md_path=summary_md_path,
        cache_line_count=len(cache_lines),
    )
    summary_json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_md_path.write_text(render_markdown_summary(summary, cache_lines), encoding="utf-8")

    print(f"debug_run: {run_dir}")
    print(f"summary: {summary_md_path}")
    print(f"server_log: {server_log_path}")
    print(f"cache_log: {cache_log_path}")
    print(f"ready_for_issue_comment: {summary['ready_for_issue_comment']}")
    if summary["ready_for_issue_comment"] or args.allow_empty_cache_log:
        return 0
    return 1


def build_rapid_command(
    *,
    executable: str,
    model: str,
    host: str,
    port: int,
    served_model: str,
    extra_server_args: list[str],
) -> list[str]:
    command = [
        executable,
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        served_model,
        "--continuous-batching",
        "--stream-interval",
        "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--no-thinking",
    ]
    return command + list(extra_server_args)


def build_debug_environment(base_env: Mapping[str, str], cache_namespace: str) -> dict[str, str]:
    env = engine_environment(base_env, cache_namespace)
    env["RAPID_MLX_LOG_LEVEL"] = "DEBUG"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_growing_prefix_turns(
    *,
    base_url: str,
    served_model: str,
    turns: int,
    initial_token_target: int,
    append_token_target: int,
    max_tokens: int,
    request_timeout_seconds: float,
    process: ManagedProcess,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    history: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    resource_metrics: list[dict[str, Any]] = []
    timeout = httpx.Timeout(request_timeout_seconds, connect=30.0)
    with httpx.Client(timeout=timeout) as client:
        for turn_index in range(1, turns + 1):
            target = initial_token_target if turn_index == 1 else append_token_target
            user_content = build_turn_user_content(turn_index=turn_index, target_tokens=target)
            request_messages = build_request_messages(history, user_content)
            result = run_streaming_chat_turn(
                client=client,
                base_url=base_url,
                served_model=served_model,
                messages=request_messages,
                turn_index=turn_index,
                max_tokens=max_tokens,
            )
            result["request_estimated_tokens"] = estimate_messages_tokens(request_messages)
            result["request_message_count"] = len(request_messages)
            result["history_message_count_before"] = len(history)
            results.append(result)
            resource_metrics.extend(sample_process_resource_metrics([process], f"after_turn_{turn_index}"))
            history = append_fixed_assistant_reply(history, user_content)
            if not result.get("ok"):
                break
    return results, resource_metrics


def run_streaming_chat_turn(
    *,
    client: httpx.Client,
    base_url: str,
    served_model: str,
    messages: list[dict[str, str]],
    turn_index: int,
    max_tokens: int,
) -> dict[str, Any]:
    started = time.monotonic()
    chunks: list[str] = []
    status_code: int | None = None
    first_event_seconds: float | None = None
    ttft_seconds: float | None = None
    data_events = 0
    error: str | None = None
    body_snippet = ""
    payload = {
        "model": served_model,
        "messages": messages,
        "stream": True,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        with client.stream("POST", f"{base_url.rstrip('/')}/chat/completions", json=payload) as response:
            status_code = response.status_code
            if response.status_code >= 400:
                body = response.read()
                body_snippet = body.decode("utf-8", errors="replace")[:1000]
                error = f"HTTP {response.status_code}"
            else:
                for line in response.iter_lines():
                    sse_payload = payload_from_sse_line(line)
                    if sse_payload is None:
                        continue
                    data_events += 1
                    if first_event_seconds is None:
                        first_event_seconds = time.monotonic() - started
                    chunk = content_from_stream_payload(sse_payload)
                    if chunk is None:
                        continue
                    if ttft_seconds is None:
                        ttft_seconds = time.monotonic() - started
                    chunks.append(chunk)
    except (httpx.HTTPError, OSError) as exc:
        error = repr(exc)
    elapsed = time.monotonic() - started
    content = "".join(chunks)
    return {
        "turn_index": turn_index,
        "ok": status_code is not None and status_code < 400 and bool(content) and error is None,
        "status_code": status_code,
        "elapsed_seconds": elapsed,
        "first_event_seconds": first_event_seconds,
        "ttft_seconds": ttft_seconds,
        "data_events": data_events,
        "output_estimated_tokens": estimate_tokens(content),
        "output_excerpt": content[:500],
        "error": error,
        "response_body_snippet": body_snippet,
    }


def build_turn_user_content(*, turn_index: int, target_tokens: int) -> str:
    if turn_index == 1:
        header = [
            "Rapid-MLX prefix-cache debug repro for issue 214.",
            "This is turn 1 of a growing multi-turn conversation.",
            "Needle: CACHE_REPRO_NEEDLE=QWEN35_PREFIX_CACHE_214.",
            "Reply exactly OK.",
        ]
        label = "turn1_context"
    else:
        header = [
            "Continue the Rapid-MLX prefix-cache debug repro.",
            f"This is turn {turn_index} after a fixed assistant reply in history.",
            "The previous context should be reusable by prefix cache.",
            "Reply exactly OK.",
        ]
        label = f"turn{turn_index}_append"
    return "\n".join([*header, make_context_block(label, target_tokens), "Reply exactly OK."])


def make_context_block(label: str, target_tokens: int) -> str:
    if target_tokens <= 0:
        return ""
    words: list[str] = []
    index = 0
    while len(words) < target_tokens:
        words.extend(
            [
                f"{label}_{index:05d}",
                "alpha",
                "bravo",
                "charlie",
                "delta",
                "echo",
                "foxtrot",
                "golf",
            ]
        )
        index += 1
    return " ".join(words[:target_tokens])


def build_request_messages(history: list[dict[str, str]], user_content: str) -> list[dict[str, str]]:
    return [*history, {"role": "user", "content": user_content}]


def append_fixed_assistant_reply(history: list[dict[str, str]], user_content: str) -> list[dict[str, str]]:
    return [
        *history,
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": FIXED_ASSISTANT_REPLY},
    ]


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(message.get("content", "")) for message in messages)


def payload_from_sse_line(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    data = line.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def content_from_stream_payload(payload: Mapping[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return None
    for key in ("content", "reasoning_content"):
        content = delta.get(key)
        if isinstance(content, str) and content:
            return content
    return None


def filter_cache_debug_lines(log_text: str) -> list[str]:
    return [line for line in log_text.splitlines() if CACHE_DEBUG_PATTERN.search(line)]


def build_summary(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    cache_namespace: str,
    command: list[str],
    port: int,
    health: dict[str, Any],
    startup_error: str | None,
    turns: list[dict[str, Any]],
    resource_metrics: list[dict[str, Any]],
    cleanup: dict[str, Any] | None,
    server_log_path: Path,
    cache_log_path: Path,
    summary_json_path: Path,
    summary_md_path: Path,
    cache_line_count: int,
) -> dict[str, Any]:
    turn_capture_ok = len(turns) == args.turns and all(bool(turn.get("ok")) for turn in turns)
    startup_ok = bool(health.get("ok")) and startup_error is None
    ready_for_issue_comment = startup_ok and turn_capture_ok and cache_line_count > 0
    return {
        "run_id": run_dir.name,
        "ok": startup_ok and turn_capture_ok,
        "ready_for_issue_comment": ready_for_issue_comment,
        "model": args.model,
        "served_model": args.served_model,
        "host": args.host,
        "port": port,
        "rapid_executable": args.rapid_executable,
        "rapid_log_level": "DEBUG",
        "cache_namespace": cache_namespace,
        "turns_requested": args.turns,
        "initial_token_target": args.initial_token_target,
        "append_token_target": args.append_token_target,
        "max_tokens": args.max_tokens,
        "command": command,
        "health": health,
        "startup_error": startup_error,
        "turns": turns,
        "resource_metrics": resource_metrics,
        "cleanup": cleanup,
        "cache_debug_line_count": cache_line_count,
        "artifacts": {
            "run_dir": str(run_dir),
            "summary_json": str(summary_json_path),
            "summary_md": str(summary_md_path),
            "server_log": str(server_log_path),
            "cache_debug_log": str(cache_log_path),
        },
    }


def render_markdown_summary(summary: Mapping[str, Any], cache_lines: list[str]) -> str:
    turns = summary.get("turns", [])
    lines = [
        "# Rapid-MLX Prefix Cache Debug Repro",
        "",
        f"- Run ID: {summary.get('run_id')}",
        f"- Ready for issue comment: {summary.get('ready_for_issue_comment')}",
        f"- Capture OK: {summary.get('ok')}",
        f"- Model: {summary.get('model')}",
        f"- Rapid log level: {summary.get('rapid_log_level')}",
        f"- Cache debug lines: {summary.get('cache_debug_line_count')}",
        "",
        "## Command",
        "",
        "```bash",
        " ".join(str(part) for part in summary.get("command", [])),
        "```",
        "",
        "## Turns",
        "",
        "| Turn | OK | Request est. tokens | Elapsed s | First event s | TTFT s | Output excerpt | Error |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for turn in turns if isinstance(turns, list) else []:
        if not isinstance(turn, Mapping):
            continue
        lines.append(
            "| {turn} | {ok} | {tokens} | {elapsed} | {first} | {ttft} | {excerpt} | {error} |".format(
                turn=turn.get("turn_index"),
                ok=turn.get("ok"),
                tokens=turn.get("request_estimated_tokens"),
                elapsed=_format_seconds(turn.get("elapsed_seconds")),
                first=_format_seconds(turn.get("first_event_seconds")),
                ttft=_format_seconds(turn.get("ttft_seconds")),
                excerpt=_markdown_cell(str(turn.get("output_excerpt") or "")),
                error=_markdown_cell(str(turn.get("error") or "")),
            )
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
        ]
    )
    artifacts = summary.get("artifacts", {})
    if isinstance(artifacts, Mapping):
        for name, path in artifacts.items():
            lines.append(f"- {name}: `{path}`")
    lines.extend(
        [
            "",
            "## Filtered Cache Debug Lines",
            "",
        ]
    )
    if cache_lines:
        lines.append("```text")
        lines.extend(cache_lines[:200])
        if len(cache_lines) > 200:
            lines.append(f"... truncated {len(cache_lines) - 200} additional matching lines; see cache-debug.log")
        lines.append("```")
    else:
        lines.append("No lines matched `prompt_cache_save|mid_prefill_cache|cache_fetch|cache_store|stored=|key=`.")
    lines.append("")
    return "\n".join(lines)


def _format_seconds(value: Any) -> str:
    if isinstance(value, int | float):
        return f"{value:.3f}"
    return ""


def _markdown_cell(value: str) -> str:
    return value.replace("\n", " ").replace("|", "\\|")[:160]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture a Rapid-MLX Qwen35 prefix-cache DEBUG repro.")
    parser.add_argument("--rapid-executable", default=".venvs/rapid-mlx/bin/rapid-mlx")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--served-model", default=DEFAULT_SERVED_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--initial-token-target", type=int, default=30_000)
    parser.add_argument("--append-token-target", type=int, default=4_000)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--startup-timeout-seconds", type=int, default=900)
    parser.add_argument("--request-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--stop-timeout-seconds", type=float, default=20.0)
    parser.add_argument("--run-root", type=Path, default=Path("reports/benchmarks/debug"))
    parser.add_argument("--cache-namespace", default=None)
    parser.add_argument("--extra-server-arg", action="append", default=[])
    parser.add_argument("--allow-empty-cache-log", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
