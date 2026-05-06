from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import uvicorn

from benchmarks.cache_cleanup import clean_engine_caches, project_root_from_environment
from benchmarks.config import BenchmarkConfig, EngineConfig, EngineModelPair, load_benchmark_config
from benchmarks.omp_config import OmpProviderEntry, capture_omp_config, patch_omp_config, restore_omp_config
from benchmarks.omp_runner import run_omp_task, run_omp_task_with_retries
from benchmarks.omp_tasks import TASK_NAMES
from benchmarks.openai_probe import (
    run_context_recall_probe,
    run_context_lifecycle_probe,
    run_chat_probe,
    run_json_object_probe,
    run_long_context_recall_probe,
    run_multi_turn_probe,
    run_streaming_tool_shape_probe,
    run_tool_shape_probe,
)
from benchmarks.processes import (
    ManagedProcess,
    is_tcp_port_open,
    sample_process_resource_metrics,
    start_process,
    wait_for_http,
)
from benchmarks.proxy import create_proxy_app
from benchmarks.report import write_summary


CONTEXT_RECALL_TOKEN_BUDGETS = {
    # Keep named context probes below the hard window. The whitespace estimator
    # undercounts Qwen/oMLX tokenization by a few percent once wrapper text is included.
    "context_recall_32k": 30_720,
    "context_recall_135k": 126_976,
    "context_recall_200k": 188_416,
}

DIRECT_API_PROBE_NAMES = ("chat_short", "chat_stream", "throughput_short", "tool_shape")


@dataclass(frozen=True)
class PairRunContext:
    profile: str | None = None
    command: list[str] | None = None
    served_model: str | None = None
    cache_namespace: str | None = None
    env_overrides: Mapping[str, str] | None = None
    task_names: tuple[str, ...] = TASK_NAMES
    probe_names: tuple[str, ...] = DIRECT_API_PROBE_NAMES
    post_task_probe_names: tuple[str, ...] = ()
    trace_name: str | None = None
    restore_omp_config: bool = False
    omp_task_timeout_seconds: int = 1800
    fail_fast_probes: tuple[str, ...] = ()
    fail_fast_tasks: tuple[str, ...] = ()
    request_timeout_seconds: int | None = None
    context_window: int | None = None
    omp_provider_name: str | None = None
    omp_provider_context_window: int | None = None
    omp_provider_max_tokens: int | None = None
    omp_compat_overrides: Mapping[str, Any] | None = None
    omp_settings_overrides: Mapping[str, Any] | None = None
    omp_thinking: str | None = "low"
    omp_tools: tuple[str, ...] | None = None
    omp_task_tools: Mapping[str, tuple[str, ...]] | None = None
    omp_disable_skills: bool = False
    omp_disable_rules: bool = False
    omp_disable_extensions: bool = False
    omp_disable_title: bool = False
    omp_retry_attempts: int = 1


def build_run_id() -> str:
    return "local-llm-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def filter_pairs(pairs: list[EngineModelPair], model_filter: str | None) -> list[EngineModelPair]:
    if not model_filter:
        return pairs
    return [pair for pair in pairs if pair.model.name == model_filter]


def benchmark_environment() -> dict[str, str]:
    keys = ["PROJECT_ROOT", "HF_HOME", "HF_HUB_CACHE"]
    return {key: os.environ.get(key, "") for key in keys}


def engine_environment(base_env: Mapping[str, str], cache_namespace: str) -> dict[str, str]:
    env = dict(base_env)
    project_root = Path(env.get("PROJECT_ROOT") or Path.cwd())
    cache_root = project_root / ".cache"
    engine_cache_root = cache_root / "engines" / _safe_cache_namespace(cache_namespace)
    env["HOME"] = str(engine_cache_root / "home")
    env["XDG_CACHE_HOME"] = str(engine_cache_root / "xdg")
    env["HF_HOME"] = str(cache_root / "huggingface")
    env["HF_HUB_CACHE"] = str(cache_root / "huggingface" / "hub")
    return env


def _safe_cache_namespace(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
    return safe.strip("._-") or "engine"


def run_direct_api_probes(
    config: BenchmarkConfig,
    pair: EngineModelPair,
    base_url: str,
    *,
    served_model: str | None = None,
    probe_names: tuple[str, ...] = DIRECT_API_PROBE_NAMES,
    fail_fast_probe_names: tuple[str, ...] = (),
    request_timeout_seconds: int | None = None,
) -> list[dict[str, Any]]:
    defaults = (
        replace(config.request_defaults, timeout_seconds=request_timeout_seconds)
        if request_timeout_seconds
        else config.request_defaults
    )
    model_name = served_model or pair.served_model
    probes = {
        "chat_short": lambda: run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="chat_short",
            prompt="Answer with exactly: local benchmark ready",
        ).to_dict(),
        "chat_stream": lambda: run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="chat_stream",
            prompt="Count from one to ten.",
            stream=True,
        ).to_dict(),
        "throughput_short": lambda: run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="throughput_short",
            prompt="Write a concise paragraph about local inference benchmarking.",
        ).to_dict(),
        "tool_shape": lambda: run_tool_shape_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "tool_required": lambda: run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required",
            required=True,
        ).to_dict(),
        "tool_required_stream": lambda: run_streaming_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "tool_required_32k": lambda: run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_32k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            context_marker="tool-32k",
        ).to_dict(),
        "tool_required_135k": lambda: run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_135k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            context_marker="tool-135k",
        ).to_dict(),
        "tool_required_200k": lambda: run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_200k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            context_marker="tool-200k",
        ).to_dict(),
        "multi_turn": lambda: run_multi_turn_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "json_object": lambda: run_json_object_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "json_object_32k": lambda: run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_32k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            context_marker="json-32k",
        ).to_dict(),
        "json_object_135k": lambda: run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_135k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            context_marker="json-135k",
        ).to_dict(),
        "json_object_200k": lambda: run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_200k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            context_marker="json-200k",
        ).to_dict(),
        "long_context_recall": lambda: run_long_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "context_recall_32k": lambda: run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_32k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            head_marker="cedar-32k",
            tail_marker="maple-32k",
        ).to_dict(),
        "context_recall_135k": lambda: run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_135k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            head_marker="cedar-135k",
            tail_marker="maple-135k",
        ).to_dict(),
        "context_recall_200k": lambda: run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_200k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            head_marker="cedar-200k",
            tail_marker="maple-200k",
        ).to_dict(),
        "context_lifecycle_200k": lambda: run_context_lifecycle_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_lifecycle_200k",
            target_tokens=170_000,
            head_marker="lifecycle-cedar-200k",
            tail_marker="lifecycle-maple-200k",
        ).to_dict(),
    }
    results: list[dict[str, Any]] = []
    fail_fast = set(fail_fast_probe_names)
    for name in probe_names:
        result = probes[name]()
        results.append(result)
        if name in fail_fast and not result.get("ok"):
            break
    return results


def _omp_tools_for_task(
    task_name: str,
    *,
    default_tools: tuple[str, ...] | None,
    task_tools: Mapping[str, tuple[str, ...]] | None,
) -> tuple[str, ...] | None:
    if not task_tools or task_name not in task_tools:
        return default_tools
    return tuple(task_tools[task_name]) or None


def run_pair(
    config: BenchmarkConfig,
    pair: EngineModelPair,
    run_root: Path,
    *,
    context: PairRunContext | None = None,
) -> dict[str, Any]:
    context = context or PairRunContext()
    engine = pair.engine
    model = replace(pair.model, context_window=context.context_window) if context.context_window else pair.model
    served_model = context.served_model or pair.served_model
    pair_name = context.trace_name or _pair_run_name(pair, context.profile)
    cache_namespace = context.cache_namespace or pair_name
    engine_base_url = f"http://{config.host}:{engine.port}/v1"
    proxy_base_url = f"http://{config.host}:{engine.proxy_port}/v1"
    processes: list[ManagedProcess] = []
    cleanup: list[dict[str, object]] = []
    failures: list[dict[str, Any]] = []
    api_results: list[dict[str, Any]] = []
    omp_results: list[dict[str, Any]] = []
    resource_metrics: list[dict[str, Any]] = []
    health: dict[str, Any] = {}
    proxy_health: dict[str, Any] = {}
    omp_config: dict[str, str] | None = None
    omp_restore: dict[str, Any] | None = None
    omp_snapshot: Any = None
    command = context.command or engine.command(host=config.host, model=model, served_model=served_model)
    process_cwd = _engine_cwd(engine)
    process_command = _command_for_cwd(command, cwd=process_cwd)
    process_env = engine_environment(os.environ, cache_namespace)
    process_env.update(context.env_overrides or {})

    try:
        if is_tcp_port_open(config.host, engine.port):
            failures.append(
                {
                    "phase": "startup",
                    "detail": {
                        "error": "port_in_use",
                        "host": config.host,
                        "port": engine.port,
                    },
                }
            )
            return _pair_result(
                pair=pair,
                profile=context.profile,
                served_model=served_model,
                cache_namespace=cache_namespace,
                command=command,
                health=health,
                proxy_health=proxy_health,
                api_results=api_results,
                omp_results=omp_results,
                failures=failures,
                cleanup=cleanup,
                omp_config=omp_config,
                omp_config_restore=omp_restore,
                resource_metrics=resource_metrics,
            )
        processes.append(
            start_process(
                name=pair_name,
                command=process_command,
                log_path=run_root / "logs" / f"{pair_name}.log",
                cwd=process_cwd,
                env=process_env,
            )
        )
        health = wait_for_http(
            f"http://{config.host}:{engine.port}/v1/models",
            config.request_defaults.timeout_seconds,
            stop_when=lambda: processes[0].process.poll() is not None,
        )
        resource_metrics.extend(sample_process_resource_metrics(processes, "engine_startup"))
        engine_exit_failure = _exited_process_failure("startup", processes[0])
        if engine_exit_failure is not None:
            failures.append(engine_exit_failure)
        elif not health.get("ok"):
            failures.append({"phase": "startup", "detail": health})
        else:
            try:
                api_results = _api_probe_results(
                    config=config,
                    pair=pair,
                    base_url=engine_base_url,
                    engine_name=engine.name,
                    model_name=model.name,
                    profile=context.profile,
                    served_model=served_model,
                    probe_names=context.probe_names,
                    fail_fast_probe_names=context.fail_fast_probes,
                    request_timeout_seconds=context.request_timeout_seconds,
                    phase="pre_task",
                )
                resource_metrics.extend(sample_process_resource_metrics(processes, "api_probes"))
            except Exception as exc:
                failures.append(_exception_failure("api_probes", exc))

            gate_failed = _failed_probe_names(api_results, context.fail_fast_probes)
            if gate_failed:
                failures.append({"phase": "api_probe_gate", "failed_probes": gate_failed})
            else:
                try:
                    trace_path = run_root / "traces" / f"{pair_name}.jsonl"
                    proxy = start_proxy_process(
                        host=config.host,
                        port=engine.proxy_port,
                        target_base_url=engine_base_url,
                        trace_path=trace_path,
                        run_root=run_root,
                        pair_name=pair_name,
                        normalize_message_content=engine.normalize_message_content,
                        normalize_system_messages=engine.normalize_system_messages,
                    )
                    processes.append(proxy)
                    proxy_health = wait_for_http(
                        f"http://{config.host}:{engine.proxy_port}/v1/models",
                        config.request_defaults.timeout_seconds,
                        stop_when=lambda: proxy.process.poll() is not None,
                    )
                    resource_metrics.extend(sample_process_resource_metrics(processes, "proxy_startup"))
                    proxy_exit_failure = _exited_process_failure("proxy_startup", proxy)
                    if proxy_exit_failure is not None:
                        failures.append(proxy_exit_failure)
                    elif not proxy_health.get("ok"):
                        failures.append({"phase": "proxy_startup", "detail": proxy_health})
                    else:
                        if context.restore_omp_config:
                            omp_snapshot = capture_omp_config()
                        omp_config = patch_omp_config(
                            entries=[
                                OmpProviderEntry(
                                    engine=engine,
                                    model=model,
                                    base_url=proxy_base_url,
                                    served_model=served_model,
                                    provider_name=context.omp_provider_name,
                                    context_window=context.omp_provider_context_window,
                                    max_tokens=context.omp_provider_max_tokens,
                                    compat_overrides=context.omp_compat_overrides,
                                )
                            ],
                            settings_overrides=context.omp_settings_overrides,
                        )
                        task_gate_failed = False
                        for task_name in context.task_names:
                            try:
                                task_kwargs = {
                                    "engine": engine,
                                    "model": model,
                                    "task_name": task_name,
                                    "run_root": run_root,
                                    "timeout_seconds": context.omp_task_timeout_seconds,
                                    "served_model": served_model,
                                    "provider_name": context.omp_provider_name,
                                    "profile": context.profile,
                                    "thinking": context.omp_thinking,
                                    "tools": _omp_tools_for_task(
                                        task_name,
                                        default_tools=context.omp_tools,
                                        task_tools=context.omp_task_tools,
                                    ),
                                    "disable_skills": context.omp_disable_skills,
                                    "disable_rules": context.omp_disable_rules,
                                    "disable_extensions": context.omp_disable_extensions,
                                    "disable_title": context.omp_disable_title,
                                }
                                if context.omp_retry_attempts > 1:
                                    omp_result = run_omp_task_with_retries(
                                        **task_kwargs,
                                        retry_attempts=context.omp_retry_attempts,
                                    )
                                else:
                                    omp_result = run_omp_task(**task_kwargs)
                                omp_results.append(omp_result)
                            except Exception as exc:
                                failure = _exception_failure("omp_task", exc)
                                failure["task"] = task_name
                                failures.append(failure)
                                omp_result = _failed_omp_result(
                                    pair=pair,
                                    task_name=task_name,
                                    error=exc,
                                    profile=context.profile,
                                    served_model=served_model,
                                )
                                omp_results.append(omp_result)
                            if _omp_task_gate_failed(omp_result, context.fail_fast_tasks):
                                failures.append({"phase": "omp_task_gate", "failed_tasks": [task_name]})
                                task_gate_failed = True
                                break
                        resource_metrics.extend(sample_process_resource_metrics(processes, "omp_tasks"))
                        if context.post_task_probe_names and not task_gate_failed:
                            try:
                                api_results.extend(
                                    _api_probe_results(
                                        config=config,
                                        pair=pair,
                                        base_url=engine_base_url,
                                        engine_name=engine.name,
                                        model_name=model.name,
                                        profile=context.profile,
                                        served_model=served_model,
                                        probe_names=context.post_task_probe_names,
                                        request_timeout_seconds=context.request_timeout_seconds,
                                        phase="post_task",
                                    )
                                )
                                resource_metrics.extend(sample_process_resource_metrics(processes, "post_task_api_probes"))
                            except Exception as exc:
                                failures.append(_exception_failure("post_task_api_probes", exc))
                except Exception as exc:
                    failures.append(_exception_failure("omp_setup", exc))
    except Exception as exc:
        failures.append(_exception_failure("startup", exc))
    finally:
        cleanup.extend(_stop_processes(processes))
        if omp_snapshot is not None:
            try:
                restore_omp_config(omp_snapshot)
                omp_restore = {"ok": True}
            except Exception as exc:
                omp_restore = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
                failures.append({"phase": "omp_restore", **omp_restore})
        failures.extend(_cleanup_failures(cleanup))

    return _pair_result(
        pair=pair,
        profile=context.profile,
        served_model=served_model,
        cache_namespace=cache_namespace,
        command=command,
        health=health,
        proxy_health=proxy_health,
        api_results=api_results,
        omp_results=omp_results,
        failures=failures,
        cleanup=cleanup,
        omp_config=omp_config,
        omp_config_restore=omp_restore,
        resource_metrics=resource_metrics,
    )


def _api_probe_results(
    *,
    config: BenchmarkConfig,
    pair: EngineModelPair,
    base_url: str,
    engine_name: str,
    model_name: str,
    profile: str | None,
    served_model: str,
    probe_names: tuple[str, ...],
    fail_fast_probe_names: tuple[str, ...] = (),
    request_timeout_seconds: int | None = None,
    phase: str,
) -> list[dict[str, Any]]:
    return [
        {
            "engine": engine_name,
            "model": model_name,
            **({"profile": profile} if profile else {}),
            "served_model": served_model,
            "probe": {**probe, "phase": phase},
        }
        for probe in run_direct_api_probes(
            config,
            pair,
            base_url,
            served_model=served_model,
            probe_names=probe_names,
            fail_fast_probe_names=fail_fast_probe_names,
            request_timeout_seconds=request_timeout_seconds,
        )
    ]


def start_proxy_process(
    *,
    host: str,
    port: int,
    target_base_url: str,
    trace_path: Path,
    run_root: Path,
    pair_name: str,
    normalize_message_content: bool = False,
    normalize_system_messages: bool = False,
) -> ManagedProcess:
    command = [
        sys.executable,
        "-m",
        "benchmarks.run_bench",
        "_serve-proxy",
        "--host",
        host,
        "--port",
        str(port),
        "--target-base-url",
        target_base_url,
        "--trace-path",
        str(trace_path),
    ]
    if normalize_message_content:
        command.append("--normalize-message-content")
    if normalize_system_messages:
        command.append("--normalize-system-messages")
    return start_process(
        name=f"proxy-{pair_name}",
        command=command,
        log_path=run_root / "logs" / f"proxy-{pair_name}.log",
        cwd=Path.cwd(),
        env=os.environ,
    )


def serve_proxy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--target-base-url", required=True)
    parser.add_argument("--trace-path", type=Path, required=True)
    parser.add_argument("--normalize-message-content", action="store_true")
    parser.add_argument("--normalize-system-messages", action="store_true")
    args = parser.parse_args(argv)
    app = create_proxy_app(
        target_base_url=args.target_base_url,
        trace_path=args.trace_path,
        normalize_message_content=args.normalize_message_content,
        normalize_system_messages=args.normalize_system_messages,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_serve-proxy":
        return serve_proxy(argv[1:])

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-filter", type=str)
    args = parser.parse_args(argv)
    config = load_benchmark_config(args.config)
    try:
        clean_engine_caches(project_root_from_environment())
    except Exception as exc:
        print(f"failed to clean engine caches: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    run_id = build_run_id()
    run_root = config.report_root / "raw" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    pair_results = []
    api_results = []
    omp_results = []
    for pair in filter_pairs(config.engine_model_pairs(), args.model_filter):
        result = run_pair(config, pair, run_root)
        pair_results.append(result)
        api_results.extend(result["api_results"])
        omp_results.extend(result["omp_results"])
        result_path = run_root / f"{pair.engine.name}-{pair.model.name}.json"
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary(
        config.report_root,
        {
            "run_id": run_id,
            "environment": benchmark_environment(),
            "pairs": pair_results,
            "api_results": api_results,
            "omp_results": omp_results,
        },
    )
    return 0 if all(bool(result.get("ok")) for result in pair_results) else 1


def _pair_result(
    *,
    pair: EngineModelPair,
    profile: str | None,
    served_model: str,
    cache_namespace: str,
    command: list[str],
    health: dict[str, Any],
    proxy_health: dict[str, Any],
    api_results: list[dict[str, Any]],
    omp_results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    cleanup: list[dict[str, object]],
    omp_config: dict[str, str] | None,
    omp_config_restore: dict[str, Any] | None,
    resource_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "engine": pair.engine.name,
        "model": pair.model.name,
        **({"profile": profile} if profile else {}),
        "served_model": served_model,
        "cache_namespace": cache_namespace,
        "command": command,
        "health": health,
        "proxy_health": proxy_health,
        "api_results": api_results,
        "omp_results": omp_results,
        "failures": failures,
        "cleanup": cleanup,
        "omp_config": omp_config,
        "omp_config_restore": omp_config_restore,
        "resource_metrics": resource_metrics,
        "ok": not failures and _results_ok(api_results, omp_results),
    }


def _results_ok(api_results: list[dict[str, Any]], omp_results: list[dict[str, Any]]) -> bool:
    return all(bool(item.get("probe", {}).get("ok")) for item in api_results) and all(
        bool(item.get("ok")) for item in omp_results
    )


def _failed_probe_names(api_results: list[dict[str, Any]], probe_names: tuple[str, ...]) -> list[str]:
    if not probe_names:
        return []
    required = set(probe_names)
    failed = []
    for item in api_results:
        probe = item.get("probe", item) if isinstance(item, dict) else {}
        if not isinstance(probe, dict):
            continue
        name = probe.get("name")
        if name in required and not probe.get("ok"):
            failed.append(str(name))
    return failed


def _omp_task_gate_failed(result: dict[str, Any], task_names: tuple[str, ...]) -> bool:
    if not task_names or result.get("task") not in set(task_names):
        return False
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    return not result.get("ok") or int(parsed.get("tool_execution_count", 0)) == 0


def _stop_processes(processes: list[ManagedProcess]) -> list[dict[str, object]]:
    cleanup = []
    for process in reversed(processes):
        try:
            cleanup.append(process.stop())
        except Exception as exc:
            cleanup.append(
                {
                    "name": getattr(process, "name", "unknown"),
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
    cleanup.reverse()
    return cleanup


def _exited_process_failure(phase: str, process: ManagedProcess) -> dict[str, Any] | None:
    returncode = process.process.poll()
    if returncode is None:
        return None
    return {
        "phase": phase,
        "returncode": returncode,
        "log_path": str(process.log_path),
        "command": process.command,
    }


def _cleanup_failures(cleanup: list[dict[str, object]]) -> list[dict[str, Any]]:
    failures = []
    for entry in cleanup:
        error = entry.get("error")
        if isinstance(error, dict):
            failures.append(
                {
                    "phase": "cleanup",
                    "process": entry.get("name", "unknown"),
                    "error": error,
                }
            )
    return failures


def _engine_cwd(engine: EngineConfig) -> Path:
    return engine.cwd or Path.cwd()


def _command_for_cwd(command: list[str], *, cwd: Path) -> list[str]:
    if not command or cwd == Path.cwd():
        return command
    executable = Path(command[0])
    if executable.is_absolute() or executable.parent == Path("."):
        return command
    return [str((Path.cwd() / executable).absolute()), *command[1:]]


def _exception_failure(phase: str, exc: Exception) -> dict[str, Any]:
    return {"phase": phase, "error": {"type": type(exc).__name__, "message": str(exc)}}


def _pair_run_name(pair: EngineModelPair, profile: str | None) -> str:
    name = f"{pair.engine.name}-{pair.model.name}"
    if profile:
        return f"{name}-{profile}"
    return name


def _failed_omp_result(
    *,
    pair: EngineModelPair,
    task_name: str,
    error: Exception,
    profile: str | None = None,
    served_model: str | None = None,
) -> dict[str, Any]:
    return {
        "engine": pair.engine.name,
        "model": pair.model.name,
        **({"profile": profile} if profile else {}),
        "served_model": served_model or pair.served_model,
        "task": task_name,
        "ok": False,
        "parsed": {"json_ok": False, "tool_execution_count": 0, "tool_names": [], "final_text": ""},
        "validation": {"ok": False, "skipped": True, "reason": "orchestrator caught task exception"},
        "error": {"type": type(error).__name__, "message": str(error)},
    }


if __name__ == "__main__":
    raise SystemExit(main())
