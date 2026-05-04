from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import uvicorn

from benchmarks.config import BenchmarkConfig, EngineConfig, EngineModelPair, load_benchmark_config
from benchmarks.omp_config import OmpProviderEntry, capture_omp_config, patch_omp_config, restore_omp_config
from benchmarks.omp_runner import run_omp_task
from benchmarks.omp_tasks import TASK_NAMES
from benchmarks.openai_probe import (
    run_chat_probe,
    run_json_object_probe,
    run_long_context_recall_probe,
    run_multi_turn_probe,
    run_tool_shape_probe,
)
from benchmarks.processes import ManagedProcess, is_tcp_port_open, start_process, wait_for_http
from benchmarks.proxy import create_proxy_app
from benchmarks.report import write_summary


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
    trace_name: str | None = None
    restore_omp_config: bool = False
    omp_task_timeout_seconds: int = 1800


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
) -> list[dict[str, Any]]:
    defaults = config.request_defaults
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
        "multi_turn": lambda: run_multi_turn_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "json_object": lambda: run_json_object_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "long_context_recall": lambda: run_long_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
    }
    return [probes[name]() for name in probe_names]


def run_pair(
    config: BenchmarkConfig,
    pair: EngineModelPair,
    run_root: Path,
    *,
    context: PairRunContext | None = None,
) -> dict[str, Any]:
    context = context or PairRunContext()
    engine = pair.engine
    model = pair.model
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
        engine_exit_failure = _exited_process_failure("startup", processes[0])
        if engine_exit_failure is not None:
            failures.append(engine_exit_failure)
        elif not health.get("ok"):
            failures.append({"phase": "startup", "detail": health})
        else:
            try:
                api_results = [
                    {
                        "engine": engine.name,
                        "model": model.name,
                        **({"profile": context.profile} if context.profile else {}),
                        "served_model": served_model,
                        "probe": probe,
                    }
                    for probe in run_direct_api_probes(
                        config,
                        pair,
                        engine_base_url,
                        served_model=served_model,
                        probe_names=context.probe_names,
                    )
                ]
            except Exception as exc:
                failures.append(_exception_failure("api_probes", exc))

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
                )
                processes.append(proxy)
                proxy_health = wait_for_http(
                    f"http://{config.host}:{engine.proxy_port}/v1/models",
                    config.request_defaults.timeout_seconds,
                    stop_when=lambda: proxy.process.poll() is not None,
                )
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
                            )
                        ]
                    )
                    for task_name in context.task_names:
                        try:
                            omp_results.append(
                                run_omp_task(
                                    engine=engine,
                                    model=model,
                                    task_name=task_name,
                                    run_root=run_root,
                                    timeout_seconds=context.omp_task_timeout_seconds,
                                    served_model=served_model,
                                    profile=context.profile,
                                )
                            )
                        except Exception as exc:
                            failure = _exception_failure("omp_task", exc)
                            failure["task"] = task_name
                            failures.append(failure)
                            omp_results.append(
                                _failed_omp_result(
                                    pair=pair,
                                    task_name=task_name,
                                    error=exc,
                                    profile=context.profile,
                                    served_model=served_model,
                                )
                            )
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
    )


def start_proxy_process(
    *,
    host: str,
    port: int,
    target_base_url: str,
    trace_path: Path,
    run_root: Path,
    pair_name: str,
    normalize_message_content: bool = False,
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
    args = parser.parse_args(argv)
    app = create_proxy_app(
        target_base_url=args.target_base_url,
        trace_path=args.trace_path,
        normalize_message_content=args.normalize_message_content,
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
        "ok": not failures and _results_ok(api_results, omp_results),
    }


def _results_ok(api_results: list[dict[str, Any]], omp_results: list[dict[str, Any]]) -> bool:
    return all(bool(item.get("probe", {}).get("ok")) for item in api_results) and all(
        bool(item.get("ok")) for item in omp_results
    )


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
