from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import httpx
import yaml

from benchmarks.config import EngineConfig, ModelConfig, load_benchmark_config
from benchmarks.experiments import ExperimentProfile, apply_command_overrides, load_experiment_config
from benchmarks.omp_config import OmpProviderEntry, patch_omp_config
from benchmarks.processes import ManagedProcess, is_tcp_port_open, start_process, wait_for_http
from benchmarks.run_bench import engine_environment, start_proxy_process
from benchmarks.utils import optional_int, require_mapping, string_tuple


PRODUCTION_CONFIG_PATH = Path("configs/production.yml")
ENGINES_CONFIG_PATH = Path("configs/engines.yml")
EXPERIMENTS_CONFIG_PATH = Path("configs/experiments.yml")
STATE_FILE_NAME = "state.json"


@dataclass(frozen=True)
class LocalServerPlan:
    preset_name: str
    preset: Mapping[str, Any]
    host: str
    engine: EngineConfig
    model: ModelConfig
    profile: ExperimentProfile
    served_model: str
    provider_name: str
    engine_base_url: str
    proxy_base_url: str
    command: list[str]
    cache_namespace: str
    env: Mapping[str, str]
    state_dir: Path
    trace_dir: Path
    log_dir: Path
    omp_context_window: int
    omp_max_tokens: int
    omp_thinking: str
    omp_tools: tuple[str, ...]
    omp_backup_root: Path
    omp_diff_root: Path
    omp_settings: Mapping[str, Any]
    set_default_model_role: bool
    prepend_provider_order: bool
    stream_heartbeat_seconds: float | None

    @property
    def state_path(self) -> Path:
        return self.state_dir / STATE_FILE_NAME

    @property
    def trace_path(self) -> Path:
        return self.trace_dir / f"{self.preset_name}.jsonl"

    @property
    def pair_name(self) -> str:
        return f"production-{self.preset_name}"


def load_local_server_plan(
    *,
    preset_name: str | None = None,
    production_config_path: Path = PRODUCTION_CONFIG_PATH,
    engines_config_path: Path = ENGINES_CONFIG_PATH,
    experiments_config_path: Path = EXPERIMENTS_CONFIG_PATH,
) -> LocalServerPlan:
    production_data = _load_yaml_mapping(production_config_path)
    preset_key = preset_name or str(production_data.get("default_preset", ""))
    if not preset_key:
        raise ValueError(f"{production_config_path} must define default_preset or --preset")
    presets = require_mapping(production_data.get("presets"), "presets")
    preset = require_mapping(presets.get(preset_key), f"presets.{preset_key}")

    benchmark = load_benchmark_config(engines_config_path)
    experiments = load_experiment_config(experiments_config_path)
    base_engine = _find_engine(benchmark, str(preset["engine"]))
    base_model = _find_model(benchmark, str(preset["model"]))
    profile = experiments.profiles[str(preset["profile"])]
    if profile.engine and profile.engine != base_engine.name:
        raise ValueError(f"Profile {profile.name} targets {profile.engine}, not {base_engine.name}")
    if profile.model_filters and base_model.name not in profile.model_filters:
        raise ValueError(f"Profile {profile.name} does not include model {base_model.name}")

    host = str(production_data.get("host") or benchmark.host)
    engine = replace(
        base_engine,
        port=int(preset.get("port", base_engine.port)),
        proxy_port=int(preset.get("proxy_port", base_engine.proxy_port)),
    )
    model = replace(base_model, context_window=profile.context_window) if profile.context_window else base_model
    served_model = str(preset.get("served_model") or engine.served_model_name(model, profile=profile.name))
    provider_name = str(preset.get("provider_name") or f"local-{engine.name}")
    command = apply_command_overrides(
        engine.command(host=host, model=model, served_model=served_model),
        profile.command_overrides,
    )
    command = apply_command_overrides(command, require_mapping(preset.get("command_overrides", {}), "command_overrides"))
    cache_namespace = str(preset.get("cache_namespace") or f"production-{engine.name}-{model.name}")
    env = engine_environment(os.environ, cache_namespace)
    env.update(profile.env_overrides)

    root_state_dir = Path(str(production_data.get("state_dir", "reports/local-server")))
    trace_dir = Path(str(production_data.get("trace_dir", root_state_dir / "traces")))
    log_dir = Path(str(production_data.get("log_dir", root_state_dir / "logs")))
    omp_data = require_mapping(production_data.get("omp", {}), "omp")
    preset_omp = require_mapping(preset.get("omp", {}), f"presets.{preset_key}.omp")
    heartbeat = preset.get("stream_heartbeat_seconds")
    thinking = str(preset_omp.get("thinking") or omp_data.get("default_thinking") or "low")

    return LocalServerPlan(
        preset_name=preset_key,
        preset=preset,
        host=host,
        engine=engine,
        model=model,
        profile=profile,
        served_model=served_model,
        provider_name=provider_name,
        engine_base_url=f"http://{host}:{engine.port}/v1",
        proxy_base_url=f"http://{host}:{engine.proxy_port}/v1",
        command=command,
        cache_namespace=cache_namespace,
        env=env,
        state_dir=root_state_dir,
        trace_dir=trace_dir,
        log_dir=log_dir,
        omp_context_window=int(preset_omp.get("context_window") or model.context_window),
        omp_max_tokens=int(preset_omp.get("max_tokens") or 4096),
        omp_thinking=thinking,
        omp_tools=string_tuple(preset_omp.get("tools")),
        omp_backup_root=Path(str(omp_data.get("backup_root", "backups/omp"))),
        omp_diff_root=Path(str(omp_data.get("diff_root", root_state_dir))),
        omp_settings=require_mapping(omp_data.get("settings", {}), "omp.settings"),
        set_default_model_role=bool(omp_data.get("set_default_model_role", False)),
        prepend_provider_order=bool(omp_data.get("prepend_provider_order", False)),
        stream_heartbeat_seconds=float(heartbeat) if heartbeat is not None else None,
    )


def render_plan(plan: LocalServerPlan) -> dict[str, Any]:
    return {
        "preset": plan.preset_name,
        "description": plan.preset.get("description", ""),
        "engine": plan.engine.name,
        "model": plan.model.name,
        "profile": plan.profile.name,
        "served_model": plan.served_model,
        "provider_name": plan.provider_name,
        "engine_base_url": plan.engine_base_url,
        "proxy_base_url": plan.proxy_base_url,
        "command": plan.command,
        "cwd": str(plan.engine.cwd or Path.cwd()),
        "cache_namespace": plan.cache_namespace,
        "cache": {
            "HOME": plan.env["HOME"],
            "XDG_CACHE_HOME": plan.env["XDG_CACHE_HOME"],
            "HF_HOME": plan.env["HF_HOME"],
            "HF_HUB_CACHE": plan.env["HF_HUB_CACHE"],
        },
        "omp": {
            "context_window": plan.omp_context_window,
            "max_tokens": plan.omp_max_tokens,
            "thinking": plan.omp_thinking,
            "tools": list(plan.omp_tools),
            "default_model_role": _default_model_role(plan) if plan.set_default_model_role else None,
            "prepend_provider_order": plan.prepend_provider_order,
        },
        "paths": {
            "state": str(plan.state_path),
            "trace": str(plan.trace_path),
            "logs": str(plan.log_dir),
        },
    }


def start_server(plan: LocalServerPlan, *, install_omp: bool = True) -> dict[str, Any]:
    existing = read_state(plan.state_path)
    if existing and _process_record_running(existing.get("engine")) and _process_record_running(existing.get("proxy")):
        status = status_report(plan, state=existing)
        if status["engine"]["healthy"] and status["proxy"]["healthy"]:
            return {"ok": True, "already_running": True, "status": status}

    if is_tcp_port_open(plan.host, plan.engine.port):
        raise RuntimeError(f"Engine port {plan.engine.port} is already in use")
    if is_tcp_port_open(plan.host, plan.engine.proxy_port):
        raise RuntimeError(f"Proxy port {plan.engine.proxy_port} is already in use")

    _ensure_runtime_dirs(plan)
    engine = start_process(
        name=f"engine-{plan.pair_name}",
        command=plan.command,
        log_path=plan.log_dir / f"engine-{plan.preset_name}.log",
        cwd=plan.engine.cwd or Path.cwd(),
        env=plan.env,
    )
    try:
        engine_health = wait_for_http(
            f"{plan.engine_base_url}/models",
            900,
            stop_when=lambda: engine.process.poll() is not None,
        )
        if not engine_health.get("ok"):
            raise RuntimeError(f"Engine did not become healthy: {engine_health}")

        proxy = start_proxy_process(
            host=plan.host,
            port=plan.engine.proxy_port,
            target_base_url=plan.engine_base_url,
            trace_path=plan.trace_path,
            run_root=plan.state_dir,
            pair_name=plan.pair_name,
            normalize_message_content=plan.engine.normalize_message_content,
            normalize_system_messages=plan.engine.normalize_system_messages,
            stream_heartbeat_seconds=plan.stream_heartbeat_seconds,
        )
        try:
            proxy_health = wait_for_http(
                f"{plan.proxy_base_url}/models",
                120,
                stop_when=lambda: proxy.process.poll() is not None,
            )
            if not proxy_health.get("ok"):
                raise RuntimeError(f"Proxy did not become healthy: {proxy_health}")

            omp_patch = install_omp_config(plan) if install_omp else None
            state = _state_payload(
                plan=plan,
                engine=engine,
                proxy=proxy,
                engine_health=engine_health,
                proxy_health=proxy_health,
                omp_patch=omp_patch,
            )
            write_state(plan.state_path, state)
            return {"ok": True, "already_running": False, "state": state}
        except Exception:
            proxy.stop()
            raise
    except Exception:
        engine.stop()
        raise


def stop_server(plan: LocalServerPlan) -> dict[str, Any]:
    state = read_state(plan.state_path)
    if not state:
        return {"ok": True, "stopped": [], "state_present": False}
    stopped = [
        _stop_process_record(state.get("proxy")),
        _stop_process_record(state.get("engine")),
    ]
    plan.state_path.unlink(missing_ok=True)
    return {"ok": True, "stopped": stopped, "state_present": True}


def status_report(plan: LocalServerPlan, *, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    current_state = state or read_state(plan.state_path)
    return {
        "preset": plan.preset_name,
        "state_path": str(plan.state_path),
        "state_present": bool(current_state),
        "served_model": plan.served_model,
        "provider_name": plan.provider_name,
        "engine": _service_status(
            name="engine",
            base_url=plan.engine_base_url,
            port=plan.engine.port,
            record=(current_state or {}).get("engine"),
        ),
        "proxy": _service_status(
            name="proxy",
            base_url=plan.proxy_base_url,
            port=plan.engine.proxy_port,
            record=(current_state or {}).get("proxy"),
        ),
    }


def install_omp_config(plan: LocalServerPlan) -> dict[str, str]:
    model_roles = {"default": _default_model_role(plan)} if plan.set_default_model_role else None
    return patch_omp_config(
        entries=[
            OmpProviderEntry(
                engine=plan.engine,
                model=plan.model,
                base_url=plan.proxy_base_url,
                served_model=plan.served_model,
                provider_name=plan.provider_name,
                context_window=plan.omp_context_window,
                max_tokens=plan.omp_max_tokens,
            )
        ],
        backup_root=plan.omp_backup_root,
        diff_root=plan.omp_diff_root,
        settings_overrides=plan.omp_settings,
        model_roles=model_roles,
        prepend_provider_order=plan.prepend_provider_order,
    )


def smoke_server(plan: LocalServerPlan) -> dict[str, Any]:
    models = httpx.get(f"{plan.proxy_base_url}/models", timeout=10)
    payload = {
        "model": plan.served_model,
        "messages": [{"role": "user", "content": "Reply with a short local server status."}],
        "temperature": 0,
        "max_tokens": 32,
    }
    started = time.monotonic()
    response = httpx.post(f"{plan.proxy_base_url}/chat/completions", json=payload, timeout=240)
    elapsed = time.monotonic() - started
    data = _safe_response_json(response)
    text = _completion_text(data)
    return {
        "ok": models.is_success and response.is_success and bool(text.strip()),
        "models_status": models.status_code,
        "chat_status": response.status_code,
        "elapsed_seconds": round(elapsed, 3),
        "served_model": plan.served_model,
        "text": text,
        "error": None if response.is_success else response.text[:1000],
    }


def read_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text())
    return data if isinstance(data, dict) else None


def write_state(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the production local LLM server")
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_command_parser(subparsers, "render")
    start_parser = _add_command_parser(subparsers, "start")
    start_parser.add_argument("--no-omp", action="store_true", help="Start server without updating OMP config")
    _add_command_parser(subparsers, "stop")
    _add_command_parser(subparsers, "status")
    _add_command_parser(subparsers, "install-omp")
    _add_command_parser(subparsers, "smoke")
    args = parser.parse_args(argv)

    plan = load_local_server_plan(preset_name=args.preset, production_config_path=args.config)
    if args.command == "render":
        print(_json(render_plan(plan)))
    elif args.command == "start":
        print(_json(start_server(plan, install_omp=not args.no_omp)))
    elif args.command == "stop":
        print(_json(stop_server(plan)))
    elif args.command == "status":
        print(_json(status_report(plan)))
    elif args.command == "install-omp":
        print(_json(install_omp_config(plan)))
    elif args.command == "smoke":
        print(_json(smoke_server(plan)))
    return 0


def _add_command_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser], name: str) -> argparse.ArgumentParser:
    command_parser = subparsers.add_parser(name)
    command_parser.add_argument("--preset", help="Production preset from configs/production.yml")
    return command_parser


def _state_payload(
    *,
    plan: LocalServerPlan,
    engine: ManagedProcess,
    proxy: ManagedProcess,
    engine_health: Mapping[str, Any],
    proxy_health: Mapping[str, Any],
    omp_patch: Mapping[str, str] | None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preset": plan.preset_name,
        "engine_base_url": plan.engine_base_url,
        "proxy_base_url": plan.proxy_base_url,
        "served_model": plan.served_model,
        "provider_name": plan.provider_name,
        "engine": _process_record(engine, expected_markers=[Path(plan.command[0]).name]),
        "proxy": _process_record(proxy, expected_markers=["benchmarks.run_bench", "_serve-proxy"]),
        "engine_health": dict(engine_health),
        "proxy_health": dict(proxy_health),
        "omp_patch": dict(omp_patch or {}),
    }


def _process_record(process: ManagedProcess, *, expected_markers: list[str]) -> dict[str, Any]:
    return {
        "name": process.name,
        "pid": process.process.pid,
        "pgid": process.process_group_id,
        "command": process.command,
        "expected_markers": expected_markers,
        "log_path": str(process.log_path),
    }


def _stop_process_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {"ok": True, "skipped": True, "reason": "missing process record"}
    pid = optional_int(record.get("pid"))
    pgid = optional_int(record.get("pgid"))
    name = str(record.get("name", "process"))
    if pid is None or not _pid_exists(pid):
        return {"ok": True, "name": name, "pid": pid, "stopped": False, "reason": "not running"}
    if pgid is not None and _process_group_for_pid(pid) != pgid:
        return {"ok": False, "name": name, "pid": pid, "stopped": False, "reason": "pid group changed"}
    markers = [str(marker) for marker in record.get("expected_markers", []) if str(marker)]
    command_line = _process_command(pid)
    if markers and not all(marker in command_line for marker in markers):
        return {"ok": False, "name": name, "pid": pid, "stopped": False, "reason": "command mismatch"}

    target = -pgid if pgid is not None and os.name == "posix" else pid
    os.kill(target, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return {"ok": True, "name": name, "pid": pid, "stopped": True, "forced": False}
        time.sleep(0.1)
    os.kill(target, signal.SIGKILL)
    return {"ok": True, "name": name, "pid": pid, "stopped": True, "forced": True}


def _service_status(*, name: str, base_url: str, port: int, record: Any) -> dict[str, Any]:
    health = _http_health(f"{base_url}/models")
    return {
        "name": name,
        "base_url": base_url,
        "port": port,
        "port_open": is_tcp_port_open("127.0.0.1", port),
        "healthy": health["ok"],
        "health": health,
        "pid": record.get("pid") if isinstance(record, dict) else None,
        "running": _process_record_running(record),
        "log_path": record.get("log_path") if isinstance(record, dict) else None,
    }


def _http_health(url: str) -> dict[str, Any]:
    try:
        response = httpx.get(url, timeout=3)
        return {"ok": response.is_success, "status_code": response.status_code}
    except (httpx.HTTPError, OSError) as exc:
        return {"ok": False, "error": repr(exc)}


def _process_record_running(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    pid = optional_int(record.get("pid"))
    return pid is not None and _pid_exists(pid)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return False
    return True


def _process_group_for_pid(pid: int) -> int | None:
    if os.name != "posix":
        return None
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _process_command(pid: int) -> str:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError, RuntimeError):
        return ""
    return result.stdout.strip()


def _completion_text(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _safe_response_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError):
        return None


def _default_model_role(plan: LocalServerPlan) -> str:
    return f"{plan.provider_name}/{plan.served_model}:{plan.omp_thinking}"


def _ensure_runtime_dirs(plan: LocalServerPlan) -> None:
    for path in (
        plan.state_dir,
        plan.trace_dir,
        plan.log_dir,
        Path(plan.env["HOME"]),
        Path(plan.env["XDG_CACHE_HOME"]),
        Path(plan.env["HF_HOME"]),
        Path(plan.env["HF_HUB_CACHE"]),
    ):
        path.mkdir(parents=True, exist_ok=True)


def _find_engine(config: Any, name: str) -> EngineConfig:
    for engine in (*config.engines, *config.experiment_engines):
        if engine.name == name:
            return engine
    raise KeyError(f"Unknown engine: {name}")


def _find_model(config: Any, name: str) -> ModelConfig:
    for model in (*config.models, *config.large_models, *config.experiment_models):
        if model.name == name:
            return model
    raise KeyError(f"Unknown model: {name}")


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    return require_mapping(data, str(path))


def _json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
