from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from benchmarks.task_quality import tool_efficiency_penalty

import yaml

from benchmarks.config import BenchmarkConfig, EngineConfig, EngineModelPair, ModelConfig


DEFAULT_BUCKET_WEIGHTS = {
    "reliability": 0.25,
    "tool_behavior": 0.25,
    "speed": 0.25,
    "resource_behavior": 0.25,
}
RESOURCE_COMFORT_FRACTION = 0.35
RESOURCE_PRESSURE_FRACTION = 0.75
RESOURCE_FALLBACK_MEMORY_MB = 64_000.0


@dataclass(frozen=True)
class ExperimentProfile:
    name: str
    engine: str | None
    command_overrides: Mapping[str, Any]
    env_overrides: Mapping[str, str] = field(default_factory=dict)
    description: str = ""
    cache_namespace: str | None = None
    model_filters: tuple[str, ...] = ()
    context_window: int | None = None
    extra_probes: tuple[str, ...] = ()
    post_task_probes: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    omp_overrides: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentMode:
    name: str
    profiles: tuple[str, ...]
    engines: tuple[str, ...]
    model_filters: tuple[str, ...]
    probes: tuple[str, ...]
    tasks: tuple[str, ...]
    description: str = ""
    task_timeout_seconds: int = 1800
    fail_fast_probes: tuple[str, ...] = ()
    fail_fast_tasks: tuple[str, ...] = ()
    request_timeout_seconds: int | None = None
    post_task_probes: tuple[str, ...] = ()
    bonus_tasks: tuple[str, ...] = ()
    bonus_min_score: float | None = None
    retry_attempts: int = 1
    run_order: str = "engine_profile"


@dataclass(frozen=True)
class ExperimentRun:
    mode: str
    profile: ExperimentProfile
    pair: EngineModelPair
    engine: EngineConfig
    model: ModelConfig
    served_model: str
    command: list[str]
    cache_namespace: str
    probes: tuple[str, ...]
    tasks: tuple[str, ...]
    post_task_probes: tuple[str, ...] = ()
    task_timeout_seconds: int = 1800
    fail_fast_probes: tuple[str, ...] = ()
    fail_fast_tasks: tuple[str, ...] = ()
    request_timeout_seconds: int | None = None
    context_window: int | None = None
    env_overrides: Mapping[str, str] = field(default_factory=dict)
    omp_overrides: Mapping[str, Any] = field(default_factory=dict)
    bonus_tasks: tuple[str, ...] = ()
    bonus_min_score: float | None = None
    retry_attempts: int = 1

    @property
    def name(self) -> str:
        return f"{self.engine.name}-{self.model.name}-{self.profile.name}"


@dataclass(frozen=True)
class ExperimentConfig:
    profiles: Mapping[str, ExperimentProfile]
    run_modes: Mapping[str, ExperimentMode]
    metric_weights: Mapping[str, float]

    def expand_runs(self, benchmark: BenchmarkConfig, mode_name: str) -> list[ExperimentRun]:
        mode = self.run_modes[mode_name]
        pair_source = (
            benchmark.experiment_engine_model_pairs()
            if hasattr(benchmark, "experiment_engine_model_pairs")
            else benchmark.engine_model_pairs()
        )
        pairs = [
            pair
            for pair in pair_source
            if (not mode.engines or pair.engine.name in mode.engines)
            and (not mode.model_filters or pair.model.name in mode.model_filters)
        ]
        pair_profiles = (
            (
                (pair, self.profiles[profile_name])
                for profile_name in mode.profiles
                for pair in pairs
            )
            if mode.run_order == "profile"
            else (
                (pair, self.profiles[profile_name])
                for pair in pairs
                for profile_name in mode.profiles
            )
        )
        runs: list[ExperimentRun] = []
        for pair, profile in pair_profiles:
            if profile.engine and profile.engine != pair.engine.name:
                continue
            if profile.model_filters and pair.model.name not in profile.model_filters:
                continue
            model = replace(pair.model, context_window=profile.context_window) if profile.context_window else pair.model
            served_model = pair.engine.served_model_name(model, profile=profile.name)
            command = apply_command_overrides(
                pair.engine.command(host=benchmark.host, model=model, served_model=served_model),
                profile.command_overrides,
            )
            runs.append(
                ExperimentRun(
                    mode=mode.name,
                    profile=profile,
                    pair=pair,
                    engine=pair.engine,
                    model=model,
                    served_model=served_model,
                    command=command,
                    cache_namespace=profile.cache_namespace
                    or f"{pair.engine.name}-{pair.model.name}-{profile.name}",
                    probes=_dedupe_tuple((*mode.probes, *profile.extra_probes)),
                    post_task_probes=_dedupe_tuple((*mode.post_task_probes, *profile.post_task_probes)),
                    tasks=profile.tasks or mode.tasks,
                    task_timeout_seconds=mode.task_timeout_seconds,
                    fail_fast_probes=mode.fail_fast_probes,
                    fail_fast_tasks=mode.fail_fast_tasks,
                    request_timeout_seconds=mode.request_timeout_seconds,
                    context_window=profile.context_window,
                    env_overrides=profile.env_overrides,
                    omp_overrides=profile.omp_overrides,
                    bonus_tasks=mode.bonus_tasks,
                    bonus_min_score=mode.bonus_min_score,
                    retry_attempts=mode.retry_attempts,
                )
            )
        return runs


class AnalyticsWriter:
    def __init__(self, path: Path, *, run_id: str) -> None:
        self.path = path
        self.run_id = run_id

    def write(self, record_type: str, **fields: Any) -> dict[str, Any]:
        record = {
            "schema_version": 1,
            "record_type": record_type,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def read_records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_experiment_config(path: Path) -> ExperimentConfig:
    data = _require_mapping(yaml.safe_load(path.read_text()), str(path))
    profiles = {
        name: ExperimentProfile(
            name=name,
            engine=_optional_string(item.get("engine")),
            command_overrides=_mapping_or_empty(item.get("command_overrides")),
            env_overrides=_string_mapping(item.get("env_overrides")),
            description=str(item.get("description", "")),
            cache_namespace=_optional_string(item.get("cache_namespace")),
            model_filters=_string_tuple(item.get("model_filters")),
            context_window=_optional_int(item.get("context_window")),
            extra_probes=_string_tuple(item.get("extra_probes")),
            post_task_probes=_string_tuple(item.get("post_task_probes")),
            tasks=_string_tuple(item.get("tasks")),
            omp_overrides=_omp_overrides(item.get("omp_overrides")),
        )
        for name, item in _require_mapping(data.get("profiles", {}), "profiles").items()
        if isinstance(item, dict)
    }
    run_modes = {
        name: ExperimentMode(
            name=name,
            profiles=_string_tuple(item.get("profiles")),
            engines=_string_tuple(item.get("engines")),
            model_filters=_string_tuple(item.get("model_filters")),
            probes=_string_tuple(item.get("probes")),
            tasks=_string_tuple(item.get("tasks")),
            description=str(item.get("description", "")),
            task_timeout_seconds=int(item.get("task_timeout_seconds", 1800)),
            fail_fast_probes=_string_tuple(item.get("fail_fast_probes")),
            fail_fast_tasks=_string_tuple(item.get("fail_fast_tasks")),
            request_timeout_seconds=_optional_int(item.get("request_timeout_seconds")),
            post_task_probes=_string_tuple(item.get("post_task_probes")),
            bonus_tasks=_string_tuple(item.get("bonus_tasks")),
            bonus_min_score=_optional_float(item.get("bonus_min_score")),
            retry_attempts=max(1, int(item.get("retry_attempts", 1))),
            run_order=_run_order(item.get("run_order")),
        )
        for name, item in _require_mapping(data.get("run_modes", {}), "run_modes").items()
        if isinstance(item, dict)
    }
    return ExperimentConfig(
        profiles=profiles,
        run_modes=run_modes,
        metric_weights=_float_mapping(data.get("metric_weights"), DEFAULT_BUCKET_WEIGHTS),
    )


def apply_command_overrides(command: list[str], overrides: Mapping[str, Any] | None) -> list[str]:
    result = list(command)
    if not overrides:
        return result

    for arg in _string_tuple(overrides.get("remove_args")):
        result = [item for item in result if item != arg]

    upserts = _mapping_or_empty(overrides.get("upsert_args"))
    for flag, value in upserts.items():
        result = _upsert_arg(result, str(flag), str(value))

    result.extend(_string_tuple(overrides.get("append_args")))
    return result


def score_profile_result(result: Mapping[str, Any], weights: Mapping[str, float] | None = None) -> dict[str, Any]:
    bucket_weights = _float_mapping(weights, DEFAULT_BUCKET_WEIGHTS)
    buckets = {
        "reliability": _score_reliability(result),
        "tool_behavior": _score_tool_behavior(result),
        "speed": _score_speed(result),
        "resource_behavior": _score_resource_behavior(result),
    }
    available_buckets = {name: value for name, value in buckets.items() if isinstance(value, (int, float))}
    total_weight = sum(bucket_weights.get(name, 0.0) for name in available_buckets) or 1.0
    total = sum(available_buckets[name] * bucket_weights.get(name, 0.0) for name in available_buckets) / total_weight
    return {
        "total": round(total, 4),
        "buckets": {
            name: round(value, 4) if isinstance(value, (int, float)) else None
            for name, value in buckets.items()
        },
        "weights": dict(bucket_weights),
        "unavailable_buckets": [name for name, value in buckets.items() if value is None],
    }


def _upsert_arg(command: list[str], flag: str, value: str) -> list[str]:
    result = list(command)
    for index, item in enumerate(result):
        if item != flag:
            continue
        if index + 1 < len(result) and not result[index + 1].startswith("--"):
            result[index + 1] = value
        else:
            result.insert(index + 1, value)
        return result
    result.extend([flag, value])
    return result


def _score_reliability(result: Mapping[str, Any]) -> float:
    values = []
    health = _dict(result.get("health"))
    proxy_health = _dict(result.get("proxy_health"))
    if health:
        values.append(bool(health.get("ok")))
    if proxy_health:
        values.append(bool(proxy_health.get("ok")))
    values.extend(bool(item.get("probe", {}).get("ok")) for item in _list(result.get("api_results")))
    values.extend(bool(item.get("ok")) for item in _list(result.get("omp_results")))
    if not values:
        return 1.0 if result.get("ok") else 0.0
    return _mean_bool(values)


def _score_tool_behavior(result: Mapping[str, Any]) -> float:
    values = []
    for item in _list(result.get("api_results")):
        probe = _dict(item.get("probe"))
        if probe.get("name") in {"tool_shape", "tool_required"}:
            values.append(bool(probe.get("ok")) and probe.get("response_shape") == "valid_tool_calls")
    for item in _list(result.get("omp_results")):
        parsed = _dict(item.get("parsed"))
        validation = _dict(item.get("validation"))
        tool_execution_count = parsed.get("tool_execution_count", 0)
        values.append(
            bool(item.get("ok"))
            and bool(validation.get("ok"))
            and int(tool_execution_count) > 0
            and not tool_efficiency_penalty(item.get("task"), tool_execution_count)
        )
    if not values:
        return 0.0
    return _mean_bool(values)


def _score_speed(result: Mapping[str, Any]) -> float:
    scores: list[float] = []
    for item in _list(result.get("api_results")):
        probe = _dict(item.get("probe"))
        tps = probe.get("tokens_per_second")
        if isinstance(tps, (int, float)) and tps > 0:
            scores.append(min(float(tps) / 100.0, 1.0))
        ttft = probe.get("ttft_seconds")
        if isinstance(ttft, (int, float)) and ttft >= 0:
            scores.append(1.0 if ttft <= 1.0 else max(0.0, 1.0 / float(ttft)))
    for item in _list(result.get("omp_results")):
        elapsed = item.get("elapsed_seconds")
        if isinstance(elapsed, (int, float)) and elapsed >= 0:
            scores.append(1.0 if elapsed <= 60.0 else max(0.0, 60.0 / float(elapsed)))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def _score_resource_behavior(result: Mapping[str, Any]) -> float | None:
    metrics = _list(result.get("resource_metrics"))
    if not metrics:
        return None
    values = [bool(item.get("ok")) for item in metrics if "ok" in item]
    if not values:
        return None
    health_score = _mean_bool(values)
    peak_rss_mb = max(
        (float(item.get("rss_mb")) for item in metrics if isinstance(item.get("rss_mb"), (int, float))),
        default=0.0,
    )
    if peak_rss_mb <= 0:
        return health_score
    memory_mb = max(
        (float(item.get("system_memory_mb")) for item in metrics if isinstance(item.get("system_memory_mb"), (int, float))),
        default=RESOURCE_FALLBACK_MEMORY_MB,
    )
    if memory_mb <= 0:
        memory_mb = RESOURCE_FALLBACK_MEMORY_MB
    return health_score * _rss_headroom_score(peak_rss_mb / memory_mb)


def _rss_headroom_score(memory_fraction: float) -> float:
    if memory_fraction <= RESOURCE_COMFORT_FRACTION:
        return 1.0
    if memory_fraction >= RESOURCE_PRESSURE_FRACTION:
        return 0.0
    remaining = (RESOURCE_PRESSURE_FRACTION - memory_fraction) / (
        RESOURCE_PRESSURE_FRACTION - RESOURCE_COMFORT_FRACTION
    )
    return max(0.0, min(1.0, remaining * remaining))


def _mean_bool(values: list[bool]) -> float:
    return sum(1.0 if value else 0.0 for value in values) / len(values)


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float_mapping(value: Any, default: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(value, dict):
        return dict(default)
    result = dict(default)
    for key, item in value.items():
        result[str(key)] = float(item)
    return result


def _string_mapping(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value)


def _omp_overrides(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result = dict(value)
    if "tools" in result:
        result["tools"] = _string_tuple(result["tools"])
    if "task_tools" in result:
        result["task_tools"] = (
            {str(task_name): _string_tuple(tools) for task_name, tools in result["task_tools"].items()}
            if isinstance(result["task_tools"], dict)
            else {}
        )
    if "compat" in result and not isinstance(result["compat"], dict):
        result["compat"] = {}
    return result


def _dedupe_tuple(values: tuple[str, ...]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return tuple(result)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _run_order(value: Any) -> str:
    if value is None:
        return "engine_profile"
    result = str(value)
    if result not in {"engine_profile", "profile"}:
        raise ValueError(f"unsupported experiment run_order: {result}")
    return result


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []
