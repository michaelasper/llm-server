from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from benchmarks.utils import optional_string_coerce, require_mapping


DEFAULT_REPORT_ROOT = Path("reports/benchmarks")


@dataclass(frozen=True)
class RequestDefaults:
    temperature: float
    top_p: float
    max_tokens: int
    timeout_seconds: int


@dataclass(frozen=True)
class ModelConfig:
    name: str
    mlx_ref: str | None
    context_window: int
    hf_ref: str | None = None
    gguf_ref: str | None = None
    gguf_file: str | None = None
    gguf_local_dir: str | None = None

    def ref_for_kind(self, kind: str) -> str:
        if kind == "mlx" and self.mlx_ref:
            return self.mlx_ref
        if kind == "hf" and self.hf_ref:
            return self.hf_ref
        if kind == "gguf" and self.gguf_ref:
            return self.gguf_ref
        raise ValueError(f"Unsupported engine kind: {kind}")

    def path_for_kind(self, kind: str) -> str:
        if kind == "gguf" and self.gguf_file:
            local_dir = self.gguf_local_dir or f".cache/gguf/{self.name}"
            return str(Path(local_dir) / self.gguf_file)
        return self.ref_for_kind(kind)

    def supports_kind(self, kind: str) -> bool:
        if kind == "mlx":
            return self.mlx_ref is not None
        if kind == "hf":
            return self.hf_ref is not None
        if kind == "gguf":
            return self.gguf_ref is not None and self.gguf_file is not None
        return False


@dataclass(frozen=True)
class EngineConfig:
    name: str
    kind: str
    port: int
    proxy_port: int
    executable: Path
    args: tuple[str, ...]
    cwd: Path | None = None
    normalize_message_content: bool = False
    normalize_system_messages: bool = False
    served_model_template: str | None = None

    def served_model_name(self, model: ModelConfig, profile: str | None = None) -> str:
        if self.served_model_template:
            model_ref = model.ref_for_kind(self.kind)
            return self.served_model_template.format(
                engine=self.name,
                model=model.name,
                profile=profile or "",
                model_ref=model_ref,
                model_ref_basename=model_ref.rsplit("/", 1)[-1],
            )
        name = f"{self.name}-{model.name}"
        if profile:
            return f"{name}-{profile}"
        return name

    def command(self, *, host: str, model: ModelConfig, served_model: str | None = None) -> list[str]:
        served_model_name = served_model or self.served_model_name(model)
        values = {
            "host": host,
            "port": str(self.port),
            "model_ref": model.ref_for_kind(self.kind),
            "model_path": model.path_for_kind(self.kind),
            "served_model": served_model_name,
            "context_window": str(model.context_window),
        }
        return [str(self.executable)] + [arg.format(**values) for arg in self.args]


@dataclass(frozen=True)
class EngineModelPair:
    engine: EngineConfig
    model: ModelConfig
    model_ref: str
    served_model: str


@dataclass(frozen=True)
class BenchmarkConfig:
    report_root: Path
    host: str
    request_defaults: RequestDefaults
    models: tuple[ModelConfig, ...]
    engines: tuple[EngineConfig, ...]
    experiment_engines: tuple[EngineConfig, ...] = ()
    large_models: tuple[ModelConfig, ...] = ()
    experiment_models: tuple[ModelConfig, ...] = ()

    def engine_model_pairs(self) -> list[EngineModelPair]:
        return self._engine_model_pairs(self.engines)

    def experiment_engine_model_pairs(self) -> list[EngineModelPair]:
        return self._engine_model_pairs(
            (*self.engines, *self.experiment_engines),
            models=(*self.models, *self.large_models, *self.experiment_models),
        )

    def _engine_model_pairs(
        self,
        engines: tuple[EngineConfig, ...],
        *,
        models: tuple[ModelConfig, ...] | None = None,
    ) -> list[EngineModelPair]:
        model_items = models or self.models
        pairs: list[EngineModelPair] = []
        for engine in engines:
            for model in model_items:
                if not model.supports_kind(engine.kind):
                    continue
                pairs.append(
                    EngineModelPair(
                        engine=engine,
                        model=model,
                        model_ref=model.ref_for_kind(engine.kind),
                        served_model=engine.served_model_name(model),
                    )
                )
        return pairs


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    data = require_mapping(yaml.safe_load(path.read_text()), str(path))
    defaults_data = require_mapping(data["request_defaults"], "request_defaults")
    models = _load_models(data["models"])
    large_models = _load_models(data.get("large_models", []))
    experiment_models = _load_models(data.get("experiment_models", []))
    engines = _load_engines(data["engines"])
    experiment_engines = _load_engines(data.get("experiment_engines", []))
    _validate_no_port_collisions((*engines, *experiment_engines))
    return BenchmarkConfig(
        report_root=Path(data["report_root"]),
        host=data["host"],
        request_defaults=RequestDefaults(
            temperature=float(defaults_data["temperature"]),
            top_p=float(defaults_data["top_p"]),
            max_tokens=int(defaults_data["max_tokens"]),
            timeout_seconds=int(defaults_data["timeout_seconds"]),
        ),
        models=models,
        engines=engines,
        experiment_engines=experiment_engines,
        large_models=large_models,
        experiment_models=experiment_models,
    )


def _validate_no_port_collisions(engines: tuple[EngineConfig, ...]) -> None:
    port_map: dict[int, str] = {}
    for engine in engines:
        for port_label, port_value in [("engine_port", engine.port), ("proxy_port", engine.proxy_port)]:
            if port_value in port_map:
                raise ValueError(
                    f"Port collision: {engine.name}.{port_label}={port_value} "
                    f"conflicts with {port_map[port_value]}"
                )
            port_map[port_value] = f"{engine.name}.{port_label}"


def _load_models(items: list[dict[str, Any]]) -> tuple[ModelConfig, ...]:
    return tuple(
        ModelConfig(
            name=item["name"],
            mlx_ref=optional_string_coerce(item.get("mlx_ref")),
            context_window=int(item["context_window"]),
            hf_ref=optional_string_coerce(item.get("hf_ref")),
            gguf_ref=optional_string_coerce(item.get("gguf_ref")),
            gguf_file=optional_string_coerce(item.get("gguf_file")),
            gguf_local_dir=optional_string_coerce(item.get("gguf_local_dir")),
        )
        for item in items
    )


def _load_engines(items: list[dict[str, Any]]) -> tuple[EngineConfig, ...]:
    return tuple(
        EngineConfig(
            name=item["name"],
            kind=item["kind"],
            port=int(item["port"]),
            proxy_port=int(item["proxy_port"]),
            executable=Path(item["executable"]),
            args=tuple(str(arg) for arg in item["args"]),
            cwd=Path(item["cwd"]) if item.get("cwd") else None,
            normalize_message_content=bool(item.get("normalize_message_content", False)),
            normalize_system_messages=bool(item.get("normalize_system_messages", False)),
            served_model_template=optional_string_coerce(item.get("served_model_template")),
        )
        for item in items
    )
