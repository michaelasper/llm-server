from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RequestDefaults:
    temperature: float
    top_p: float
    max_tokens: int
    timeout_seconds: int


@dataclass(frozen=True)
class ModelConfig:
    name: str
    mlx_ref: str
    gguf_repo: str
    gguf_file: str
    gguf_path: Path
    context_window: int

    def ref_for_kind(self, kind: str) -> str:
        if kind == "mlx":
            return self.mlx_ref
        if kind == "gguf":
            return str(self.gguf_path)
        raise ValueError(f"Unknown engine kind: {kind}")


@dataclass(frozen=True)
class EngineConfig:
    name: str
    kind: str
    port: int
    proxy_port: int
    executable: Path
    args: tuple[str, ...]

    def served_model_name(self, model: ModelConfig) -> str:
        return f"{self.name}-{model.name}"

    def command(self, *, host: str, model: ModelConfig) -> list[str]:
        served_model = self.served_model_name(model)
        values = {
            "host": host,
            "port": str(self.port),
            "model_ref": model.ref_for_kind(self.kind),
            "served_model": served_model,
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

    def engine_model_pairs(self) -> list[EngineModelPair]:
        pairs: list[EngineModelPair] = []
        for engine in self.engines:
            for model in self.models:
                pairs.append(
                    EngineModelPair(
                        engine=engine,
                        model=model,
                        model_ref=model.ref_for_kind(engine.kind),
                        served_model=engine.served_model_name(model),
                    )
                )
        return pairs


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    data = _require_mapping(yaml.safe_load(path.read_text()), str(path))
    defaults_data = _require_mapping(data["request_defaults"], "request_defaults")
    models = tuple(
        ModelConfig(
            name=item["name"],
            mlx_ref=item["mlx_ref"],
            gguf_repo=item["gguf_repo"],
            gguf_file=item["gguf_file"],
            gguf_path=Path(item["gguf_path"]),
            context_window=int(item["context_window"]),
        )
        for item in data["models"]
    )
    engines = tuple(
        EngineConfig(
            name=item["name"],
            kind=item["kind"],
            port=int(item["port"]),
            proxy_port=int(item["proxy_port"]),
            executable=Path(item["executable"]),
            args=tuple(str(arg) for arg in item["args"]),
        )
        for item in data["engines"]
    )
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
    )
