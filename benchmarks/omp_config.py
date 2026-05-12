from __future__ import annotations

import difflib
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.utils import dedupe_simple


OMP_CONFIG_PATH = Path.home() / ".omp" / "agent" / "config.yml"
OMP_MODELS_PATH = Path.home() / ".omp" / "agent" / "models.yml"


@dataclass(frozen=True)
class OmpProviderEntry:
    engine: EngineConfig
    model: ModelConfig
    base_url: str
    served_model: str | None = None
    provider_name: str | None = None
    context_window: int | None = None
    max_tokens: int | None = None
    compat_overrides: Mapping[str, Any] | None = None

    def __getitem__(self, index: int) -> object:
        return (self.engine, self.model, self.base_url)[index]


@dataclass(frozen=True)
class OmpConfigSnapshot:
    config_path: Path
    models_path: Path
    config_text: str | None
    models_text: str | None


def build_provider_config(
    engine: EngineConfig,
    model: ModelConfig,
    base_url: str,
    *,
    served_model: str | None = None,
    context_window: int | None = None,
    max_tokens: int | None = None,
    compat_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    served_model_name = served_model or engine.served_model_name(model)
    compat = {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
    }
    if compat_overrides:
        compat.update(dict(compat_overrides))
    return {
        "baseUrl": base_url,
        "api": "openai-completions",
        "auth": "none",
        "compat": compat,
        "models": [
            {
                "id": served_model_name,
                "name": f"{engine.name} {model.name}",
                "input": ["text"],
                "contextWindow": context_window or model.context_window,
                "maxTokens": max_tokens or 4096,
            }
        ],
    }


def capture_omp_config(
    *,
    config_path: Path = OMP_CONFIG_PATH,
    models_path: Path = OMP_MODELS_PATH,
) -> OmpConfigSnapshot:
    return OmpConfigSnapshot(
        config_path=config_path,
        models_path=models_path,
        config_text=config_path.read_text() if config_path.exists() else None,
        models_text=models_path.read_text() if models_path.exists() else None,
    )


def restore_omp_config(snapshot: OmpConfigSnapshot) -> None:
    _restore_snapshot_file(snapshot.config_path, snapshot.config_text)
    _restore_snapshot_file(snapshot.models_path, snapshot.models_text)


def patch_omp_config(
    *,
    entries: list[tuple[EngineConfig, ModelConfig, str] | OmpProviderEntry],
    config_path: Path = OMP_CONFIG_PATH,
    models_path: Path = OMP_MODELS_PATH,
    backup_root: Path = Path("backups/omp"),
    diff_root: Path = Path("reports/benchmarks"),
    settings_overrides: Mapping[str, Any] | None = None,
    model_roles: Mapping[str, str] | None = None,
    prepend_provider_order: bool = False,
) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    before_config = config_path.read_text() if config_path.exists() else ""
    before_models = models_path.read_text() if models_path.exists() else ""
    config_data = _load_yaml_mapping(before_config)
    models_data = _load_yaml_mapping(before_models)

    providers = _mapping_setting(models_data, "providers")
    enabled = _list_setting(config_data, "enabledModels")
    order = _list_setting(config_data, "modelProviderOrder")
    _apply_benchmark_settings(config_data, settings_overrides=settings_overrides)
    roles = _mapping_setting(config_data, "modelRoles") if model_roles else None

    for raw_entry in entries:
        entry = _normalize_entry(raw_entry)
        engine = entry.engine
        model = entry.model
        provider_name = entry.provider_name or f"bench-{engine.name}"
        served_model = entry.served_model or engine.served_model_name(model)
        _remove_stale_settings_provider(config_data, provider_name)
        _remove_legacy_short_model(providers.get(provider_name), model.name)
        providers[provider_name] = _merge_provider_model(
            existing=providers.get(provider_name),
            provider=build_provider_config(
                engine,
                model,
                entry.base_url,
                served_model=served_model,
                context_window=entry.context_window,
                max_tokens=entry.max_tokens,
                compat_overrides=entry.compat_overrides,
            ),
        )

        enabled_model = f"{provider_name}/{served_model}"
        legacy_enabled_model = f"{provider_name}/{model.name}"
        enabled[:] = dedupe_simple([item for item in [*enabled, enabled_model] if item != legacy_enabled_model])
        if prepend_provider_order:
            order[:] = dedupe_simple([provider_name, *[item for item in order if item != provider_name]])
        else:
            order[:] = dedupe_simple([*order, provider_name])

    if roles is not None:
        roles.update({str(key): str(value) for key, value in model_roles.items()})

    after_config = yaml.safe_dump(config_data, sort_keys=False)
    after_models = yaml.safe_dump(models_data, sort_keys=False)
    backup_root.mkdir(parents=True, exist_ok=True)
    diff_root.mkdir(parents=True, exist_ok=True)
    config_backup_path = backup_root / f"config.yml.{timestamp}.bak"
    models_backup_path = backup_root / f"models.yml.{timestamp}.bak"
    config_diff_path = diff_root / f"omp-config-diff.{timestamp}.patch"
    models_diff_path = diff_root / f"omp-models-diff.{timestamp}.patch"

    _backup_file(config_path, config_backup_path)
    _backup_file(models_path, models_backup_path)
    config_diff_path.write_text(_unified_diff(before_config, after_config, config_path))
    models_diff_path.write_text(_unified_diff(before_models, after_models, models_path))

    config_path.parent.mkdir(parents=True, exist_ok=True)
    models_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(after_config)
    models_path.write_text(after_models)
    return {
        "backup_path": str(config_backup_path),
        "diff_path": str(config_diff_path),
        "config_backup_path": str(config_backup_path),
        "models_backup_path": str(models_backup_path),
        "config_diff_path": str(config_diff_path),
        "models_diff_path": str(models_diff_path),
    }


def _apply_benchmark_settings(data: dict[str, Any], *, settings_overrides: Mapping[str, Any] | None) -> None:
    # OMP 14.7 defaults read() to structural code summaries. Keep historical
    # benchmark behavior unless a profile explicitly opts into the new setting.
    _set_dotted_setting(data, "read.summarize.enabled", False)
    for key, value in (settings_overrides or {}).items():
        _set_dotted_setting(data, str(key), value)


def _set_dotted_setting(data: dict[str, Any], key: str, value: Any) -> None:
    parts = [part for part in key.split(".") if part]
    if not parts:
        return
    current = data
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def _normalize_entry(entry: tuple[EngineConfig, ModelConfig, str] | OmpProviderEntry) -> OmpProviderEntry:
    if isinstance(entry, OmpProviderEntry):
        return entry
    engine, model, base_url = entry
    return OmpProviderEntry(engine=engine, model=model, base_url=base_url)


def _restore_snapshot_file(path: Path, text: str | None) -> None:
    if text is None:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _load_yaml_mapping(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) if text.strip() else {}
    return data if isinstance(data, dict) else {}


def _backup_file(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copy2(source, destination)
    else:
        destination.write_text("")


def _remove_stale_settings_provider(data: dict[str, Any], provider_name: str) -> None:
    providers = data.get("providers")
    if not isinstance(providers, dict):
        return
    providers.pop(provider_name, None)
    if not providers:
        data.pop("providers", None)


def _remove_legacy_short_model(provider: Any, legacy_model_id: str) -> None:
    if not isinstance(provider, dict):
        return
    models = provider.get("models")
    if not isinstance(models, list):
        return
    provider["models"] = [
        model for model in models if not (isinstance(model, dict) and model.get("id") == legacy_model_id)
    ]


def _mapping_setting(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.setdefault(key, {})
    if not isinstance(value, dict):
        value = {}
        data[key] = value
    return value


def _list_setting(data: dict[str, Any], key: str) -> list[Any]:
    value = data.setdefault(key, [])
    if not isinstance(value, list):
        value = []
        data[key] = value
    return value


def _merge_provider_model(existing: Any, provider: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(existing, dict):
        return provider

    merged = {**existing, **{key: value for key, value in provider.items() if key != "models"}}
    existing_models = existing.get("models", [])
    if not isinstance(existing_models, list):
        existing_models = []

    model_by_id: dict[str, dict[str, Any]] = {}
    model_order: list[str] = []
    for item in existing_models:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_id = item["id"]
        model_by_id[model_id] = item
        if model_id not in model_order:
            model_order.append(model_id)

    for item in provider["models"]:
        model_id = item["id"]
        model_by_id[model_id] = item
        if model_id not in model_order:
            model_order.append(model_id)

    merged["models"] = [model_by_id[model_id] for model_id in model_order]
    return merged



def _unified_diff(before: str, after: str, config_path: Path) -> str:
    diff = "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=str(config_path),
            tofile=str(config_path),
            lineterm="",
        )
    )
    return diff + "\n"
