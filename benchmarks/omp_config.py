from __future__ import annotations

import difflib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from benchmarks.config import EngineConfig, ModelConfig


OMP_CONFIG_PATH = Path.home() / ".omp" / "agent" / "config.yml"


def build_provider_config(engine: EngineConfig, model: ModelConfig, base_url: str) -> dict[str, Any]:
    return {
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": "not-needed",
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
        },
        "models": [
            {
                "id": model.name,
                "name": f"{engine.name} {model.name}",
                "input": ["text"],
                "contextWindow": model.context_window,
                "maxTokens": 4096,
            }
        ],
    }


def patch_omp_config(
    *,
    entries: list[tuple[EngineConfig, ModelConfig, str]],
    config_path: Path = OMP_CONFIG_PATH,
    backup_root: Path = Path("backups/omp"),
    diff_root: Path = Path("reports/benchmarks"),
) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    before = config_path.read_text() if config_path.exists() else ""
    data = yaml.safe_load(before) if before.strip() else {}
    if not isinstance(data, dict):
        data = {}

    providers = _mapping_setting(data, "providers")
    enabled = _list_setting(data, "enabledModels")
    order = _list_setting(data, "modelProviderOrder")

    for engine, model, base_url in entries:
        provider_name = f"bench-{engine.name}"
        providers[provider_name] = _merge_provider_model(
            existing=providers.get(provider_name),
            provider=build_provider_config(engine, model, base_url),
        )

        enabled_model = f"{provider_name}/{model.name}"
        enabled[:] = _dedupe([*enabled, enabled_model])
        order[:] = _dedupe([*order, provider_name])

    after = yaml.safe_dump(data, sort_keys=False)
    backup_root.mkdir(parents=True, exist_ok=True)
    diff_root.mkdir(parents=True, exist_ok=True)
    backup_path = backup_root / f"config.yml.{timestamp}.bak"
    diff_path = diff_root / f"omp-config-diff.{timestamp}.patch"

    if config_path.exists():
        shutil.copy2(config_path, backup_path)
    else:
        backup_path.write_text("")
    diff_path.write_text(_unified_diff(before, after, config_path))

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(after)
    return {"backup_path": str(backup_path), "diff_path": str(diff_path)}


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


def _dedupe(values: list[Any]) -> list[Any]:
    deduped: list[Any] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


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
