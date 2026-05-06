from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from benchmarks.config import load_benchmark_config
from benchmarks.experiments import ExperimentRun, load_experiment_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare oMLX per-model settings for benchmark modes.")
    parser.add_argument("--config", type=Path, default=Path("configs/engines.yml"))
    parser.add_argument("--experiments", type=Path, default=Path("configs/experiments.yml"))
    parser.add_argument("--mode", action="append", required=True, help="Experiment mode to prepare. May be repeated.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    benchmark = load_benchmark_config(args.config)
    experiments = load_experiment_config(args.experiments)
    runs = [
        run
        for mode in args.mode
        for run in experiments.expand_runs(benchmark, mode)
        if run.engine.name == "omlx"
    ]
    written = prepare_omlx_settings(runs)
    for path in written:
        print(path)
    return 0


def prepare_omlx_settings(runs: list[ExperimentRun]) -> list[Path]:
    by_base_path: dict[Path, dict[str, dict[str, Any]]] = {}
    for run in runs:
        base_path = _argument_value(run.command, "--base-path")
        if not base_path:
            continue
        settings = by_base_path.setdefault(_resolve_base_path(base_path), {})
        existing = settings.get(run.served_model, {})
        settings[run.served_model] = _merge_model_settings(
            existing,
            {
                "max_context_window": run.model.context_window,
                "max_tokens": 4096,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "model_alias": run.served_model,
                "enable_thinking": False,
                "preserve_thinking": True,
                "is_pinned": False,
            },
        )

    written: list[Path] = []
    for base_path, models in sorted(by_base_path.items(), key=lambda item: str(item[0])):
        base_path.mkdir(parents=True, exist_ok=True)
        settings_path = base_path / "model_settings.json"
        payload = {"version": 1, "models": models}
        settings_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(settings_path)
    return written


def _merge_model_settings(existing: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = {**existing, **update}
    merged["max_context_window"] = max(
        int(existing.get("max_context_window") or 0),
        int(update.get("max_context_window") or 0),
    )
    return merged


def _argument_value(command: list[str], flag: str) -> str | None:
    try:
        index = command.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def _resolve_base_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
