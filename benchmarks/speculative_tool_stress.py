from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_RAPID_MLX_SOURCE = Path.home() / "source" / "Rapid-MLX"


@dataclass(frozen=True)
class Scenario:
    name: str
    main_delay_seconds: float
    speculative_delay_seconds: float
    tool_delay_seconds: float
    hit_rate: float
    jitter_fraction: float = 0.18
    unsafe_speculation: bool = False


DEFAULT_SCENARIOS = (
    Scenario(
        name="high_hit_slow_tool",
        main_delay_seconds=0.30,
        speculative_delay_seconds=0.05,
        tool_delay_seconds=0.55,
        hit_rate=1.0,
    ),
    Scenario(
        name="mixed_hit_slow_tool",
        main_delay_seconds=0.30,
        speculative_delay_seconds=0.05,
        tool_delay_seconds=0.55,
        hit_rate=0.6,
    ),
    Scenario(
        name="high_hit_fast_tool",
        main_delay_seconds=0.30,
        speculative_delay_seconds=0.05,
        tool_delay_seconds=0.12,
        hit_rate=1.0,
    ),
    Scenario(
        name="low_hit_auto_disable",
        main_delay_seconds=0.30,
        speculative_delay_seconds=0.05,
        tool_delay_seconds=0.35,
        hit_rate=0.0,
    ),
    Scenario(
        name="unsafe_speculation",
        main_delay_seconds=0.30,
        speculative_delay_seconds=0.05,
        tool_delay_seconds=0.35,
        hit_rate=1.0,
        unsafe_speculation=True,
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress client-side speculative tool execution helper.")
    parser.add_argument("--turns", type=int, default=12, help="Agent turns per scenario.")
    parser.add_argument("--rapid-mlx-source", type=Path, default=_rapid_mlx_source())
    parser.add_argument("--output-root", type=Path, default=Path("reports/benchmarks/raw"))
    args = parser.parse_args()

    result = asyncio.run(run_stress(turns=args.turns, rapid_mlx_source=args.rapid_mlx_source))
    run_dir = _write_result(result, output_root=args.output_root)
    print(f"speculative tool stress report: {run_dir / 'result.json'}")
    print(_summary_line(result))


async def run_stress(*, turns: int, rapid_mlx_source: Path) -> dict[str, Any]:
    speculative_tools = _load_speculative_tools(rapid_mlx_source)
    scenario_results = []
    for scenario in DEFAULT_SCENARIOS:
        baseline = await _run_baseline(scenario=scenario, turns=turns)
        speculative = await _run_speculative(
            scenario=scenario,
            turns=turns,
            speculative_tools=speculative_tools,
        )
        baseline_seconds = baseline["elapsed_seconds"]
        speculative_seconds = speculative["elapsed_seconds"]
        speedup = baseline_seconds / speculative_seconds if speculative_seconds else None
        scenario_results.append(
            {
                "scenario": scenario.name,
                "turns": turns,
                "parameters": {
                    "main_delay_seconds": scenario.main_delay_seconds,
                    "speculative_delay_seconds": scenario.speculative_delay_seconds,
                    "tool_delay_seconds": scenario.tool_delay_seconds,
                    "hit_rate": scenario.hit_rate,
                    "jitter_fraction": scenario.jitter_fraction,
                    "unsafe_speculation": scenario.unsafe_speculation,
                },
                "baseline": baseline,
                "speculative": speculative,
                "speedup": speedup,
                "time_saved_percent": ((1.0 - speculative_seconds / baseline_seconds) * 100.0)
                if baseline_seconds
                else None,
            }
        )

    return {
        "record_type": "speculative_tool_stress",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rapid_mlx_source": str(rapid_mlx_source),
        "turns_per_scenario": turns,
        "scenarios": scenario_results,
        "summary": _summary(scenario_results),
    }


async def _run_baseline(*, scenario: Scenario, turns: int) -> dict[str, Any]:
    started = time.perf_counter()
    for turn_index in range(turns):
        await asyncio.sleep(_jittered_delay(scenario.main_delay_seconds, turn_index, scenario))
        await _execute_tool(_main_tool_call(turn_index, scenario))
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "main_tool_calls": turns,
    }


async def _run_speculative(*, scenario: Scenario, turns: int, speculative_tools: Any) -> dict[str, Any]:
    metrics = speculative_tools.SpeculativeToolMetrics()
    policy = speculative_tools.SpeculativeToolPolicy(
        min_observations_before_disable=4,
        min_acceptance_rate=0.2,
        auto_disable=True,
    )
    started = time.perf_counter()
    for turn_index in range(turns):
        await speculative_tools.run_speculative_tool_turn(
            main_chat=_chat_after_delay(
                _main_tool_call(turn_index, scenario),
                _jittered_delay(scenario.main_delay_seconds, turn_index, scenario),
            ),
            speculative_chat=_chat_after_delay(
                _speculative_tool_call(turn_index, scenario),
                _jittered_delay(scenario.speculative_delay_seconds, turn_index, scenario),
            ),
            execute_tool=_execute_tool,
            stateless_tool_names=("lookup_value",),
            metrics=metrics,
            policy=policy,
        )
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": metrics.to_dict(),
    }


def _chat_after_delay(tool_call: dict[str, Any], delay_seconds: float):
    async def _chat() -> dict[str, Any]:
        await asyncio.sleep(delay_seconds)
        return {"tool_calls": [tool_call]}

    return _chat


async def _execute_tool(tool_call: dict[str, Any]) -> dict[str, Any]:
    arguments = tool_call.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    latency_ms = float(arguments.get("latency_ms", 0.0))
    await asyncio.sleep(latency_ms / 1000.0)
    return {
        "ok": True,
        "name": tool_call.get("name") or tool_call.get("function", {}).get("name"),
        "key": arguments.get("key"),
    }


def _main_tool_call(turn_index: int, scenario: Scenario) -> dict[str, Any]:
    return _tool_call(
        "lookup_value",
        key=f"agent-{turn_index % 4}",
        latency_seconds=_jittered_delay(scenario.tool_delay_seconds, turn_index, scenario),
    )


def _speculative_tool_call(turn_index: int, scenario: Scenario) -> dict[str, Any]:
    if scenario.unsafe_speculation:
        return _tool_call(
            "edit_file",
            key=f"agent-{turn_index % 4}",
            latency_seconds=_jittered_delay(scenario.tool_delay_seconds, turn_index, scenario),
        )
    if _is_hit(turn_index, scenario.hit_rate):
        return _main_tool_call(turn_index, scenario)
    return _tool_call(
        "lookup_value",
        key=f"wrong-{turn_index % 4}",
        latency_seconds=_jittered_delay(scenario.tool_delay_seconds, turn_index, scenario),
    )


def _tool_call(name: str, *, key: str, latency_seconds: float) -> dict[str, Any]:
    return {
        "name": name,
        "arguments": {
            "key": key,
            "latency_ms": round(latency_seconds * 1000.0, 3),
        },
    }


def _is_hit(turn_index: int, hit_rate: float) -> bool:
    if hit_rate >= 1.0:
        return True
    if hit_rate <= 0.0:
        return False
    slots = 10
    return (turn_index % slots) < round(hit_rate * slots)


def _jittered_delay(base_seconds: float, turn_index: int, scenario: Scenario) -> float:
    offsets = (-2, -1, 0, 1, 2)
    offset = offsets[turn_index % len(offsets)]
    return max(0.0, base_seconds * (1.0 + scenario.jitter_fraction * offset / 2.0))


def _load_speculative_tools(rapid_mlx_source: Path) -> Any:
    source = rapid_mlx_source.resolve()
    if not (source / "vllm_mlx").is_dir():
        raise FileNotFoundError(f"Rapid-MLX source not found or missing vllm_mlx package: {source}")
    sys.path.insert(0, str(source))
    from vllm_mlx.api import speculative_tools

    return speculative_tools


def _rapid_mlx_source() -> Path:
    return Path(os.environ.get("RAPID_MLX_SOURCE", str(DEFAULT_RAPID_MLX_SOURCE)))


def _write_result(result: dict[str, Any], *, output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = output_root / f"speculative-tool-stress-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (run_dir / "summary.md").write_text(_markdown_summary(result))
    return run_dir


def _summary(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    speedups = [item["speedup"] for item in scenarios if isinstance(item.get("speedup"), (int, float))]
    return {
        "max_speedup": max(speedups) if speedups else None,
        "min_speedup": min(speedups) if speedups else None,
        "mean_speedup": sum(speedups) / len(speedups) if speedups else None,
    }


def _summary_line(result: dict[str, Any]) -> str:
    summary = result["summary"]
    return (
        "speedup min/mean/max = "
        f"{summary['min_speedup']:.3f}/{summary['mean_speedup']:.3f}/{summary['max_speedup']:.3f}"
    )


def _markdown_summary(result: dict[str, Any]) -> str:
    lines = [
        "# Speculative Tool Stress",
        "",
        f"- Rapid-MLX source: `{result['rapid_mlx_source']}`",
        f"- Turns per scenario: `{result['turns_per_scenario']}`",
        "",
        "| Scenario | Baseline s | Speculative s | Speedup | Time saved | Acceptance | Wasted | Disabled |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in result["scenarios"]:
        metrics = item["speculative"]["metrics"]
        lines.append(
            "| {scenario} | {baseline:.3f} | {speculative:.3f} | {speedup:.3f} | {saved:.1f}% | {acceptance:.3f} | {wasted} | {disabled} |".format(
                scenario=item["scenario"],
                baseline=item["baseline"]["elapsed_seconds"],
                speculative=item["speculative"]["elapsed_seconds"],
                speedup=item["speedup"],
                saved=item["time_saved_percent"],
                acceptance=metrics["acceptance_rate"] if metrics["acceptance_rate"] is not None else 0.0,
                wasted=metrics["speculations_wasted"],
                disabled=metrics["disabled_turns"],
            )
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
