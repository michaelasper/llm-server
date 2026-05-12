from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from benchmarks.speculative_tool_stress import (
    DEFAULT_RAPID_MLX_SOURCE,
    DEFAULT_SCENARIOS,
    Scenario,
    _chat_after_delay,
    _execute_tool,
    _is_hit,
    _jittered_delay,
    _load_speculative_tools,
    _main_tool_call,
    _markdown_summary,
    _rapid_mlx_source,
    _run_baseline,
    _run_speculative,
    _speculative_tool_call,
    _summary,
    _summary_line,
    _tool_call,
    _write_result,
    run_stress,
)


def test_scenario_dataclass_default_values():
    s = Scenario(
        name="test",
        main_delay_seconds=0.1,
        speculative_delay_seconds=0.02,
        tool_delay_seconds=0.3,
        hit_rate=0.5,
    )
    assert s.jitter_fraction == 0.18
    assert s.unsafe_speculation is False


def test_scenario_dataclass_custom_values():
    s = Scenario(
        name="custom",
        main_delay_seconds=0.5,
        speculative_delay_seconds=0.1,
        tool_delay_seconds=0.2,
        hit_rate=0.8,
        jitter_fraction=0.25,
        unsafe_speculation=True,
    )
    assert s.jitter_fraction == 0.25
    assert s.unsafe_speculation is True


def test_scenario_frozen():
    s = Scenario(name="a", main_delay_seconds=0.1, speculative_delay_seconds=0.02, tool_delay_seconds=0.3, hit_rate=0.5)
    with pytest.raises(AttributeError):
        s.name = "b"


def test_default_scenarios_count():
    assert len(DEFAULT_SCENARIOS) == 5


def test_default_scenarios_names():
    names = [s.name for s in DEFAULT_SCENARIOS]
    assert names == [
        "high_hit_slow_tool",
        "mixed_hit_slow_tool",
        "high_hit_fast_tool",
        "low_hit_auto_disable",
        "unsafe_speculation",
    ]


def test_default_scenarios_unsafe_flag():
    unsafe = [s for s in DEFAULT_SCENARIOS if s.unsafe_speculation]
    assert len(unsafe) == 1
    assert unsafe[0].name == "unsafe_speculation"


def test_default_rapid_mlx_source_is_under_home():
    assert DEFAULT_RAPID_MLX_SOURCE == Path.home() / "source" / "Rapid-MLX"


def test_is_hit_always_true_when_rate_one():
    for i in range(20):
        assert _is_hit(i, 1.0) is True


def test_is_hit_always_false_when_rate_zero():
    for i in range(20):
        assert _is_hit(i, 0.0) is False


def test_is_hit_partial_rate():
    hits = sum(1 for i in range(10) if _is_hit(i, 0.6))
    assert hits == 6


def test_is_hit_exact_boundary_rate():
    hits = sum(1 for i in range(10) if _is_hit(i, 0.5))
    assert hits == 5


def test_is_hit_above_one_treated_as_one():
    for i in range(10):
        assert _is_hit(i, 1.5) is True


def test_is_hit_below_zero_treated_as_zero():
    for i in range(10):
        assert _is_hit(i, -0.1) is False


def test_jittered_delay_cycle_pattern():
    scenario = Scenario(name="t", main_delay_seconds=1.0, speculative_delay_seconds=0.1, tool_delay_seconds=0.2, hit_rate=0.5)
    offsets = (-2, -1, 0, 1, 2)
    for i in range(10):
        delay = _jittered_delay(1.0, i, scenario)
        offset = offsets[i % 5]
        expected = max(0.0, 1.0 * (1.0 + 0.18 * offset / 2.0))
        assert delay == pytest.approx(expected)


def test_jittered_delay_never_negative():
    scenario = Scenario(name="t", main_delay_seconds=0.01, speculative_delay_seconds=0.01, tool_delay_seconds=0.01, hit_rate=0.5, jitter_fraction=1.0)
    for i in range(20):
        delay = _jittered_delay(0.01, i, scenario)
        assert delay >= 0.0


def test_jittered_delay_zero_base():
    scenario = Scenario(name="t", main_delay_seconds=0.0, speculative_delay_seconds=0.0, tool_delay_seconds=0.0, hit_rate=0.5)
    for i in range(10):
        assert _jittered_delay(0.0, i, scenario) == 0.0


def test_tool_call_structure():
    tc = _tool_call("lookup_value", key="agent-0", latency_seconds=0.55)
    assert tc["name"] == "lookup_value"
    assert tc["arguments"]["key"] == "agent-0"
    assert tc["arguments"]["latency_ms"] == pytest.approx(550.0, abs=0.01)


def test_tool_call_latency_rounding():
    tc = _tool_call("edit", key="x", latency_seconds=0.1234567)
    assert isinstance(tc["arguments"]["latency_ms"], float)


def test_main_tool_call():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.55, hit_rate=1.0)
    tc = _main_tool_call(0, scenario)
    assert tc["name"] == "lookup_value"
    assert tc["arguments"]["key"] == "agent-0"


def test_main_tool_call_cycles_agents():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.1, hit_rate=1.0)
    keys = [_main_tool_call(i, scenario)["arguments"]["key"] for i in range(8)]
    assert keys == ["agent-0", "agent-1", "agent-2", "agent-3", "agent-0", "agent-1", "agent-2", "agent-3"]


def test_speculative_tool_call_hit_returns_main():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.55, hit_rate=1.0)
    tc = _speculative_tool_call(0, scenario)
    assert tc["name"] == "lookup_value"
    assert tc["arguments"]["key"] == "agent-0"


def test_speculative_tool_call_miss_returns_wrong_key():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.55, hit_rate=0.0)
    tc = _speculative_tool_call(0, scenario)
    assert tc["name"] == "lookup_value"
    assert tc["arguments"]["key"] == "wrong-0"


def test_speculative_tool_call_unsafe_returns_edit():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.35, hit_rate=1.0, unsafe_speculation=True)
    tc = _speculative_tool_call(0, scenario)
    assert tc["name"] == "edit_file"


def test_speculative_tool_call_partial_hit_mixes_keys():
    scenario = Scenario(name="t", main_delay_seconds=0.3, speculative_delay_seconds=0.05, tool_delay_seconds=0.55, hit_rate=0.6)
    keys = [_speculative_tool_call(i, scenario)["arguments"]["key"] for i in range(10)]
    main_keys = [k for k in keys if k.startswith("agent-")]
    wrong_keys = [k for k in keys if k.startswith("wrong-")]
    assert len(main_keys) == 6
    assert len(wrong_keys) == 4


def test_chat_after_delay_returns_tool_calls():
    tc = {"name": "test", "arguments": {"key": "val"}}
    chat = _chat_after_delay(tc, 0.0)
    result = asyncio.run(chat())
    assert result == {"tool_calls": [tc]}


def test_chat_after_delay_respects_delay():
    import time

    tc = {"name": "test", "arguments": {}}
    chat = _chat_after_delay(tc, 0.05)
    started = time.perf_counter()
    asyncio.run(chat())
    elapsed = time.perf_counter() - started
    assert elapsed >= 0.04


def test_execute_tool_with_dict_arguments():
    tc = {"name": "lookup_value", "arguments": {"key": "x", "latency_ms": 0.0}}
    result = asyncio.run(_execute_tool(tc))
    assert result["ok"] is True
    assert result["name"] == "lookup_value"
    assert result["key"] == "x"


def test_execute_tool_with_string_arguments():
    tc = {"name": "edit", "arguments": json.dumps({"key": "y", "latency_ms": 0.0})}
    result = asyncio.run(_execute_tool(tc))
    assert result["ok"] is True
    assert result["key"] == "y"


def test_execute_tool_with_empty_string_arguments():
    tc = {"name": "test", "arguments": ""}
    result = asyncio.run(_execute_tool(tc))
    assert result["ok"] is True
    assert result["key"] is None


def test_execute_tool_respects_latency():
    import time

    tc = {"name": "slow", "arguments": {"latency_ms": 50.0}}
    started = time.perf_counter()
    asyncio.run(_execute_tool(tc))
    elapsed = time.perf_counter() - started
    assert elapsed >= 0.04


def test_execute_tool_extracts_name_from_function_nested():
    tc = {"function": {"name": "nested_fn"}, "arguments": {}}
    result = asyncio.run(_execute_tool(tc))
    assert result["name"] == "nested_fn"


def test_load_speculative_tools_raises_on_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="Rapid-MLX source not found"):
        _load_speculative_tools(tmp_path / "nonexistent")


def test_load_speculative_tools_raises_on_missing_vllm_mlx(tmp_path):
    source = tmp_path / "rapid"
    source.mkdir()
    with pytest.raises(FileNotFoundError, match="missing vllm_mlx package"):
        _load_speculative_tools(source)


def test_load_speculative_tools_succeeds_with_vllm_mlx(tmp_path):
    source = tmp_path / "rapid"
    (source / "vllm_mlx" / "api").mkdir(parents=True)
    fake_module = MagicMock()
    fake_module.SpeculativeToolMetrics = MagicMock
    fake_module.SpeculativeToolPolicy = MagicMock
    fake_module.run_speculative_tool_turn = AsyncMock()

    with patch.dict(sys.modules, {"vllm_mlx.api.speculative_tools": fake_module}):
        result = _load_speculative_tools(source)
        assert result is fake_module


def test_rapid_mlx_source_default(monkeypatch):
    monkeypatch.delenv("RAPID_MLX_SOURCE", raising=False)
    assert _rapid_mlx_source() == DEFAULT_RAPID_MLX_SOURCE


def test_rapid_mlx_source_from_env(monkeypatch):
    monkeypatch.setenv("RAPID_MLX_SOURCE", "/custom/path")
    assert _rapid_mlx_source() == Path("/custom/path")


def test_run_baseline_returns_elapsed_and_count():
    scenario = Scenario(name="t", main_delay_seconds=0.0, speculative_delay_seconds=0.0, tool_delay_seconds=0.0, hit_rate=1.0)
    result = asyncio.run(_run_baseline(scenario=scenario, turns=3))
    assert "elapsed_seconds" in result
    assert result["main_tool_calls"] == 3
    assert result["elapsed_seconds"] >= 0.0


def test_run_baseline_elapsed_increases_with_turns():
    scenario = Scenario(name="t", main_delay_seconds=0.01, speculative_delay_seconds=0.01, tool_delay_seconds=0.01, hit_rate=1.0)
    r1 = asyncio.run(_run_baseline(scenario=scenario, turns=2))
    r2 = asyncio.run(_run_baseline(scenario=scenario, turns=5))
    assert r2["elapsed_seconds"] > r1["elapsed_seconds"]


def test_run_speculative_returns_metrics():
    fake_metrics = MagicMock()
    fake_metrics.to_dict.return_value = {"acceptance_rate": 1.0, "speculations_wasted": 0, "disabled_turns": 0}

    fake_module = MagicMock()
    fake_module.SpeculativeToolMetrics.return_value = fake_metrics
    fake_module.SpeculativeToolPolicy.return_value = MagicMock()
    fake_module.run_speculative_tool_turn = AsyncMock()

    scenario = Scenario(name="t", main_delay_seconds=0.0, speculative_delay_seconds=0.0, tool_delay_seconds=0.0, hit_rate=1.0)
    result = asyncio.run(_run_speculative(scenario=scenario, turns=3, speculative_tools=fake_module))

    assert "elapsed_seconds" in result
    assert "metrics" in result
    assert result["metrics"]["acceptance_rate"] == 1.0
    assert fake_module.run_speculative_tool_turn.call_count == 3


def test_run_speculative_creates_policy_with_correct_params():
    fake_metrics = MagicMock()
    fake_metrics.to_dict.return_value = {"acceptance_rate": None, "speculations_wasted": 0, "disabled_turns": 0}

    fake_module = MagicMock()
    fake_module.SpeculativeToolMetrics.return_value = fake_metrics
    fake_module.SpeculativeToolPolicy.return_value = MagicMock()
    fake_module.run_speculative_tool_turn = AsyncMock()

    scenario = Scenario(name="t", main_delay_seconds=0.0, speculative_delay_seconds=0.0, tool_delay_seconds=0.0, hit_rate=1.0)
    asyncio.run(_run_speculative(scenario=scenario, turns=1, speculative_tools=fake_module))

    fake_module.SpeculativeToolPolicy.assert_called_once_with(
        min_observations_before_disable=4,
        min_acceptance_rate=0.2,
        auto_disable=True,
    )


def test_run_stress_with_mocked_load(monkeypatch):
    fake_module = MagicMock()
    fake_metrics = MagicMock()
    fake_metrics.to_dict.return_value = {"acceptance_rate": 1.0, "speculations_wasted": 0, "disabled_turns": 0}
    fake_module.SpeculativeToolMetrics.return_value = fake_metrics
    fake_module.SpeculativeToolPolicy.return_value = MagicMock()
    fake_module.run_speculative_tool_turn = AsyncMock()

    monkeypatch.setattr("benchmarks.speculative_tool_stress._load_speculative_tools", lambda path: fake_module)

    result = asyncio.run(run_stress(turns=1, rapid_mlx_source=Path("/fake")))

    assert result["record_type"] == "speculative_tool_stress"
    assert result["turns_per_scenario"] == 1
    assert "timestamp" in result
    assert len(result["scenarios"]) == len(DEFAULT_SCENARIOS)
    assert result["rapid_mlx_source"] == str(Path("/fake"))


def test_run_stress_computes_speedup(monkeypatch):
    fake_module = MagicMock()
    fake_metrics = MagicMock()
    fake_metrics.to_dict.return_value = {"acceptance_rate": 1.0, "speculations_wasted": 0, "disabled_turns": 0}
    fake_module.SpeculativeToolMetrics.return_value = fake_metrics
    fake_module.SpeculativeToolPolicy.return_value = MagicMock()
    fake_module.run_speculative_tool_turn = AsyncMock()

    monkeypatch.setattr("benchmarks.speculative_tool_stress._load_speculative_tools", lambda path: fake_module)

    result = asyncio.run(run_stress(turns=1, rapid_mlx_source=Path("/fake")))

    for item in result["scenarios"]:
        assert "speedup" in item
        assert "time_saved_percent" in item
        assert "baseline" in item
        assert "speculative" in item
        assert "parameters" in item


def test_summary_empty_list():
    assert _summary([]) == {"max_speedup": None, "min_speedup": None, "mean_speedup": None}


def test_summary_with_values():
    scenarios = [
        {"speedup": 1.5},
        {"speedup": 2.0},
        {"speedup": 3.0},
    ]
    result = _summary(scenarios)
    assert result["max_speedup"] == 3.0
    assert result["min_speedup"] == 1.5
    assert result["mean_speedup"] == pytest.approx(2.166667, rel=1e-3)


def test_summary_skips_none_speedups():
    scenarios = [
        {"speedup": 1.0},
        {"speedup": None},
        {"speedup": 2.0},
    ]
    result = _summary(scenarios)
    assert result["max_speedup"] == 2.0
    assert result["mean_speedup"] == pytest.approx(1.5)


def test_summary_skips_non_numeric():
    scenarios = [
        {"speedup": 1.0},
        {"speedup": "fast"},
        {"speedup": 2.0},
    ]
    result = _summary(scenarios)
    assert result["max_speedup"] == 2.0


def test_summary_line_format():
    result = {
        "summary": {"min_speedup": 1.1, "mean_speedup": 2.2, "max_speedup": 3.3},
    }
    line = _summary_line(result)
    assert "speedup min/mean/max" in line
    assert "1.100" in line
    assert "2.200" in line
    assert "3.300" in line


def test_write_result_creates_files(tmp_path):
    result = {
        "rapid_mlx_source": "/fake",
        "turns_per_scenario": 5,
        "scenarios": [],
        "summary": {"max_speedup": None, "min_speedup": None, "mean_speedup": None},
    }
    run_dir = _write_result(result, output_root=tmp_path)
    assert (run_dir / "result.json").is_file()
    assert (run_dir / "summary.md").is_file()

    data = json.loads((run_dir / "result.json").read_text())
    assert data["turns_per_scenario"] == 5


def test_write_result_json_sorted_keys(tmp_path):
    result = {
        "rapid_mlx_source": "/fake",
        "turns_per_scenario": 1,
        "scenarios": [],
        "summary": {},
    }
    run_dir = _write_result(result, output_root=tmp_path)
    text = (run_dir / "result.json").read_text()
    assert '"rapid_mlx_source"' in text


def test_markdown_summary_contains_table():
    result = {
        "rapid_mlx_source": "/fake",
        "turns_per_scenario": 2,
        "scenarios": [
            {
                "scenario": "high_hit_slow_tool",
                "speedup": 1.5,
                "time_saved_percent": 33.3,
                "baseline": {"elapsed_seconds": 3.0},
                "speculative": {"elapsed_seconds": 2.0, "metrics": {"acceptance_rate": 1.0, "speculations_wasted": 0, "disabled_turns": 0}},
            }
        ],
    }
    md = _markdown_summary(result)
    assert "# Speculative Tool Stress" in md
    assert "high_hit_slow_tool" in md
    assert "1.500" in md
    assert "33.3%" in md


def test_markdown_summary_handles_none_acceptance_rate():
    result = {
        "rapid_mlx_source": "/fake",
        "turns_per_scenario": 1,
        "scenarios": [
            {
                "scenario": "test",
                "speedup": 1.0,
                "time_saved_percent": 0.0,
                "baseline": {"elapsed_seconds": 1.0},
                "speculative": {"elapsed_seconds": 1.0, "metrics": {"acceptance_rate": None, "speculations_wasted": 5, "disabled_turns": 2}},
            }
        ],
    }
    md = _markdown_summary(result)
    assert "0.000" in md
    assert "5" in md
    assert "2" in md


def test_main_parses_args_and_runs(monkeypatch, tmp_path):
    stress_result = {
        "record_type": "speculative_tool_stress",
        "timestamp": "2026-01-01T00:00:00",
        "rapid_mlx_source": "/fake",
        "turns_per_scenario": 2,
        "scenarios": [],
        "summary": {"max_speedup": 2.0, "min_speedup": 1.0, "mean_speedup": 1.5},
    }
    run_dir = tmp_path / "output"
    run_dir.mkdir()

    monkeypatch.setattr("benchmarks.speculative_tool_stress.asyncio.run", lambda coro: stress_result)
    monkeypatch.setattr("benchmarks.speculative_tool_stress._write_result", lambda result, output_root: run_dir)
    monkeypatch.setattr("benchmarks.speculative_tool_stress._summary_line", lambda r: "mocked summary")
    monkeypatch.setattr(
        sys,
        "argv",
        ["speculative_tool_stress", "--turns", "2", "--rapid-mlx-source", str(tmp_path), "--output-root", str(tmp_path)],
    )

    from benchmarks.speculative_tool_stress import main

    main()
