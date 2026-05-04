from pathlib import Path

from benchmarks.config import load_benchmark_config
from benchmarks.experiments import (
    AnalyticsWriter,
    apply_command_overrides,
    load_experiment_config,
    score_profile_result,
)


def test_load_experiment_manifest_expands_rapid_smoke_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-smoke")

    assert len(runs) == 10
    assert {run.engine.name for run in runs} == {"rapid-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.5-4b"}
    assert [run.profile.name for run in runs] == [
        "baseline-hermes",
        "chunked-prefill-2048",
        "turboquant",
        "paged-cache",
        "high-gpu-95pct",
        "chunked-prefill-1024",
        "chunked-prefill-4096",
        "chunked-prefill-2048-turboquant",
        "chunked-prefill-2048-paged-cache",
        "chunked-prefill-2048-high-gpu-95pct",
    ]
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "grep_symbol",
        "grep_multi_symbol",
        "bash_fact",
        "bash_filter_count",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
    )
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "multi_turn",
        "json_object",
    )
    assert runs[0].task_timeout_seconds == 240
    assert "snake_game" not in runs[0].tasks
    assert len({run.cache_namespace for run in runs}) == len(runs)
    assert all(run.cache_namespace.endswith(run.profile.name) for run in runs)


def test_expand_rapid_overnight_includes_4b_and_9b_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-overnight")

    assert {run.model.name for run in runs} == {"qwen3.5-4b", "qwen3.5-9b"}
    assert len(runs) == 20
    assert "long_context_recall" in runs[0].probes
    assert "fix_test" in runs[0].tasks


def test_expand_rapid_risk_keeps_unstable_profiles_out_of_main_smoke():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    smoke_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "rapid-smoke")}
    risk_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "rapid-risk")}

    assert risk_profiles == {
        "thinking-enabled",
        "server-deterministic",
        "fast-prefill-4096",
        "stream-interval-8",
        "pin-system-prompt",
        "cache-memory-35pct",
        "kv-cache-8bit",
        "kv-cache-4bit",
        "mtp",
    }
    assert smoke_profiles.isdisjoint(risk_profiles)


def test_expand_vllm_mlx_smoke_profiles_without_swiftlm_or_rapid():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-smoke")

    assert len(runs) == 8
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.5-4b"}
    assert [run.profile.name for run in runs] == [
        "vllm-mtp",
        "vllm-stream-interval-8",
        "vllm-hermes-tools",
        "vllm-ssd-cache",
        "vllm-qwen-tools",
        "vllm-prefill-4096",
        "vllm-chunked-prefill-2048",
        "vllm-kv-cache-4bit",
    ]
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "grep_symbol",
        "grep_multi_symbol",
        "bash_fact",
        "bash_filter_count",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
    )
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "multi_turn",
        "json_object",
    )
    assert all(run.cache_namespace.endswith(run.profile.name) for run in runs)


def test_expand_vllm_mlx_risk_keeps_failed_and_control_profiles_out_of_smoke():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    smoke_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "vllm-mlx-smoke")}
    risk_runs = experiments.expand_runs(benchmark, "vllm-mlx-risk")
    risk_profiles = {run.profile.name for run in risk_runs}

    assert risk_profiles == {
        "vllm-baseline",
        "vllm-reasoning-qwen3",
        "vllm-paged-cache",
        "vllm-warm-prompts",
        "vllm-deterministic",
        "vllm-kv-cache-8bit",
        "vllm-reasoning-qwen3-qwen-tools",
        "vllm-paged-cache-repeat",
        "vllm-warm-prompts-repeat",
    }
    assert smoke_profiles.isdisjoint(risk_profiles)
    assert risk_runs[0].tasks == ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test")


def test_expand_vllm_mlx_combo_smoke_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-combo-smoke")

    assert len(runs) == 6
    assert [run.profile.name for run in runs] == [
        "vllm-mtp-stream-8",
        "vllm-mtp-qwen-tools",
        "vllm-stream-8-qwen-tools",
        "vllm-ssd-cache-stream-8",
        "vllm-prefill-4096-stream-8",
        "vllm-chunked-prefill-2048-stream-8",
    ]
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "grep_symbol",
        "grep_multi_symbol",
        "bash_fact",
        "bash_filter_count",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
    )
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "multi_turn",
        "json_object",
    )


def test_expand_vllm_mlx_overnight_repeats_top_profiles_and_runs_full_tasks():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-overnight")
    profiles = [run.profile.name for run in runs if run.model.name == "qwen3.5-4b"]

    assert "long_context_recall" in runs[0].probes
    assert "fix_test" in runs[0].tasks
    assert {"vllm-mtp-repeat", "vllm-stream-interval-8-repeat", "vllm-hermes-tools-repeat"}.issubset(profiles)
    assert len(runs) == 22


def test_expand_swiftlm_smoke_profiles_from_experiment_only_engine():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-smoke")

    assert len(runs) == 1
    assert {run.engine.name for run in runs} == {"swiftlm"}
    assert {run.model.name for run in runs} == {"qwen3.5-4b"}
    assert [run.profile.name for run in runs] == [
        "swiftlm-thinking-gpu-layers-auto",
    ]
    assert runs[0].tasks == (
        "read_value",
        "grep_symbol",
        "bash_fact",
        "edit_file",
        "run_passing_test",
        "fix_test_minimal",
    )
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "multi_turn",
        "json_object",
    )
    assert runs[0].command[0] == ".cache/swiftlm/SwiftLM/.build/release/SwiftLM"
    assert "--model" in runs[0].command


def test_expand_swiftlm_overnight_uses_large_mlx_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-overnight")

    assert {run.model.name for run in runs} == {
        "qwen3.6-27b-ud-q4-k-xl",
        "qwen3.6-35b-a3b-ud-q4-k-xl",
        "gemma-4-31b-it-q4-k-m",
    }
    assert len(runs) == 9
    assert {run.profile.name for run in runs} == {
        "swiftlm-thinking-gpu-layers-auto",
        "swiftlm-thinking-gpu-layers-auto-longctx",
        "swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx",
    }
    assert "long_context_recall" in runs[0].probes
    assert "fix_test_minimal" in runs[0].tasks
    assert "fix_test" in runs[0].tasks


def test_expand_swiftlm_longctx_and_moe_modes_use_large_qwen_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    longctx_runs = experiments.expand_runs(benchmark, "swiftlm-longctx")
    moe_runs = experiments.expand_runs(benchmark, "swiftlm-moe")

    assert {run.model.name for run in longctx_runs} == {"qwen3.6-27b-ud-q4-k-xl"}
    assert [run.profile.name for run in longctx_runs] == [
        "swiftlm-thinking-gpu-layers-auto-longctx",
        "swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx",
    ]
    assert "long_context_recall" in longctx_runs[0].probes
    assert longctx_runs[0].tasks == ("read_value", "grep_symbol")
    assert {run.model.name for run in moe_runs} == {"qwen3.6-35b-a3b-ud-q4-k-xl"}
    assert [run.profile.name for run in moe_runs] == [
        "swiftlm-thinking-stream-experts-topk-6",
        "swiftlm-thinking-stream-experts-topk-4",
        "swiftlm-thinking-stream-experts-turbo-kv",
    ]
    assert moe_runs[0].env_overrides == {"SWIFTLM_TOP_K": "6"}
    assert moe_runs[1].env_overrides == {"SWIFTLM_TOP_K": "4"}
    assert "fix_test_minimal" in moe_runs[0].tasks


def test_expand_swiftlm_risk_keeps_unstable_profiles_out_of_main_smoke():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    smoke_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "swiftlm-smoke")}
    risk_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "swiftlm-risk")}
    risk_runs = experiments.expand_runs(benchmark, "swiftlm-risk")

    assert risk_profiles == {
        "swiftlm-deterministic",
        "swiftlm-thinking",
        "swiftlm-stream-experts",
        "swiftlm-ssd-prefetch",
        "swiftlm-turbo-kv",
        "swiftlm-prefill-1024",
        "swiftlm-gpu-layers-auto",
        "swiftlm-top-k-40",
        "swiftlm-dflash",
        "swiftlm-thinking-stream-experts",
        "swiftlm-thinking-ssd-prefetch",
        "swiftlm-thinking-dflash",
    }
    assert smoke_profiles.isdisjoint(risk_profiles)
    assert risk_runs[0].tasks == ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test")


def test_expand_large_smoke_runs_baseline_profiles_on_requested_large_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "large-smoke")

    assert len(runs) == 9
    assert {run.engine.name for run in runs} == {"vllm-mlx", "rapid-mlx", "swiftlm"}
    assert {run.model.name for run in runs} == {
        "qwen3.6-27b-ud-q4-k-xl",
        "qwen3.6-35b-a3b-ud-q4-k-xl",
        "gemma-4-31b-it-q4-k-m",
    }
    assert {run.profile.name for run in runs} == {
        "vllm-baseline",
        "baseline-hermes",
        "swiftlm-baseline",
    }
    assert all(run.tasks == ("read_value",) for run in runs)


def test_expand_large_full_runs_full_task_set_on_requested_large_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "large-full")

    assert len(runs) == 9
    assert runs[0].tasks == ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test")
    assert runs[0].task_timeout_seconds == 1200


def test_profile_command_overrides_remove_replace_and_append_args():
    command = [
        "rapid-mlx",
        "serve",
        "model",
        "--stream-interval",
        "1",
        "--tool-call-parser",
        "hermes",
        "--no-thinking",
    ]

    overridden = apply_command_overrides(
        command,
        {
            "remove_args": ["--no-thinking"],
            "upsert_args": {"--stream-interval": "8", "--prefill-step-size": "4096"},
            "append_args": ["--pin-system-prompt"],
        },
    )

    assert "--no-thinking" not in overridden
    assert overridden[overridden.index("--stream-interval") + 1] == "8"
    assert overridden[overridden.index("--prefill-step-size") + 1] == "4096"
    assert overridden[-1] == "--pin-system-prompt"


def test_rapid_profile_expansion_applies_expected_command_overrides():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))
    by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "rapid-smoke")}

    risk_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "rapid-risk")}
    assert risk_by_profile["stream-interval-8"][risk_by_profile["stream-interval-8"].index("--stream-interval") + 1] == "8"
    assert "--pin-system-prompt" in risk_by_profile["pin-system-prompt"]
    assert "--kv-cache-quantization" in risk_by_profile["kv-cache-8bit"]
    assert risk_by_profile["kv-cache-8bit"][risk_by_profile["kv-cache-8bit"].index("--kv-cache-quantization-bits") + 1] == "8"
    assert "--kv-cache-turboquant" in by_profile["turboquant"]
    assert "--use-paged-cache" in by_profile["paged-cache"]
    assert by_profile["high-gpu-95pct"][by_profile["high-gpu-95pct"].index("--gpu-memory-utilization") + 1] == "0.95"
    assert by_profile["chunked-prefill-1024"][by_profile["chunked-prefill-1024"].index("--chunked-prefill-tokens") + 1] == "1024"
    assert by_profile["chunked-prefill-4096"][by_profile["chunked-prefill-4096"].index("--chunked-prefill-tokens") + 1] == "4096"
    assert "--kv-cache-turboquant" in by_profile["chunked-prefill-2048-turboquant"]
    assert "--use-paged-cache" in by_profile["chunked-prefill-2048-paged-cache"]
    assert (
        by_profile["chunked-prefill-2048-high-gpu-95pct"][
            by_profile["chunked-prefill-2048-high-gpu-95pct"].index("--gpu-memory-utilization") + 1
        ]
        == "0.95"
    )


def test_vllm_mlx_profile_expansion_applies_expected_command_overrides():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))
    by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "vllm-mlx-smoke")}
    risk_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "vllm-mlx-risk")}
    combo_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "vllm-mlx-combo-smoke")}

    assert "--enable-auto-tool-choice" in by_profile["vllm-hermes-tools"]
    assert by_profile["vllm-hermes-tools"][by_profile["vllm-hermes-tools"].index("--tool-call-parser") + 1] == "hermes"
    assert "--reasoning-parser" in risk_by_profile["vllm-reasoning-qwen3"]
    assert by_profile["vllm-stream-interval-8"][by_profile["vllm-stream-interval-8"].index("--stream-interval") + 1] == "8"
    assert "--use-paged-cache" in risk_by_profile["vllm-paged-cache"]
    assert "--kv-cache-quantization" in by_profile["vllm-kv-cache-4bit"]
    assert "--ssd-cache-dir" in by_profile["vllm-ssd-cache"]
    assert "--warm-prompts" in risk_by_profile["vllm-warm-prompts"]
    assert "--enable-mtp" in by_profile["vllm-mtp"]
    assert "--enable-mtp" in combo_by_profile["vllm-mtp-stream-8"]
    assert combo_by_profile["vllm-mtp-stream-8"][combo_by_profile["vllm-mtp-stream-8"].index("--stream-interval") + 1] == "8"
    assert "--enable-auto-tool-choice" in combo_by_profile["vllm-mtp-qwen-tools"]
    assert combo_by_profile["vllm-mtp-qwen-tools"][combo_by_profile["vllm-mtp-qwen-tools"].index("--tool-call-parser") + 1] == "qwen"
    assert "--ssd-cache-dir" in combo_by_profile["vllm-ssd-cache-stream-8"]


def test_swiftlm_profile_expansion_applies_expected_command_overrides():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))
    by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-smoke")}
    risk_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-risk")}
    longctx_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-longctx")}
    moe_by_profile = {run.profile.name: run for run in experiments.expand_runs(benchmark, "swiftlm-moe")}

    assert "--thinking" in by_profile["swiftlm-thinking-gpu-layers-auto"]
    assert by_profile["swiftlm-thinking-gpu-layers-auto"][by_profile["swiftlm-thinking-gpu-layers-auto"].index("--gpu-layers") + 1] == "auto"
    assert "--thinking" in risk_by_profile["swiftlm-thinking"]
    assert "--thinking" in longctx_by_profile["swiftlm-thinking-gpu-layers-auto-longctx"]
    assert (
        longctx_by_profile["swiftlm-thinking-gpu-layers-auto-longctx"][
            longctx_by_profile["swiftlm-thinking-gpu-layers-auto-longctx"].index("--ctx-size") + 1
        ]
        == "32768"
    )
    assert (
        longctx_by_profile["swiftlm-thinking-gpu-layers-auto-longctx"][
            longctx_by_profile["swiftlm-thinking-gpu-layers-auto-longctx"].index("--gpu-layers") + 1
        ]
        == "auto"
    )
    assert "--thinking" in longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"]
    assert "--turbo-kv" in longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"]
    assert (
        longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"][
            longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"].index("--ctx-size") + 1
        ]
        == "32768"
    )
    assert (
        longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"][
            longctx_by_profile["swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx"].index("--gpu-layers") + 1
        ]
        == "auto"
    )
    assert risk_by_profile["swiftlm-deterministic"][risk_by_profile["swiftlm-deterministic"].index("--temp") + 1] == "0"
    assert "--stream-experts" in risk_by_profile["swiftlm-stream-experts"]
    assert "--ssd-prefetch" in risk_by_profile["swiftlm-ssd-prefetch"]
    assert "--turbo-kv" in risk_by_profile["swiftlm-turbo-kv"]
    assert risk_by_profile["swiftlm-prefill-1024"][risk_by_profile["swiftlm-prefill-1024"].index("--prefill-size") + 1] == "1024"
    assert risk_by_profile["swiftlm-gpu-layers-auto"][risk_by_profile["swiftlm-gpu-layers-auto"].index("--gpu-layers") + 1] == "auto"
    assert "--thinking" in risk_by_profile["swiftlm-thinking-stream-experts"]
    assert "--stream-experts" in risk_by_profile["swiftlm-thinking-stream-experts"]
    assert "--stream-experts" in moe_by_profile["swiftlm-thinking-stream-experts-topk-6"].command
    assert moe_by_profile["swiftlm-thinking-stream-experts-topk-6"].env_overrides == {"SWIFTLM_TOP_K": "6"}
    assert moe_by_profile["swiftlm-thinking-stream-experts-topk-4"].env_overrides == {"SWIFTLM_TOP_K": "4"}
    assert "--turbo-kv" in moe_by_profile["swiftlm-thinking-stream-experts-turbo-kv"].command


def test_expand_pmetal_smoke_profiles_from_hf_experiment_model():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "pmetal-smoke")

    assert len(runs) == 6
    assert {run.engine.name for run in runs} == {"pmetal"}
    assert {run.model.name for run in runs} == {"qwen3-0.6b"}
    assert [run.profile.name for run in runs] == [
        "pmetal-baseline",
        "pmetal-max-seq-8192",
        "pmetal-kv-q8",
        "pmetal-no-kv-quant",
        "pmetal-turboquant-q3_5",
        "pmetal-fp8",
    ]
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "grep_symbol",
        "grep_multi_symbol",
        "bash_fact",
        "bash_filter_count",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
    )
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "multi_turn",
        "json_object",
    )
    assert runs[0].task_timeout_seconds == 240
    assert runs[0].command[:3] == [".cache/pmetal/bin/pmetal", "serve", "--model"]
    assert "Qwen/Qwen3-0.6B" in runs[0].command
    assert all(run.cache_namespace.endswith(run.profile.name) for run in runs)


def test_pmetal_profile_expansion_applies_expected_command_overrides():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))
    by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "pmetal-smoke")}

    assert "pmetal-continuous-batch" not in by_profile
    assert by_profile["pmetal-max-seq-8192"][by_profile["pmetal-max-seq-8192"].index("--max-seq-len") + 1] == "8192"
    assert by_profile["pmetal-kv-q8"][by_profile["pmetal-kv-q8"].index("--kv-quant") + 1] == "8"
    assert "--no-kv-quant" in by_profile["pmetal-no-kv-quant"]
    assert "--kv-turboquant" in by_profile["pmetal-turboquant-q3_5"]
    assert (
        by_profile["pmetal-turboquant-q3_5"][by_profile["pmetal-turboquant-q3_5"].index("--kv-turboquant-preset") + 1]
        == "q3_5"
    )
    assert "--fp8" in by_profile["pmetal-fp8"]


def test_score_profile_result_balances_reliability_tools_speed_and_resources():
    score = score_profile_result(
        {
            "ok": True,
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "cleanup": [{"name": "engine", "returncode": 0}],
            "api_results": [
                {
                    "probe": {
                        "name": "tool_shape",
                        "ok": True,
                        "response_shape": "valid_tool_calls",
                        "tokens_per_second": None,
                        "ttft_seconds": None,
                    }
                },
                {
                    "probe": {
                        "name": "throughput_short",
                        "ok": True,
                        "response_shape": "chat",
                        "tokens_per_second": 120.0,
                        "ttft_seconds": 0.4,
                    }
                },
            ],
            "omp_results": [
                {
                    "ok": True,
                    "elapsed_seconds": 10.0,
                    "parsed": {"tool_execution_count": 2},
                    "validation": {"ok": True},
                }
            ],
        },
        {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25},
    )

    assert score["total"] == 1.0
    assert set(score["buckets"]) == {"reliability", "tool_behavior", "speed", "resource_behavior"}
    assert score["buckets"]["resource_behavior"] is None
    assert score["unavailable_buckets"] == ["resource_behavior"]


def test_score_profile_result_counts_required_tool_probe_as_tool_behavior():
    score = score_profile_result(
        {
            "ok": True,
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "api_results": [
                {
                    "probe": {
                        "name": "tool_required",
                        "ok": True,
                        "response_shape": "valid_tool_calls",
                    }
                }
            ],
            "omp_results": [],
            "cleanup": [{"name": "engine", "returncode": 0}],
        },
        {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25},
    )

    assert score["buckets"]["tool_behavior"] == 1.0


def test_analytics_writer_emits_jsonl_records_with_normalized_shape(tmp_path: Path):
    path = tmp_path / "analytics.jsonl"
    writer = AnalyticsWriter(path, run_id="run-1")

    writer.write("profile_started", profile="baseline-hermes", engine="rapid-mlx")

    record = writer.read_records()[0]
    assert record["schema_version"] == 1
    assert record["record_type"] == "profile_started"
    assert record["run_id"] == "run-1"
    assert record["profile"] == "baseline-hermes"
    assert record["engine"] == "rapid-mlx"
    assert "timestamp" in record
