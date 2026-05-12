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


def test_expand_kir_ai_origin_main_smoke_uses_direct_api_only():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "kir-ai-origin-main-smoke")

    assert [(run.engine.name, run.model.name, run.profile.name) for run in runs] == [
        ("kir-ai-origin-main", "kir-ai-deterministic", "kir-ai-deterministic-smoke")
    ]
    run = runs[0]
    assert run.served_model == "local-qwen36"
    assert run.probes == ("chat_short", "chat_stream", "throughput_short")
    assert run.tasks == ()
    assert run.fail_fast_probes == ("chat_short", "chat_stream")
    assert run.fail_fast_tasks == ()
    assert run.request_timeout_seconds == 60
    assert run.task_timeout_seconds == 120
    assert run.omp_overrides == {}
    assert "--revision" in run.command
    assert "origin/main" in run.command
    assert "--deterministic-test-backend" in run.command


def test_expand_kir_ai_origin_main_adversarial_chat_uses_mlx_inference_backend():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "kir-ai-origin-main-adversarial-chat")

    assert [(run.engine.name, run.model.name, run.profile.name) for run in runs] == [
        ("kir-ai-origin-main", "kir-ai-qwen36-27b-mlx", "kir-ai-qwen36-27b-mlx-adversarial-chat")
    ]
    run = runs[0]
    assert run.served_model == "local-qwen36-27b"
    assert run.probes == ("chat_short", "adversarial_chat")
    assert run.tasks == ()
    assert run.fail_fast_probes == ("chat_short",)
    assert run.fail_fast_tasks == ()
    assert run.request_timeout_seconds == 90
    assert run.task_timeout_seconds == 180
    assert run.omp_overrides == {}
    assert "--deterministic-test-backend" not in run.command
    assert run.command[run.command.index("--model-id") + 1] == "local-qwen36-27b"
    assert run.command[run.command.index("--hf-snapshot") + 1] == "mlx-community/Qwen3.6-27B-4bit"
    assert run.command[run.command.index("--loader") + 1] == "mlx"
    assert run.command[run.command.index("--family") + 1] == "qwen"
    assert "--start-mlx-server" in run.command


def test_expand_kir_ai_origin_main_omp_smoke_preserves_origin_main_engine():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "kir-ai-origin-main-omp-smoke")

    assert [(run.engine.name, run.model.name, run.profile.name) for run in runs] == [
        ("kir-ai-origin-main", "kir-ai-deterministic", "kir-ai-deterministic-omp-smoke")
    ]
    run = runs[0]
    assert run.served_model == "local-qwen36"
    assert run.probes == ("chat_short", "tool_required", "json_object")
    assert run.tasks == ("read_value",)
    assert run.fail_fast_probes == ("chat_short",)
    assert run.fail_fast_tasks == ("read_value",)
    assert run.omp_overrides["provider_name"] == "bench-kir-ai-origin-main"
    assert run.omp_overrides["provider_context_window"] == 8192
    assert run.omp_overrides["provider_max_tokens"] == 256
    assert run.omp_overrides["tools"] == ("read", "bash", "edit", "grep", "find")
    assert "--deterministic-test-backend" in run.command


def test_expand_rapid_overnight_includes_4b_and_9b_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-overnight")

    assert {run.model.name for run in runs} == {"qwen3.5-4b", "qwen3.5-9b"}
    assert len(runs) == 20
    assert "long_context_recall" in runs[0].probes
    assert "fix_test" in runs[0].tasks


def test_expand_rapid_0610_cache_risk_reuses_prefix_cache_namespace():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0610-cache-risk")

    assert len(runs) == 3
    assert {run.engine.name for run in runs} == {"rapid-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.5-9b"}
    assert [run.profile.name for run in runs] == [
        "rapid-0610-kv4-shared-cache",
        "rapid-0610-turboquant-shared-cache",
        "rapid-0610-turboquant-paged-shared-cache",
    ]
    assert {run.cache_namespace for run in runs} == {"rapid-0610-shared-prefix-cache"}
    assert runs[0].fail_fast_probes == ("tool_required", "json_object")
    assert runs[0].fail_fast_tasks == ("read_value", "bash_filter_count", "edit_json")
    assert "--kv-cache-quantization" in runs[0].command
    assert "--kv-cache-turboquant" in runs[1].command
    assert "--use-paged-cache" in runs[2].command
    assert runs[0].tasks == ("read_value", "bash_filter_count", "edit_json", "fix_test_minimal")


def test_expand_rapid_0610_cache_confirm_runs_only_best_cache_profile():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0610-cache-confirm")

    assert len(runs) == 1
    run = runs[0]
    assert run.engine.name == "rapid-mlx"
    assert run.model.name == "qwen3.5-9b"
    assert run.profile.name == "rapid-0610-turboquant-paged-shared-cache"
    assert run.cache_namespace == "rapid-0610-shared-prefix-cache"
    assert run.fail_fast_probes == ("tool_required", "json_object")
    assert run.fail_fast_tasks == ("read_value", "bash_filter_count", "edit_json")
    assert run.tasks == ("read_value", "bash_filter_count", "edit_json", "fix_test_minimal")
    assert "--kv-cache-turboquant" in run.command
    assert "--use-paged-cache" in run.command


def test_expand_rapid_latest_feature_gate_targets_streaming_tools_and_cache_restart():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-latest-feature-gate")
    names = [(run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("qwen3.5-9b", "rapid-latest-native-tools-9b-control"),
        ("qwen3.5-9b", "rapid-latest-cache-seed-9b-kv4"),
        ("qwen3.5-9b", "rapid-latest-cache-reload-9b-turbo-paged"),
        ("qwen3.6-35b-a3b-mlx-4bit", "rapid-latest-qwen35-turbo-paged-ctx-32k"),
    ]
    assert {run.engine.name for run in runs} == {"rapid-mlx"}
    assert all(run.fail_fast_probes == ("tool_required", "tool_required_stream", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_filter_count", "edit_json") for run in runs)
    assert all("tool_required_stream" in run.probes for run in runs)
    assert all(run.post_task_probes == ("tool_required_stream", "tool_required", "json_object") for run in runs)
    assert runs[1].cache_namespace == "rapid-latest-9b-shared-prefix-cache"
    assert runs[2].cache_namespace == "rapid-latest-9b-shared-prefix-cache"
    assert "--kv-cache-quantization" in runs[1].command
    assert runs[1].command[runs[1].command.index("--kv-cache-quantization-bits") + 1] == "4"
    assert "--kv-cache-turboquant" in runs[2].command
    assert "--use-paged-cache" in runs[2].command
    assert runs[3].context_window == 32768
    assert "--kv-cache-turboquant" in runs[3].command
    assert "--use-paged-cache" in runs[3].command


def test_expand_rapid_0615_cache_compat_gate_targets_qwen35_cache_and_stream_fixes():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0615-cache-compat-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-turbo-paged-32k-control"),
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-kv4-shared-cache-32k"),
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-turbo-paged-shared-cache-32k"),
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-stream8-turbo-paged-32k"),
    ]
    assert experiments.run_modes["rapid-0615-cache-compat-gate"].run_order == "profile"
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 1200 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(
        run.fail_fast_probes == ("tool_required", "tool_required_stream", "json_object", "context_recall_32k")
        for run in runs
    )
    assert all(
        run.fail_fast_tasks == ("read_code_value", "read_code_body_value", "edit_code_constant", "bash_filter_count")
        for run in runs
    )
    assert all(
        run.probes
        == (
            "chat_short",
            "chat_stream",
            "multi_turn",
            "tool_required",
            "tool_required_stream",
            "json_object",
            "context_recall_32k",
        )
        for run in runs
    )
    assert all(
        run.tasks
        == ("read_code_value", "read_code_body_value", "edit_code_constant", "bash_filter_count", "repo_config_repair")
        for run in runs
    )
    assert all(
        run.post_task_probes == ("tool_required_stream", "tool_required", "json_object", "context_recall_32k")
        for run in runs
    )

    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["rapid-0615-qwen35-kv4-shared-cache-32k"].cache_namespace == (
        "rapid-0615-qwen35-shared-prefix-cache"
    )
    assert by_profile["rapid-0615-qwen35-turbo-paged-shared-cache-32k"].cache_namespace == (
        "rapid-0615-qwen35-shared-prefix-cache"
    )
    assert "--kv-cache-quantization" in by_profile["rapid-0615-qwen35-kv4-shared-cache-32k"].command
    assert by_profile["rapid-0615-qwen35-kv4-shared-cache-32k"].command[
        by_profile["rapid-0615-qwen35-kv4-shared-cache-32k"].command.index("--kv-cache-quantization-bits") + 1
    ] == "4"
    assert "--kv-cache-turboquant" in by_profile["rapid-0615-qwen35-turbo-paged-32k-control"].command
    assert "--use-paged-cache" in by_profile["rapid-0615-qwen35-turbo-paged-shared-cache-32k"].command
    assert by_profile["rapid-0615-qwen35-stream8-turbo-paged-32k"].command[
        by_profile["rapid-0615-qwen35-stream8-turbo-paged-32k"].command.index("--stream-interval") + 1
    ] == "8"
    assert by_profile["rapid-0615-qwen35-stream8-turbo-paged-32k"].omp_overrides["provider_name"] == (
        "bench-rapid-mlx-0615-qwen35-stream8"
    )
    assert by_profile["rapid-0615-qwen35-stream8-turbo-paged-32k"].omp_overrides["disable_skills"] is True


def test_expand_rapid_0615_omp_compat_gate_targets_single_shared_cache_profile():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0615-omp-compat-gate")

    assert [(run.engine.name, run.model.name, run.profile.name) for run in runs] == [
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-turbo-paged-shared-cache-32k")
    ]
    assert runs[0].tasks == ("read_code_value", "read_code_body_value", "edit_code_constant")
    assert runs[0].fail_fast_tasks == ("read_code_value",)
    assert runs[0].post_task_probes == ("tool_required_stream", "tool_required", "json_object", "context_recall_32k")


def test_expand_rapid_0615_repo_config_repair_loop_gate_targets_hung_profile():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0615-repo-config-repair-loop-gate")

    assert [(run.engine.name, run.model.name, run.profile.name) for run in runs] == [
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-turbo-paged-32k-control")
    ]
    run = runs[0]
    assert run.context_window == 32768
    assert run.task_timeout_seconds == 300
    assert run.request_timeout_seconds == 1200
    assert run.fail_fast_probes == ("tool_required", "tool_required_stream", "json_object")
    assert run.fail_fast_tasks == ("repo_config_repair",)
    assert run.probes == ("tool_required", "tool_required_stream", "json_object")
    assert run.post_task_probes == ("tool_required_stream", "tool_required", "json_object")
    assert run.tasks == ("repo_config_repair",)
    assert "--kv-cache-turboquant" in run.command
    assert "--use-paged-cache" in run.command
    assert run.omp_overrides["provider_name"] == "bench-rapid-mlx-0615-qwen35-turbo-paged"


def test_expand_rapid_0615_context_gate_targets_135k_candidates():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-0615-context-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "rapid-0615-qwen35-kv4-135k",
        "rapid-0615-qwen35-kv4-pflash-135k",
        "rapid-0615-qwen35-turbo-paged-135k-control",
        "rapid-0615-qwen35-kv4-pin-system-135k",
    ]
    assert {run.engine.name for run in runs} == {"rapid-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.task_timeout_seconds == 600 for run in runs)
    assert all(
        run.fail_fast_probes
        == ("tool_required", "json_object", "tool_required_135k", "json_object_135k", "context_recall_135k")
        for run in runs
    )
    assert all(run.fail_fast_tasks == ("read_code_value", "bash_filter_count") for run in runs)
    assert all("tool_required_135k" in run.probes for run in runs)
    assert all("json_object_135k" in run.probes for run in runs)
    assert all("context_recall_135k" in run.probes for run in runs)
    assert all(run.post_task_probes == ("tool_required_stream", "tool_required", "json_object", "context_recall_135k") for run in runs)
    assert all(run.tasks == ("read_code_value", "read_code_body_value", "bash_filter_count") for run in runs)
    assert by_profile["rapid-0615-qwen35-kv4-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-135k"].command.index("--kv-cache-quantization-bits") + 1
    ] == "4"
    assert by_profile["rapid-0615-qwen35-kv4-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-135k"].command.index("--prefill-step-size") + 1
    ] == "4096"
    assert "--kv-cache-quantization" in by_profile["rapid-0615-qwen35-kv4-135k"].command
    assert by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command.index("--pflash") + 1
    ] == "auto"
    assert by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command.index("--pflash-keep-ratio") + 1
    ] == "0.20"
    assert "--kv-cache-quantization" in by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command
    assert "--pin-system-prompt" in by_profile["rapid-0615-qwen35-kv4-pin-system-135k"].command
    assert by_profile["rapid-0615-qwen35-turbo-paged-135k-control"].command[
        by_profile["rapid-0615-qwen35-turbo-paged-135k-control"].command.index("--max-cache-blocks") + 1
    ] == "4096"


def test_expand_rapid_pflash_ttft_gate_compares_qwen36_27b_and_35b_control_and_pflash():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-pflash-ttft-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "rapid-0615-qwen27-kv4-135k",
        "rapid-0615-qwen27-kv4-pflash-135k",
        "rapid-0615-qwen35-kv4-135k",
        "rapid-0615-qwen35-kv4-pflash-135k",
    ]
    assert {run.engine.name for run in runs} == {"rapid-mlx"}
    assert [(run.model.name, run.profile.name) for run in runs] == [
        ("qwen3.6-27b-mlx-4bit", "rapid-0615-qwen27-kv4-135k"),
        ("qwen3.6-27b-mlx-4bit", "rapid-0615-qwen27-kv4-pflash-135k"),
        ("qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-kv4-135k"),
        ("qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-kv4-pflash-135k"),
    ]
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.request_timeout_seconds == 300 for run in runs)
    assert all(run.tasks == () for run in runs)
    assert all(
        run.probes == ("chat_stream", "context_recall_stream_135k", "json_object_135k", "tool_required_135k")
        for run in runs
    )
    assert all(
        run.fail_fast_probes == ("context_recall_stream_135k", "json_object_135k", "tool_required_135k")
        for run in runs
    )
    assert "--pflash" not in by_profile["rapid-0615-qwen27-kv4-135k"].command
    assert by_profile["rapid-0615-qwen27-kv4-pflash-135k"].command[
        by_profile["rapid-0615-qwen27-kv4-pflash-135k"].command.index("--pflash") + 1
    ] == "auto"
    assert "--pflash" not in by_profile["rapid-0615-qwen35-kv4-135k"].command
    assert by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command.index("--pflash") + 1
    ] == "auto"


def test_expand_rapid_pflash_agentic_stress_gate_compares_qwen35_agent_workflows():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "rapid-pflash-agentic-stress-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "rapid-0615-qwen35-kv4-135k",
        "rapid-0615-qwen35-kv4-pflash-135k",
    ]
    assert [(run.model.name, run.profile.name) for run in runs] == [
        ("qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-kv4-135k"),
        ("qwen3.6-35b-a3b-mlx-4bit", "rapid-0615-qwen35-kv4-pflash-135k"),
    ]
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.proxy_stream_heartbeat_seconds == 30.0 for run in runs)
    assert all(run.fail_fast_tasks == ("agentic_sequence", "repo_config_repair", "deep_config_repair_96k") for run in runs)
    assert all(run.tasks == ("agentic_sequence", "repo_config_repair", "deep_config_repair_96k") for run in runs)
    assert all(
        run.probes == ("chat_stream", "tool_required_135k", "json_object_135k", "context_recall_stream_135k")
        for run in runs
    )
    assert "--pflash" not in by_profile["rapid-0615-qwen35-kv4-135k"].command
    assert by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command[
        by_profile["rapid-0615-qwen35-kv4-pflash-135k"].command.index("--pflash") + 1
    ] == "auto"


def test_expand_rapid_risk_keeps_unstable_profiles_out_of_main_smoke():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    smoke_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "rapid-smoke")}
    risk_profiles = {run.profile.name for run in experiments.expand_runs(benchmark, "rapid-risk")}

    assert risk_profiles == {
        "thinking-enabled",
        "server-deterministic",
        "fast-prefill-4096",
        "pflash-auto",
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

    assert len(runs) == 4
    assert [run.profile.name for run in runs] == [
        "vllm-ssd-cache-stream-8",
        "vllm-stream-8-qwen-tools",
        "vllm-mtp-stream-8",
        "vllm-prefill-4096-stream-8",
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


def test_expand_vllm_mlx_combo_9b_smoke_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-combo-9b-smoke")

    assert len(runs) == 4
    assert {run.model.name for run in runs} == {"qwen3.5-9b"}
    assert [run.profile.name for run in runs] == [
        "vllm-ssd-cache-stream-8",
        "vllm-stream-8-qwen-tools",
        "vllm-mtp-stream-8",
        "vllm-prefill-4096-stream-8",
    ]
    assert runs[0].task_timeout_seconds == 420
    assert "long_context_recall" not in runs[0].probes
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


def test_expand_vllm_mlx_9b_repair_smoke_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-9b-repair-smoke")

    assert len(runs) == 3
    assert {run.model.name for run in runs} == {"qwen3.5-9b"}
    assert [run.profile.name for run in runs] == [
        "vllm-prefill-4096-stream-8",
        "vllm-prefill-4096",
        "vllm-stream-interval-8",
    ]
    assert runs[0].task_timeout_seconds == 600
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "json_object",
    )
    assert runs[0].tasks == (
        "bash_filter_count",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
        "fix_test",
    )


def test_expand_vllm_mlx_overnight_promotes_combo_profiles_and_runs_full_tasks():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-overnight")
    profiles = [run.profile.name for run in runs if run.model.name == "qwen3.5-4b"]

    assert "long_context_recall" in runs[0].probes
    assert "fix_test" in runs[0].tasks
    assert profiles[:2] == ["vllm-ssd-cache-stream-8", "vllm-stream-8-qwen-tools"]
    assert {"vllm-mtp-qwen-tools", "vllm-chunked-prefill-2048-stream-8"}.isdisjoint(profiles)
    assert {"vllm-mtp-repeat", "vllm-stream-interval-8-repeat", "vllm-hermes-tools-repeat"}.isdisjoint(profiles)
    assert len(runs) == 20


def test_expand_vllm_mlx_large_gate_uses_qwen27b_with_small_fail_fast_task_set():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-large-gate")
    mode = experiments.run_modes["vllm-mlx-large-gate"]

    assert len(runs) == 2
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-27b-mlx-4bit"}
    assert [run.profile.name for run in runs] == ["vllm-prefill-4096-stream-8", "vllm-prefill-4096"]
    assert mode.fail_fast_probes == ("tool_required", "json_object")
    assert mode.fail_fast_tasks == ("read_value",)
    assert runs[0].tasks == ("read_value", "bash_filter_count", "edit_file", "fix_test_minimal")
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "json_object",
    )


def test_expand_vllm_mlx_qwen27b_quant_gate_compares_27b_quant_artifacts():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen27b-quant-gate")
    mode = experiments.run_modes["vllm-mlx-qwen27b-quant-gate"]

    assert len(runs) == 2
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-27b-mlx-4bit"}
    assert [run.profile.name for run in runs] == [
        "vllm-qwen27-prefill-4096-stream-8-ctx-135k",
        "vllm-qwen27-omp-low-8192-unique-provider-ctx-135k",
    ]
    assert mode.fail_fast_probes == (
        "tool_required",
        "json_object",
        "tool_required_32k",
        "json_object_32k",
        "context_recall_32k",
    )
    assert mode.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal")
    assert runs[0].tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal")
    assert runs[0].probes == (
        "chat_short",
        "tool_required",
        "json_object",
        "tool_required_32k",
        "json_object_32k",
        "context_recall_32k",
    )
    assert runs[0].post_task_probes == ("context_recall_135k",)
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.command[run.command.index("--max-kv-size") + 1] == "135168" for run in runs)
    assert all("qwen" in run.command for run in runs)
    assert runs[0].command[runs[0].command.index("--stream-interval") + 1] == "8"
    assert runs[1].omp_overrides["thinking"] == "low"
    assert runs[1].omp_overrides["provider_max_tokens"] == 8192
    assert runs[1].omp_overrides["provider_name"] == "bench-vllm-mlx-qwen27b-quant-gate"


def test_expand_vllm_mlx_qwen35b_quant_gate_compares_35b_a3b_quant_artifacts():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35b-quant-gate")
    mode = experiments.run_modes["vllm-mlx-qwen35b-quant-gate"]

    assert len(runs) == 2
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert [run.profile.name for run in runs] == [
        "vllm-qwen35-a3b-prefill-4096-stream-8-ctx-135k",
        "vllm-qwen35-a3b-omp-low-8192-unique-provider-ctx-135k",
    ]
    assert mode.fail_fast_probes == (
        "tool_required",
        "json_object",
        "tool_required_32k",
        "json_object_32k",
        "context_recall_32k",
    )
    assert mode.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal")
    assert runs[0].tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal")
    assert runs[0].probes == (
        "chat_short",
        "tool_required",
        "json_object",
        "tool_required_32k",
        "json_object_32k",
        "context_recall_32k",
    )
    assert runs[0].post_task_probes == ("context_recall_135k",)
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.command[run.command.index("--max-kv-size") + 1] == "135168" for run in runs)
    assert all("qwen" in run.command for run in runs)
    assert runs[0].command[runs[0].command.index("--stream-interval") + 1] == "8"
    assert runs[1].omp_overrides["thinking"] == "low"
    assert runs[1].omp_overrides["provider_max_tokens"] == 8192
    assert runs[1].omp_overrides["provider_name"] == "bench-vllm-mlx-qwen35b-quant-gate"


def test_expand_vllm_mlx_qwen35b_hparam_gate_uses_community_a3b_without_stream8_confounds():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35b-hparam-gate")
    mode = experiments.run_modes["vllm-mlx-qwen35b-hparam-gate"]
    by_profile = {run.profile.name: run for run in runs}

    assert len(runs) == 5
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert [run.profile.name for run in runs] == [
        "vllm-qwen35-a3b-prefill-4096-ctx-135k-control",
        "vllm-qwen35-a3b-prefill-2048-ctx-135k-control",
        "vllm-qwen35-a3b-prefill-4096-ctx-200k-control",
        "vllm-qwen35-a3b-omp-low-8192-unique-provider-ctx-200k",
        "vllm-qwen35-a3b-omp-low-8192-minimal-tools-ctx-200k",
    ]
    assert mode.fail_fast_probes == (
        "tool_required",
        "json_object",
        "tool_required_32k",
        "json_object_32k",
        "context_recall_32k",
    )
    assert mode.fail_fast_tasks == ("read_value", "edit_json")
    assert runs[0].tasks == ("read_value", "edit_json", "bash_sum_required", "fix_test_minimal")
    assert all(run.command[run.command.index("--stream-interval") + 1] == "1" for run in runs)
    assert by_profile["vllm-qwen35-a3b-prefill-4096-ctx-135k-control"].context_window == 135168
    assert by_profile["vllm-qwen35-a3b-prefill-2048-ctx-135k-control"].command[
        by_profile["vllm-qwen35-a3b-prefill-2048-ctx-135k-control"].command.index("--prefill-step-size") + 1
    ] == "2048"
    assert by_profile["vllm-qwen35-a3b-prefill-4096-ctx-200k-control"].context_window == 200000
    assert by_profile["vllm-qwen35-a3b-omp-low-8192-unique-provider-ctx-200k"].omp_overrides[
        "provider_name"
    ] == "bench-vllm-mlx-qwen35b-hparam-8192"
    assert by_profile["vllm-qwen35-a3b-omp-low-8192-unique-provider-ctx-200k"].omp_overrides[
        "provider_max_tokens"
    ] == 8192
    assert by_profile["vllm-qwen35-a3b-omp-low-8192-minimal-tools-ctx-200k"].omp_overrides["tools"] == (
        "read",
        "bash",
        "edit",
        "grep",
        "find",
    )
    assert by_profile["vllm-qwen35-a3b-omp-low-8192-minimal-tools-ctx-200k"].omp_overrides[
        "disable_skills"
    ] is True


def test_expand_vllm_mlx_qwen35b_production_gate_promotes_4096_and_repo_repair_tasks():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35b-production-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert len(runs) == 5
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert [run.profile.name for run in runs] == [
        "vllm-qwen35-prod-135k-4096-repeat-a",
        "vllm-qwen35-prod-135k-4096-repeat-b",
        "vllm-qwen35-prod-135k-4096-minimal-surface",
        "vllm-qwen35-frontier-200k-4096-control",
        "vllm-qwen35-frontier-200k-4096-minimal-surface",
    ]
    assert all(run.omp_overrides["provider_max_tokens"] == 4096 for run in runs)
    assert all(run.command[run.command.index("--stream-interval") + 1] == "1" for run in runs)
    assert by_profile["vllm-qwen35-prod-135k-4096-repeat-a"].context_window == 135168
    assert by_profile["vllm-qwen35-prod-135k-4096-repeat-a"].post_task_probes == ("context_recall_135k",)
    assert "repo_config_repair" in by_profile["vllm-qwen35-prod-135k-4096-repeat-a"].tasks
    assert "deep_config_repair_96k" not in by_profile["vllm-qwen35-prod-135k-4096-repeat-a"].tasks
    assert by_profile["vllm-qwen35-frontier-200k-4096-control"].context_window == 200000
    assert by_profile["vllm-qwen35-frontier-200k-4096-control"].post_task_probes == ("context_recall_200k",)
    assert "repo_config_repair" in by_profile["vllm-qwen35-frontier-200k-4096-control"].tasks
    assert "deep_config_repair_160k" not in by_profile["vllm-qwen35-frontier-200k-4096-control"].tasks
    assert by_profile["vllm-qwen35-prod-135k-4096-minimal-surface"].omp_overrides["disable_skills"] is True
    assert by_profile["vllm-qwen35-frontier-200k-4096-minimal-surface"].omp_overrides["tools"] == (
        "read",
        "bash",
        "edit",
        "grep",
        "find",
    )


def test_expand_vllm_mlx_qwen_quality_gate_compares_dense_27b_against_35b_a3b():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen-quality-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-qwen-quality-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-200k-4096-frontier"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-200k-4096-frontier"),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(
        run.fail_fast_probes == ("multi_turn", "tool_required", "json_object", "context_recall_32k")
        for run in runs
    )
    assert all(
        run.fail_fast_tasks
        == ("read_code_value", "state_tracking_log", "bash_sum_required", "edit_code_constant", "fix_test_minimal")
        for run in runs
    )
    assert all("state_tracking_log" in run.tasks for run in runs)
    assert all("repo_config_repair" in run.tasks for run in runs)
    assert all("deep_config_repair_96k" in run.tasks for run in runs)
    assert all(run.bonus_tasks == ("snake_game",) for run in runs)
    assert all(run.bonus_min_score == 0.9 for run in runs)
    assert runs[0].context_window == 135168
    assert runs[1].context_window == 135168
    assert runs[2].context_window == 200000
    assert runs[3].context_window == 200000
    assert runs[0].post_task_probes == ("context_recall_135k",)
    assert runs[2].post_task_probes == ("context_recall_200k",)
    assert all(run.command[run.command.index("--stream-interval") + 1] == "1" for run in runs)
    assert all(run.omp_overrides["thinking"] == "low" for run in runs)


def test_expand_vllm_mlx_qwen_prefill_shape_gate_compares_full_and_minimal_omp_surface():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen-prefill-shape-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-qwen-prefill-shape-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-prefill-shape-135k-minimal-surface"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-minimal-surface"),
    ]
    assert all(run.context_window == 135168 for run in runs)
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(
        run.fail_fast_probes == ("multi_turn", "tool_required", "json_object", "context_recall_32k")
        for run in runs
    )
    assert all(run.fail_fast_tasks == ("read_code_value", "state_tracking_log", "agentic_sequence") for run in runs)
    assert all(
        run.tasks
        == (
            "read_code_value",
            "state_tracking_log",
            "bash_sum_required",
            "edit_code_constant",
            "fix_test_minimal",
            "agentic_sequence",
        )
        for run in runs
    )
    assert runs[1].omp_overrides["disable_skills"] is True
    assert runs[1].omp_overrides["tools"] == ("read", "bash", "edit", "grep", "find")
    assert runs[3].omp_overrides["disable_skills"] is True
    assert runs[0].post_task_probes == ("context_recall_135k",)
    assert runs[1].post_task_probes == ("context_recall_135k",)


def test_expand_vllm_mlx_qwen35_minimal_confirm_gate_promotes_minimal_surface():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35-minimal-confirm-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-qwen35-minimal-confirm-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-control"),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen35-overnight-135k-4096-minimal-surface",
        ),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen35-minimal-confirm-200k",
        ),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(
        run.fail_fast_probes == ("multi_turn", "tool_required", "json_object", "context_recall_32k")
        for run in runs
    )
    assert all(
        run.fail_fast_tasks == ("read_code_value", "state_tracking_log", "bash_sum_required", "agentic_sequence")
        for run in runs
    )
    assert all(
        run.tasks
        == (
            "read_code_value",
            "state_tracking_log",
            "bash_sum_required",
            "edit_code_constant",
            "fix_test_minimal",
            "agentic_sequence",
            "repo_config_repair",
        )
        for run in runs
    )
    assert runs[0].context_window == 135168
    assert runs[1].context_window == 135168
    assert runs[2].context_window == 200000
    assert runs[1].omp_overrides["disable_skills"] is True
    assert runs[2].omp_overrides["disable_skills"] is True
    assert runs[2].post_task_probes == ("context_recall_200k",)
    assert runs[2].omp_overrides["provider_name"] == "bench-vllm-mlx-qwen35-minimal-confirm-200k"
    assert runs[2].command[runs[2].command.index("--max-kv-size") + 1] == "200000"
    assert runs[2].command[runs[2].command.index("--timeout") + 1] == "2400"


def test_expand_gpt_oss_120b_smoke_uses_harmony_parser_and_32k_canaries():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "gpt-oss-120b-smoke")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["gpt-oss-120b-smoke"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-control"),
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-minimal-surface"),
        ("rapid-mlx", "gpt-oss-120b-mlx-4bit", "rapid-gpt-oss-120b-32k-turbo-paged"),
    ]
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 3600 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object", "context_recall_32k") for run in runs)
    assert all(run.fail_fast_tasks == ("read_code_value", "state_tracking_log", "edit_code_constant") for run in runs)
    assert all(
        run.tasks
        == (
            "read_code_value",
            "state_tracking_log",
            "bash_sum_required",
            "edit_code_constant",
            "fix_test_minimal",
            "agentic_sequence",
        )
        for run in runs
    )
    assert all(run.post_task_probes == ("tool_required", "json_object", "context_recall_32k") for run in runs)
    assert runs[0].command[runs[0].command.index("--tool-call-parser") + 1] == "gpt-oss"
    assert runs[0].command[runs[0].command.index("--reasoning-parser") + 1] == "gpt_oss"
    assert runs[0].command[runs[0].command.index("--max-kv-size") + 1] == "32768"
    assert runs[1].omp_overrides["disable_skills"] is True
    assert runs[2].command[runs[2].command.index("--tool-call-parser") + 1] == "gpt-oss"
    assert runs[2].command[runs[2].command.index("--reasoning-parser") + 1] == "gpt_oss"
    assert "hermes" not in runs[2].command
    assert "--no-thinking" not in runs[2].command
    assert "--kv-cache-turboquant" in runs[2].command


def test_expand_gpt_oss_120b_parser_compat_sweeps_tool_parser_variants_without_failfast():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "gpt-oss-120b-parser-compat")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["gpt-oss-120b-parser-compat"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-control"),
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-no-reasoning"),
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-harmony"),
        ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "vllm-gpt-oss-120b-32k-auto-parser"),
        ("rapid-mlx", "gpt-oss-120b-mlx-4bit", "rapid-gpt-oss-120b-32k-turbo-paged"),
        ("rapid-mlx", "gpt-oss-120b-mlx-4bit", "rapid-gpt-oss-120b-32k-harmony-turbo-paged"),
        ("rapid-mlx", "gpt-oss-120b-mlx-4bit", "rapid-gpt-oss-120b-32k-auto-parser-turbo-paged"),
    ]
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 3600 for run in runs)
    assert all(run.task_timeout_seconds == 600 for run in runs)
    assert all(run.fail_fast_probes == () for run in runs)
    assert all(run.tasks == () for run in runs)
    assert all(
        run.probes
        == (
            "chat_short",
            "multi_turn",
            "tool_shape",
            "tool_required",
            "tool_required_stream",
            "json_object",
            "context_recall_32k",
        )
        for run in runs
    )
    by_profile = {run.profile.name: run.command for run in runs}
    assert by_profile["vllm-gpt-oss-120b-32k-control"][
        by_profile["vllm-gpt-oss-120b-32k-control"].index("--tool-call-parser") + 1
    ] == "gpt-oss"
    assert "--reasoning-parser" not in by_profile["vllm-gpt-oss-120b-32k-no-reasoning"]
    assert by_profile["vllm-gpt-oss-120b-32k-harmony"][
        by_profile["vllm-gpt-oss-120b-32k-harmony"].index("--tool-call-parser") + 1
    ] == "harmony"
    assert by_profile["vllm-gpt-oss-120b-32k-auto-parser"][
        by_profile["vllm-gpt-oss-120b-32k-auto-parser"].index("--tool-call-parser") + 1
    ] == "auto"
    assert by_profile["rapid-gpt-oss-120b-32k-harmony-turbo-paged"][
        by_profile["rapid-gpt-oss-120b-32k-harmony-turbo-paged"].index("--tool-call-parser") + 1
    ] == "harmony"
    assert by_profile["rapid-gpt-oss-120b-32k-auto-parser-turbo-paged"][
        by_profile["rapid-gpt-oss-120b-32k-auto-parser-turbo-paged"].index("--tool-call-parser") + 1
    ] == "auto"
    assert all("hermes" not in command for command in by_profile.values())


def test_expand_mlx_overnight_breadth_covers_vllm_swiftlm_omlx_and_bonus_tasks():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-overnight-breadth")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-200k-4096-frontier"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-control"),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen35-overnight-135k-4096-minimal-surface",
        ),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-200k-4096-frontier"),
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-prefill-4096-ctx-32k"),
        ("swiftlm", "qwen3.6-27b-mlx-4bit", "swiftlm-b644-qwen27-135k-gpu-auto"),
        (
            "swiftlm",
            "qwen3.6-35b-a3b-mlx-4bit",
            "swiftlm-b644-qwen35-a3b-135k-stream-experts-turbo-kv",
        ),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-overnight-135k-ssd-cache"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-overnight-200k-ssd-cache"),
    ]
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object", "tool_required_32k", "json_object_32k", "context_recall_32k") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    assert all(run.bonus_tasks == ("snake_game",) for run in runs)
    assert all(run.bonus_min_score == 0.9 for run in runs)
    assert all("repo_config_repair" in run.tasks for run in runs)
    assert "deep_config_repair_96k" not in runs[0].tasks
    assert "multi_turn" in runs[0].probes
    assert runs[3].omp_overrides["disable_skills"] is True
    assert runs[5].context_window == 32768
    assert "--tool-call-parser" in runs[5].command
    assert runs[7].env_overrides == {"SWIFTLM_TOP_K": "4"}
    assert "--stream-experts" in runs[7].command
    assert "--turbo-kv" in runs[7].command
    assert runs[9].command[runs[9].command.index("--base-path") + 1] == ".cache/engines/omlx-qwen35-overnight-200k"


def test_expand_mlx_data_stack_covers_winners_cache_repeats_and_research_gaps():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-data-stack")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-135k-4096-control"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-200k-4096-frontier"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-200k-4096-frontier"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-frontier-200k-4096-control"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-frontier-200k-4096-minimal-surface"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-prod-135k-4096-repeat-a"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-prod-135k-4096-minimal-surface"),
        ("rapid-mlx", "qwen3.5-9b", "rapid-0610-turboquant-paged-shared-cache"),
        ("swiftlm", "qwen3.6-27b-mlx-4bit", "swiftlm-b644-qwen27-135k-gpu-auto"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-135k-ssd-cache-cold"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-135k-ssd-cache-warm"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-200k-ssd-cache-cold"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-200k-ssd-cache-warm"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-ssd-cache-ctx-32k"),
    ]
    assert len(runs) == 14
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(
        run.fail_fast_tasks == ("read_value", "bash_sum_required", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    assert all(run.bonus_tasks == ("snake_game",) for run in runs)
    assert all(run.bonus_min_score == 0.9 for run in runs)
    assert all("repo_config_repair" in run.tasks for run in runs)
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["omlx-qwen35-data-135k-ssd-cache-cold"].context_window == 135168
    assert by_profile["omlx-qwen35-data-135k-ssd-cache-warm"].context_window == 135168
    assert by_profile["omlx-qwen35-data-200k-ssd-cache-cold"].context_window == 200000
    assert by_profile["omlx-qwen35-data-200k-ssd-cache-warm"].context_window == 200000
    assert (
        by_profile["omlx-qwen35-data-135k-ssd-cache-cold"].command[
            by_profile["omlx-qwen35-data-135k-ssd-cache-cold"].command.index("--base-path") + 1
        ]
        == ".cache/engines/omlx-qwen35-data-135k-ssd-cache"
    )
    assert (
        by_profile["omlx-qwen35-data-135k-ssd-cache-warm"].command[
            by_profile["omlx-qwen35-data-135k-ssd-cache-warm"].command.index("--base-path") + 1
        ]
        == ".cache/engines/omlx-qwen35-data-135k-ssd-cache"
    )
    assert "--use-paged-cache" in by_profile["rapid-0610-turboquant-paged-shared-cache"].command


def test_expand_mlx_overnight_production_stack_targets_qwen_candidates_only():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-overnight-production-stack")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["mlx-overnight-production-stack"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overnight-135k-4096-control"),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen35-overnight-135k-4096-minimal-surface",
        ),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-frontier-200k-4096-control"),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen35-frontier-200k-4096-minimal-surface",
        ),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-omp147-read-off-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-repair-200k-advertise-135k"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen27-overnight-135k-4096-control"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-decision-flash-q8kv-ctx-135k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-decision-flash-q8kv-ctx-200k"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-135k-ssd-cache-cold"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-135k-ssd-cache-warm"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-200k-ssd-cache-cold"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-data-200k-ssd-cache-warm"),
        ("swiftlm", "qwen3.6-35b-a3b-mlx-4bit", "swiftlm-b644-qwen35-a3b-135k-stream-experts"),
        ("swiftlm", "qwen3.6-35b-a3b-mlx-4bit", "swiftlm-b644-qwen35-a3b-135k-stream-experts-turbo-kv"),
    ]
    assert len(runs) == 15
    assert {run.engine.name for run in runs} == {"vllm-mlx", "llama.cpp", "omlx", "swiftlm"}
    assert {run.model.name for run in runs} == {"qwen3.6-27b-mlx-4bit", "qwen3.6-35b-a3b-mlx-4bit"}
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(
        run.fail_fast_tasks == ("read_value", "bash_sum_required", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    assert all(run.bonus_tasks == ("snake_game",) for run in runs)
    assert all(run.bonus_min_score == 0.9 for run in runs)
    assert all("throughput_short" in run.probes for run in runs)
    assert all("gemma" not in run.model.name for run in runs)
    assert all(run.engine.name != "rapid-mlx" for run in runs)

    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-omp147-read-off-200k"].omp_overrides["provider_context_window"] == 135168
    assert by_profile["vllm-qwen35-omp147-read-off-200k"].omp_overrides["settings"] == {
        "read.summarize.enabled": False
    }
    assert by_profile["vllm-qwen35-repair-200k-advertise-135k"].omp_overrides["provider_context_window"] == 135168
    assert by_profile["vllm-qwen35-frontier-200k-4096-minimal-surface"].omp_overrides["disable_skills"] is True
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].context_window == 200000
    assert by_profile["omlx-qwen35-data-135k-ssd-cache-cold"].context_window == 135168
    assert by_profile["omlx-qwen35-data-135k-ssd-cache-warm"].context_window == 135168
    assert by_profile["omlx-qwen35-data-200k-ssd-cache-cold"].context_window == 200000
    assert by_profile["omlx-qwen35-data-200k-ssd-cache-warm"].context_window == 200000
    assert (
        by_profile["omlx-qwen35-data-200k-ssd-cache-cold"].command[
            by_profile["omlx-qwen35-data-200k-ssd-cache-cold"].command.index("--base-path") + 1
        ]
        == ".cache/engines/omlx-qwen35-data-200k-ssd-cache"
    )
    assert (
        by_profile["omlx-qwen35-data-200k-ssd-cache-warm"].command[
            by_profile["omlx-qwen35-data-200k-ssd-cache-warm"].command.index("--base-path") + 1
        ]
        == ".cache/engines/omlx-qwen35-data-200k-ssd-cache"
    )
    assert by_profile["swiftlm-b644-qwen35-a3b-135k-stream-experts"].env_overrides == {"SWIFTLM_TOP_K": "4"}
    assert "--turbo-kv" in by_profile["swiftlm-b644-qwen35-a3b-135k-stream-experts-turbo-kv"].command


def test_expand_qwen35_llamacpp_compare_matches_vllm_and_llama_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "qwen35-llamacpp-compare")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["qwen35-llamacpp-compare"].run_order == "profile"
    assert names == [
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-flash-q8kv-ctx-135k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-flash-q8kv-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-llamacpp-compare-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-llamacpp-compare-200k"),
    ]
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.task_timeout_seconds == 1200 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json") for run in runs)
    assert all(
        run.tasks == ("read_value", "bash_sum_required", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-llamacpp-compare-135k"].context_window == 135168
    assert by_profile["vllm-qwen35-llamacpp-compare-200k"].context_window == 200000
    assert by_profile["llama-qwen35-flash-q8kv-ctx-135k"].context_window == 135168
    assert by_profile["llama-qwen35-flash-q8kv-ctx-200k"].context_window == 200000
    assert by_profile["vllm-qwen35-llamacpp-compare-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["vllm-qwen35-llamacpp-compare-200k"].post_task_probes == ("context_recall_200k",)
    assert by_profile["llama-qwen35-flash-q8kv-ctx-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["llama-qwen35-flash-q8kv-ctx-200k"].post_task_probes == ("context_recall_200k",)
    llama_command = by_profile["llama-qwen35-flash-q8kv-ctx-200k"].command
    assert "--flash-attn" in llama_command
    assert llama_command[llama_command.index("--flash-attn") + 1] == "on"
    assert llama_command[llama_command.index("--reasoning") + 1] == "off"
    assert llama_command[llama_command.index("--ctx-size") + 1] == "200000"
    assert llama_command[llama_command.index("--cache-type-k") + 1] == "q8_0"
    assert any(item.endswith("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf") for item in llama_command)


def test_expand_qwen35_production_decision_gate_matches_tasks_across_vllm_and_llama():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "qwen35-production-decision-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["qwen35-production-decision-gate"].run_order == "profile"
    assert names == [
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-decision-flash-q8kv-ctx-135k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-decision-flash-q8kv-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-decision-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-decision-200k"),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    assert all(
        run.tasks
        == (
            "read_value",
            "read_json_value",
            "bash_sum_required",
            "bash_filter_count",
            "edit_file",
            "edit_json",
            "fix_test_minimal",
            "fix_test",
            "repo_config_repair",
        )
        for run in runs
    )
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-135k"].context_window == 135168
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].context_window == 200000
    assert by_profile["vllm-qwen35-decision-135k"].context_window == 135168
    assert by_profile["vllm-qwen35-decision-200k"].context_window == 200000
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].post_task_probes == ("context_recall_200k",)
    assert by_profile["vllm-qwen35-decision-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["vllm-qwen35-decision-200k"].post_task_probes == ("context_recall_200k",)
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].omp_overrides[
        "provider_name"
    ] == "bench-llamacpp-qwen35-decision-200k"
    assert by_profile["vllm-qwen35-decision-200k"].omp_overrides[
        "provider_name"
    ] == "bench-vllm-mlx-qwen35-decision-200k"
    assert by_profile["vllm-qwen35-decision-200k"].command[
        by_profile["vllm-qwen35-decision-200k"].command.index("--max-kv-size") + 1
    ] == "200000"
    assert by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].command[
        by_profile["llama-qwen35-decision-flash-q8kv-ctx-200k"].command.index("--ctx-size") + 1
    ] == "200000"


def test_expand_qwen35_head_to_head_gate_pins_clean_llama_against_frontier_vllm():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "qwen35-head-to-head-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["qwen35-head-to-head-gate"].run_order == "profile"
    assert names == [
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-h2h-flash-q8kv-ctx-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-h2h-ctx-200k"),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    assert all(
        run.tasks
        == (
            "read_value",
            "read_json_value",
            "bash_sum_required",
            "bash_filter_count",
            "edit_file",
            "edit_json",
            "fix_test_minimal",
            "fix_test",
            "repo_config_repair",
        )
        for run in runs
    )
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].context_window == 135168
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].context_window == 200000
    assert by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].post_task_probes == ("context_recall_200k",)
    assert by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].omp_overrides[
        "provider_name"
    ] == "bench-llamacpp-qwen35-h2h-135k"
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].omp_overrides[
        "provider_name"
    ] == "bench-vllm-mlx-qwen35-h2h-200k"
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].command[
        by_profile["vllm-qwen35-h2h-ctx-200k"].command.index("--max-kv-size") + 1
    ] == "200000"
    assert by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].command[
        by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].command.index("--ctx-size") + 1
    ] == "135168"


def test_expand_vllm_mlx_tool_compliance_gate_skips_long_context_recall():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-tool-compliance-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-tool-compliance-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-135k-control"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-200k-frontier"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-200k-8192"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-200k-advertise-135k"),
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(
        run.fail_fast_tasks == ("bash_sum_required", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    assert all(
        run.tasks
        == (
            "bash_sum_required",
            "bash_filter_count",
            "grep_symbol",
            "edit_file",
            "edit_json",
            "fix_test_minimal",
        )
        for run in runs
    )
    assert all(run.post_task_probes == () for run in runs)
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-tool-135k-control"].context_window == 135168
    assert by_profile["vllm-qwen35-tool-200k-frontier"].context_window == 200000
    assert by_profile["vllm-qwen35-tool-200k-8192"].context_window == 200000
    assert by_profile["vllm-qwen35-tool-200k-advertise-135k"].context_window == 200000
    assert by_profile["vllm-qwen35-tool-200k-8192"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-qwen35-tool-200k-advertise-135k"].omp_overrides[
        "provider_context_window"
    ] == 135168
    assert by_profile["vllm-qwen35-tool-135k-control"].command[
        by_profile["vllm-qwen35-tool-135k-control"].command.index("--max-kv-size") + 1
    ] == "135168"
    assert by_profile["vllm-qwen35-tool-200k-frontier"].command[
        by_profile["vllm-qwen35-tool-200k-frontier"].command.index("--max-kv-size") + 1
    ] == "200000"
    assert by_profile["vllm-qwen35-tool-200k-8192"].command[
        by_profile["vllm-qwen35-tool-200k-8192"].command.index("--max-kv-size") + 1
    ] == "200000"


def test_expand_vllm_mlx_qwen35_overclock_gate_compares_server_scaling_knobs():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35-overclock-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-qwen35-overclock-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-control-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-prefill-8192"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-prefill-16384"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-gpu98-prefill8192"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-cache50-prefill8192"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-paged-prefill8192"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-overclock-simple-prefill8192"),
    ]
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object", "context_recall_200k") for run in runs)
    assert all(run.fail_fast_tasks == ("bash_sum_required", "edit_json") for run in runs)
    assert all(
        run.probes
        == (
            "chat_short",
            "throughput_short",
            "tool_required",
            "json_object",
            "context_recall_200k",
        )
        for run in runs
    )
    assert all(run.post_task_probes == () for run in runs)
    assert all(run.context_window == 200000 for run in runs)
    assert all(run.omp_overrides["provider_context_window"] == 135168 for run in runs)
    assert all(run.omp_overrides["provider_max_tokens"] == 4096 for run in runs)

    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-overclock-control-200k"].command[
        by_profile["vllm-qwen35-overclock-control-200k"].command.index("--prefill-step-size") + 1
    ] == "4096"
    assert by_profile["vllm-qwen35-overclock-prefill-8192"].command[
        by_profile["vllm-qwen35-overclock-prefill-8192"].command.index("--prefill-step-size") + 1
    ] == "8192"
    assert by_profile["vllm-qwen35-overclock-prefill-16384"].command[
        by_profile["vllm-qwen35-overclock-prefill-16384"].command.index("--prefill-step-size") + 1
    ] == "16384"
    assert by_profile["vllm-qwen35-overclock-gpu98-prefill8192"].command[
        by_profile["vllm-qwen35-overclock-gpu98-prefill8192"].command.index("--gpu-memory-utilization") + 1
    ] == "0.98"
    assert by_profile["vllm-qwen35-overclock-cache50-prefill8192"].command[
        by_profile["vllm-qwen35-overclock-cache50-prefill8192"].command.index("--cache-memory-percent") + 1
    ] == "0.50"
    assert "--use-paged-cache" in by_profile["vllm-qwen35-overclock-paged-prefill8192"].command
    assert "--continuous-batching" not in by_profile["vllm-qwen35-overclock-simple-prefill8192"].command


def test_expand_qwen35_production_triad_gate_adds_rapid_35b_canary_to_current_contenders():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "qwen35-production-triad-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["qwen35-production-triad-gate"].run_order == "profile"
    assert names == [
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-h2h-flash-q8kv-ctx-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-h2h-ctx-200k"),
        ("rapid-mlx", "qwen3.6-35b-a3b-mlx-4bit", "rapid-qwen35-triad-turbo-paged-ctx-32k"),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    assert all("repo_config_repair" in run.tasks for run in runs)
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["llama-qwen35-h2h-flash-q8kv-ctx-135k"].post_task_probes == ("context_recall_135k",)
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].post_task_probes == ("context_recall_200k",)
    rapid = by_profile["rapid-qwen35-triad-turbo-paged-ctx-32k"]
    assert rapid.context_window == 32768
    assert "tool_required_stream" in rapid.probes
    assert rapid.post_task_probes == ("tool_required_stream", "context_recall_32k")
    assert rapid.omp_overrides["provider_name"] == "bench-rapid-mlx-qwen35-triad-32k"
    assert rapid.omp_overrides["disable_skills"] is True
    assert rapid.omp_overrides["tools"] == ("read", "bash", "edit", "grep", "find")
    assert "--kv-cache-turboquant" in rapid.command
    assert "--use-paged-cache" in rapid.command


def test_expand_vllm_mlx_qwen35_repair_loop_gate_targets_repo_repair_failure():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-qwen35-repair-loop-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["vllm-mlx-qwen35-repair-loop-gate"].run_order == "profile"
    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-decision-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-h2h-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-repair-200k-repo-first"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-repair-200k-advertise-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-repair-200k-qwen3-coder-parser"),
    ]
    assert all(run.request_timeout_seconds == 3000 for run in runs)
    assert all(run.task_timeout_seconds == 1200 for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_json") for run in runs)
    assert all(
        run.tasks
        == (
            "read_value",
            "edit_json",
            "fix_test",
            "repo_config_repair",
        )
        for run in (runs[0], runs[1], runs[3], runs[4])
    )
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-decision-135k"].context_window == 135168
    assert by_profile["vllm-qwen35-h2h-ctx-200k"].context_window == 200000
    assert by_profile["vllm-qwen35-repair-200k-repo-first"].tasks == ("repo_config_repair",)
    assert by_profile["vllm-qwen35-repair-200k-advertise-135k"].omp_overrides[
        "provider_context_window"
    ] == 135168
    qwen3_coder = by_profile["vllm-qwen35-repair-200k-qwen3-coder-parser"]
    assert qwen3_coder.command[qwen3_coder.command.index("--tool-call-parser") + 1] == "qwen3_coder"


def test_expand_qwen35_llamacpp_repair_runs_llama_profiles_only():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "qwen35-llamacpp-repair")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-flash-q8kv-ctx-135k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-flash-q8kv-ctx-200k"),
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json") for run in runs)
    assert all(run.tasks == ("read_value", "bash_sum_required", "bash_filter_count", "edit_json") for run in runs)


def test_expand_vllm_mlx_spec_risk_uses_qwen35b_with_speculative_controls():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-spec-risk")
    mode = experiments.run_modes["vllm-mlx-spec-risk"]

    assert len(runs) == 4
    assert {run.engine.name for run in runs} == {"vllm-mlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert [run.profile.name for run in runs] == [
        "vllm-qwen-prefill-4096-ctx-135k",
        "vllm-qwen-prefill-4096-ctx-135k-mtp",
        "vllm-qwen-prefill-4096-ctx-135k-simple",
        "vllm-qwen-specprefill-4b-ctx-135k",
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert mode.fail_fast_probes == ("tool_required", "json_object")
    assert mode.fail_fast_tasks == ("read_value", "edit_file")
    assert "context_recall_32k" in runs[0].probes
    assert "context_recall_135k" in runs[0].probes
    assert "context_recall_200k" not in runs[0].probes
    assert runs[0].tasks == ("read_value", "bash_filter_count", "edit_file", "fix_test_minimal")


def test_expand_mlx_overnight_stack_uses_curated_large_engine_model_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-overnight-stack")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k"),
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-prefill-4096-ctx-135k"),
        ("swiftlm", "qwen3.6-27b-mlx-4bit", "swiftlm-qwen-gpu-auto-ctx-135k"),
        ("swiftlm", "qwen3.6-27b-mlx-4bit", "swiftlm-qwen-gpu-auto-turbo-kv-ctx-200k"),
        ("swiftlm", "qwen3.6-35b-a3b-mlx-4bit", "swiftlm-qwen-a3b-stream-experts-ctx-135k"),
        ("swiftlm", "gemma-4-31b-it-q4-k-m", "swiftlm-gemma-gpu-auto-turbo-kv-ctx-135k"),
    ]
    assert {run.model.context_window for run in runs} == {135168, 200000}
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value",) for run in runs)
    assert "context_recall_32k" in runs[0].probes
    assert "context_recall_135k" in runs[0].probes
    assert "context_recall_200k" not in runs[0].probes
    assert "context_recall_200k" in runs[1].probes
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "bash_filter_count",
        "grep_multi_symbol",
        "edit_file",
        "edit_json",
        "run_passing_test",
        "fix_test_minimal",
        "fix_test",
    )


def test_expand_mlx_decision_stack_uses_viable_large_engine_model_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-decision-stack")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k"),
        ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k-mtp"),
        ("swiftlm", "qwen3.6-27b-mlx-4bit", "swiftlm-qwen-gpu-auto-ctx-135k"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen-a3b-ssd-cache-ctx-135k"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen-a3b-ssd-cache-ctx-200k"),
    ]
    assert {run.model.context_window for run in runs} == {135168, 200000}
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_file", "fix_test_minimal") for run in runs)
    assert "context_recall_32k" in runs[0].probes
    assert "context_recall_135k" in runs[0].probes
    assert "context_recall_200k" not in runs[0].probes
    assert "context_recall_200k" in runs[1].probes
    assert "context_recall_200k" in runs[3].probes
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
        "fix_test",
    )


def test_expand_vllm_mlx_200k_repair_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-200k-repair")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k-reasoning"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k-stream-8"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k-tool-first"),
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_file", "fix_test_minimal") for run in runs)
    assert "context_recall_200k" in runs[0].probes
    assert "context_recall_200k" not in runs[3].probes
    assert "--reasoning-parser" in runs[1].command
    assert runs[1].command[runs[1].command.index("--reasoning-parser") + 1] == "qwen3"
    assert runs[2].command[runs[2].command.index("--stream-interval") + 1] == "8"


def test_expand_vllm_mlx_200k_ordering_gate_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-200k-ordering-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-prefill-4096-ctx-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen-a3b-prefill-4096-ctx-200k-tool-first"),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen-a3b-prefill-4096-ctx-200k-tool-first-then-recall",
        ),
        (
            "vllm-mlx",
            "qwen3.6-35b-a3b-mlx-4bit",
            "vllm-qwen-a3b-prefill-4096-ctx-200k-recall-first-tool-smoke",
        ),
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.context_window in {135168, 200000} for run in runs)
    assert "context_recall_200k" not in runs[1].probes
    assert "context_recall_200k" not in runs[2].probes
    assert runs[2].post_task_probes == ("context_recall_200k",)
    assert "context_recall_200k" in runs[3].probes
    assert runs[3].post_task_probes == ()
    assert runs[3].tasks == (
        "read_value",
        "read_json_value",
        "bash_fact",
        "edit_file",
        "fix_test_minimal",
    )


def test_expand_vllm_mlx_omp_config_gate_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-omp-config-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "vllm-omp-baseline-low-4096-200k",
        "vllm-omp-minimal-thinking-4096-200k",
        "vllm-omp-no-thinking-4096-200k",
        "vllm-omp-low-2048-200k",
        "vllm-omp-low-8192-200k",
        "vllm-omp-low-4096-advertise-135k",
        "vllm-omp-low-4096-minimal-tools",
        "vllm-omp-low-4096-no-skills-rules",
        "vllm-omp-low-4096-unique-provider",
    ]
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert all(run.context_window == 200000 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_json") for run in runs)
    assert all("tool_required_135k" in run.probes for run in runs)
    assert all("json_object_135k" in run.probes for run in runs)
    assert by_profile["vllm-omp-no-thinking-4096-200k"].omp_overrides["thinking"] is None
    assert by_profile["vllm-omp-minimal-thinking-4096-200k"].omp_overrides["thinking"] == "minimal"
    assert by_profile["vllm-omp-low-2048-200k"].omp_overrides["provider_max_tokens"] == 2048
    assert by_profile["vllm-omp-low-8192-200k"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-omp-low-4096-advertise-135k"].omp_overrides["provider_context_window"] == 135168
    assert by_profile["vllm-omp-low-4096-minimal-tools"].omp_overrides["tools"] == (
        "read",
        "bash",
        "edit",
        "grep",
        "find",
    )
    assert by_profile["vllm-omp-low-4096-no-skills-rules"].omp_overrides["disable_skills"] is True
    assert by_profile["vllm-omp-low-4096-no-skills-rules"].omp_overrides["disable_rules"] is True
    assert by_profile["vllm-omp-low-4096-no-skills-rules"].omp_overrides["disable_extensions"] is True
    assert by_profile["vllm-omp-low-4096-unique-provider"].omp_overrides["provider_name"] == (
        "bench-vllm-mlx-omp-unique-provider"
    )
    assert by_profile["vllm-omp-low-4096-minimal-tools"].post_task_probes == ("context_recall_200k",)


def test_expand_vllm_mlx_omp_confirm_gate_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-omp-confirm-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "vllm-omp-baseline-low-4096-200k",
        "vllm-omp-low-8192-200k-recall",
        "vllm-omp-low-8192-unique-provider",
        "vllm-omp-low-8192-minimal-tools",
        "vllm-omp-low-4096-unique-provider-recall",
    ]
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert all(run.context_window == 200000 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_json") for run in runs)
    assert all(run.post_task_probes == ("context_recall_200k",) for run in runs)
    assert all(
        run.tasks
        == (
            "read_value",
            "bash_sum_required",
            "bash_filter_count",
            "edit_json",
            "fix_test_minimal",
        )
        for run in runs
    )
    assert all("tool_required_135k" in run.probes for run in runs)
    assert all("json_object_135k" in run.probes for run in runs)
    assert by_profile["vllm-omp-baseline-low-4096-200k"].omp_overrides["provider_max_tokens"] == 4096
    assert by_profile["vllm-omp-low-8192-200k-recall"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-omp-low-8192-unique-provider"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-omp-low-8192-unique-provider"].omp_overrides["provider_name"] == (
        "bench-vllm-mlx-omp-8192-unique-provider"
    )
    assert by_profile["vllm-omp-low-8192-minimal-tools"].omp_overrides["tools"] == (
        "read",
        "bash",
        "edit",
        "grep",
        "find",
    )
    assert by_profile["vllm-omp-low-4096-unique-provider-recall"].omp_overrides["provider_name"] == (
        "bench-vllm-mlx-omp-4096-unique-provider"
    )


def test_expand_vllm_mlx_omp_repeatability_gate_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-mlx-omp-repeatability-gate")
    by_profile = {run.profile.name: run for run in runs}

    assert list(by_profile) == [
        "vllm-omp-baseline-low-4096-200k-repeat-a",
        "vllm-omp-low-8192-unique-provider-repeat-a",
        "vllm-omp-baseline-low-4096-200k-repeat-b",
        "vllm-omp-low-8192-unique-provider-repeat-b",
    ]
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert all(run.context_window == 200000 for run in runs)
    assert len({run.cache_namespace for run in runs}) == len(runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_json") for run in runs)
    assert all(run.post_task_probes == ("context_recall_200k",) for run in runs)
    assert all(
        run.tasks
        == (
            "read_value",
            "bash_sum_required",
            "edit_json",
            "fix_test_minimal",
        )
        for run in runs
    )
    assert all("tool_required_135k" in run.probes for run in runs)
    assert all("json_object_135k" in run.probes for run in runs)
    assert by_profile["vllm-omp-baseline-low-4096-200k-repeat-a"].omp_overrides["provider_max_tokens"] == 4096
    assert by_profile["vllm-omp-baseline-low-4096-200k-repeat-b"].omp_overrides["provider_max_tokens"] == 4096
    assert by_profile["vllm-omp-low-8192-unique-provider-repeat-a"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-omp-low-8192-unique-provider-repeat-b"].omp_overrides["provider_max_tokens"] == 8192
    assert by_profile["vllm-omp-low-8192-unique-provider-repeat-a"].omp_overrides["provider_name"] == (
        "bench-vllm-mlx-omp-8192-unique-provider-repeat-a"
    )
    assert by_profile["vllm-omp-low-8192-unique-provider-repeat-b"].omp_overrides["provider_name"] == (
        "bench-vllm-mlx-omp-8192-unique-provider-repeat-b"
    )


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


def test_expand_swiftlm_9b_smoke_uses_promoted_profile_only():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-9b-smoke")

    assert len(runs) == 1
    assert {run.engine.name for run in runs} == {"swiftlm"}
    assert {run.model.name for run in runs} == {"qwen3.5-9b"}
    assert [run.profile.name for run in runs] == ["swiftlm-thinking-gpu-layers-auto"]
    assert runs[0].task_timeout_seconds == 600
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


def test_expand_swiftlm_9b_tool_smoke_compares_non_thinking_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-9b-tool-smoke")

    assert len(runs) == 4
    assert {run.engine.name for run in runs} == {"swiftlm"}
    assert {run.model.name for run in runs} == {"qwen3.5-9b"}
    assert [run.profile.name for run in runs] == [
        "swiftlm-baseline",
        "swiftlm-gpu-layers-auto",
        "swiftlm-prefill-1024",
        "swiftlm-turbo-kv",
    ]
    assert runs[0].task_timeout_seconds == 300
    assert runs[0].tasks == (
        "read_value",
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
        "json_object",
    )
    assert all("--thinking" not in run.command for run in runs)


def test_expand_swiftlm_large_gate_uses_provisional_non_thinking_qwen27b_candidate():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-large-gate")
    mode = experiments.run_modes["swiftlm-large-gate"]

    assert len(runs) == 1
    assert {run.engine.name for run in runs} == {"swiftlm"}
    assert {run.model.name for run in runs} == {"qwen3.6-27b-mlx-4bit"}
    assert [run.profile.name for run in runs] == ["swiftlm-gpu-layers-auto"]
    assert mode.fail_fast_probes == ("tool_required", "json_object")
    assert mode.fail_fast_tasks == ("read_value",)
    assert runs[0].tasks == ("read_value", "bash_filter_count", "edit_file", "fix_test_minimal")
    assert runs[0].probes == (
        "chat_short",
        "chat_stream",
        "throughput_short",
        "tool_shape",
        "tool_required",
        "json_object",
    )
    assert "--thinking" not in runs[0].command


def test_expand_swiftlm_b644_risk_covers_template_and_large_controls():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-b644-risk")
    names = [(run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("qwen3.5-9b", "swiftlm-b644-qwen9b-template-gpu-auto"),
        ("qwen3.5-9b", "swiftlm-b644-qwen9b-thinking-template-gpu-auto"),
        ("qwen3.6-27b-mlx-4bit", "swiftlm-b644-qwen27-135k-gpu-auto"),
        ("qwen3.6-35b-a3b-mlx-4bit", "swiftlm-b644-qwen35-a3b-135k-stream-experts"),
        ("qwen3.6-35b-a3b-mlx-4bit", "swiftlm-b644-qwen35-a3b-135k-stream-experts-turbo-kv"),
    ]
    assert all(run.engine.name == "swiftlm" for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "edit_json") for run in runs)
    assert all("multi_turn" in run.probes for run in runs)
    assert all("context_recall_32k" in run.probes for run in runs)
    assert runs[0].context_window == 32768
    assert runs[1].command.count("--thinking") == 1
    assert runs[2].post_task_probes == ("context_recall_135k",)
    assert "--stream-experts" in runs[3].command
    assert "--turbo-kv" not in runs[3].command
    assert "--turbo-kv" in runs[4].command


def test_expand_omlx_smoke_uses_cache_profiles_and_repo_basename_model_id():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "omlx-smoke")

    assert len(runs) == 3
    assert {run.engine.name for run in runs} == {"omlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-27b-mlx-4bit"}
    assert {run.model.context_window for run in runs} == {32768}
    assert {run.served_model for run in runs} == {"Qwen3.6-27B-4bit"}
    assert [run.profile.name for run in runs] == ["omlx-no-cache", "omlx-ssd-cache", "omlx-hot-cache-20gb"]
    assert "--no-cache" in runs[0].command
    assert "--paged-ssd-cache-dir" in runs[1].command
    assert runs[2].command[runs[2].command.index("--hot-cache-max-size") + 1] == "20GB"
    assert runs[0].fail_fast_probes == ("tool_required", "json_object")
    assert runs[0].fail_fast_tasks == ("read_value",)
    assert runs[0].tasks == (
        "read_value",
        "read_json_value",
        "bash_filter_count",
        "edit_file",
        "fix_test_minimal",
    )


def test_expand_omlx_large_gate_targets_qwen_a3b_context_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "omlx-large-gate")

    assert len(runs) == 2
    assert {run.engine.name for run in runs} == {"omlx"}
    assert {run.model.name for run in runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
    assert {run.served_model for run in runs} == {"Qwen3.6-35B-A3B-4bit"}
    assert [run.profile.name for run in runs] == [
        "omlx-qwen-a3b-ssd-cache-ctx-135k",
        "omlx-qwen-a3b-ssd-cache-ctx-200k",
    ]
    assert [run.context_window for run in runs] == [135168, 200000]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.task_timeout_seconds == 360 for run in runs)
    assert runs[0].fail_fast_tasks == ("read_value", "edit_file")
    assert "context_recall_135k" in runs[0].probes
    assert "context_recall_200k" not in runs[0].probes
    assert "context_recall_200k" in runs[1].probes
    assert runs[0].tasks == ("read_value", "bash_filter_count", "edit_file", "fix_test_minimal")
    assert runs[0].command[runs[0].command.index("--hot-cache-max-size") + 1] == "8GB"
    assert runs[1].command[runs[1].command.index("--hot-cache-max-size") + 1] == "8GB"
    assert runs[1].command[runs[1].command.index("--initial-cache-blocks") + 1] == "512"


def test_expand_omlx_cache_lifecycle_gate_runs_single_200k_stress_profile():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "omlx-cache-lifecycle-gate")

    assert len(runs) == 1
    run = runs[0]
    assert run.engine.name == "omlx"
    assert run.model.name == "qwen3.6-35b-a3b-mlx-4bit"
    assert run.profile.name == "omlx-qwen35-cache-lifecycle-200k-ssd-cache"
    assert run.context_window == 200000
    assert run.request_timeout_seconds == 2400
    assert run.task_timeout_seconds == 900
    assert run.fail_fast_probes == ("tool_required", "json_object", "context_recall_200k")
    assert run.fail_fast_tasks == ("read_value", "edit_json")
    assert run.probes == (
        "chat_short",
        "throughput_short",
        "tool_required",
        "multi_turn",
        "json_object",
        "context_recall_200k",
    )
    assert run.tasks == ("read_value", "bash_filter_count", "edit_json", "repo_config_repair")
    assert run.post_task_probes == ("context_lifecycle_200k",)
    assert run.omp_overrides["provider_name"] == "bench-omlx-qwen35-cache-lifecycle-200k"
    assert run.command[run.command.index("--base-path") + 1] == (
        ".cache/engines/omlx-qwen35-cache-lifecycle-200k-ssd-cache"
    )
    assert run.command[run.command.index("--hot-cache-max-size") + 1] == "8GB"
    assert run.command[run.command.index("--initial-cache-blocks") + 1] == "512"


def test_expand_mlx_long_agentic_gate_targets_top_200k_contenders():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-long-agentic-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-long-agentic-200k-control"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-long-agentic-200k-read-summary"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-long-agentic-200k-ssd-cache"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-long-agentic-200k-q8kv"),
    ]
    assert experiments.run_modes["mlx-long-agentic-gate"].run_order == "profile"
    assert all(run.context_window == 200000 for run in runs)
    assert all(run.request_timeout_seconds == 3600 for run in runs)
    assert all(run.task_timeout_seconds == 3600 for run in runs)
    assert all(
        run.fail_fast_probes == ("multi_turn", "tool_required", "json_object", "context_recall_200k")
        for run in runs
    )
    assert all(
        run.fail_fast_tasks
        == (
            "read_code_value",
            "read_code_body_value",
            "edit_code_constant",
            "repo_config_repair",
            "deep_config_repair_96k",
        )
        for run in runs
    )
    assert all(
        run.tasks
        == (
            "read_code_value",
            "read_code_body_value",
            "edit_code_constant",
            "grep_multi_symbol",
            "bash_filter_count",
            "repo_config_repair",
            "deep_config_repair_96k",
            "deep_config_repair_160k",
        )
        for run in runs
    )
    assert all(run.post_task_probes == ("context_lifecycle_200k",) for run in runs)
    assert all(run.bonus_tasks == ("snake_game",) for run in runs)
    assert all(run.bonus_min_score == 0.9 for run in runs)

    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-long-agentic-200k-control"].omp_overrides["settings"] == {
        "read.summarize.enabled": False
    }
    assert by_profile["vllm-qwen35-long-agentic-200k-read-summary"].omp_overrides["settings"] == {
        "read.summarize.enabled": True
    }
    assert by_profile["omlx-qwen35-long-agentic-200k-ssd-cache"].omp_overrides["settings"] == {
        "read.summarize.enabled": True
    }
    assert by_profile["llama-qwen35-long-agentic-200k-q8kv"].omp_overrides["settings"] == {
        "read.summarize.enabled": True
    }
    assert by_profile["vllm-qwen35-long-agentic-200k-control"].command[
        by_profile["vllm-qwen35-long-agentic-200k-control"].command.index("--max-kv-size") + 1
    ] == "200000"
    assert by_profile["omlx-qwen35-long-agentic-200k-ssd-cache"].command[
        by_profile["omlx-qwen35-long-agentic-200k-ssd-cache"].command.index("--base-path") + 1
    ] == ".cache/engines/omlx-qwen35-long-agentic-200k-ssd-cache"
    assert by_profile["llama-qwen35-long-agentic-200k-q8kv"].command[
        by_profile["llama-qwen35-long-agentic-200k-q8kv"].command.index("--ctx-size") + 1
    ] == "200000"


def test_expand_mlx_gemma_revival_gate_focuses_swiftlm_and_omlx_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-gemma-revival-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("swiftlm", "gemma-4-31b-it-q4-k-m", "swiftlm-gemma-gpu-auto-ctx-32k"),
        ("swiftlm", "gemma-4-31b-it-q4-k-m", "swiftlm-gemma-gpu-auto-turbo-kv-ctx-135k"),
        ("swiftlm", "gemma-4-31b-it-q4-k-m", "swiftlm-gemma-gpu-auto-turbo-kv-ctx-200k-risk"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-ssd-cache-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-ssd-cache-ctx-135k"),
    ]
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(
        run.fail_fast_probes
        == ("tool_required", "json_object", "tool_required_32k", "json_object_32k", "context_recall_32k")
        for run in runs
    )
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    assert all(
        run.tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal")
        for run in runs
    )
    assert all("tool_required_32k" in run.probes for run in runs)
    assert all("json_object_32k" in run.probes for run in runs)
    assert all("context_recall_32k" in run.probes for run in runs)
    assert "context_recall_135k" in runs[1].probes
    assert "context_recall_135k" in runs[2].probes
    assert "context_recall_135k" in runs[4].probes
    assert "context_recall_200k" not in runs[1].probes
    assert "context_recall_200k" in runs[2].probes
    assert {run.context_window for run in runs} == {32768, 135168, 200000}
    assert runs[0].command[runs[0].command.index("--ctx-size") + 1] == "32768"
    assert "--turbo-kv" in runs[1].command
    assert runs[2].command[runs[2].command.index("--ctx-size") + 1] == "200000"
    assert runs[3].served_model == "gemma-4-31b-it-4bit"
    assert runs[3].command[runs[3].command.index("--hot-cache-max-size") + 1] == "8GB"
    assert runs[4].command[runs[4].command.index("--initial-cache-blocks") + 1] == "512"


def test_expand_vllm_gemma_risk_gate_keeps_vllm_profiles_separate():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "vllm-gemma-risk-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-prefill-4096-ctx-32k"),
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-prefill-4096-ctx-135k"),
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-prefill-2048-ctx-135k"),
    ]
    assert all(
        run.fail_fast_probes
        == ("tool_required", "json_object", "tool_required_32k", "json_object_32k", "context_recall_32k")
        for run in runs
    )
    assert all("context_recall_200k" not in run.probes for run in runs)
    assert runs[0].command[runs[0].command.index("--max-kv-size") + 1] == "32768"
    assert runs[2].command[runs[2].command.index("--prefill-step-size") + 1] == "2048"


def test_expand_gemma_fast_retry_gate_compares_gemma_retry_profiles_to_qwen_control():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "gemma-fast-retry-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-200k-advertise-135k"),
        ("vllm-mlx", "gemma-4-31b-it-q4-k-m", "vllm-gemma4-retry-ctx-32k"),
        ("swiftlm", "gemma-4-31b-it-q4-k-m", "swiftlm-gemma-retry-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-retry-ssd-cache-ctx-32k"),
    ]
    assert all(run.retry_attempts == 3 for run in runs)
    assert all(run.task_timeout_seconds == 360 for run in runs)
    assert all(run.request_timeout_seconds == 900 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object") for run in runs)
    assert all(run.fail_fast_tasks == ("read_json_value",) for run in runs)
    assert all(
        run.tasks == ("read_json_value", "grep_multi_symbol", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    assert runs[1].command[runs[1].command.index("--tool-call-parser") + 1] == "gemma4"
    assert "--enable-auto-tool-choice" in runs[1].command
    assert runs[2].command[runs[2].command.index("--ctx-size") + 1] == "32768"
    assert runs[3].command[runs[3].command.index("--base-path") + 1] == ".cache/engines/omlx-gemma-retry-ssd-cache-ctx-32k"
    assert all(run.omp_overrides["disable_skills"] is True for run in runs)
    assert all(run.omp_overrides["provider_max_tokens"] == 4096 for run in runs)


def test_expand_omlx_gemma_context_gate_isolates_tool_surface_and_cache_warmth():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "omlx-gemma-context-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-retry-ssd-cache-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-minimal-tools-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-warm-repeat-a-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-warm-repeat-b-ctx-32k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-minimal-tools-ctx-64k"),
        ("omlx", "gemma-4-31b-it-q4-k-m", "omlx-gemma-minimal-tools-ctx-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-tool-200k-advertise-135k"),
    ]
    assert all(run.retry_attempts == 2 for run in runs)
    assert all(run.task_timeout_seconds == 360 for run in runs)
    assert all(run.request_timeout_seconds == 900 for run in runs)
    assert all(run.fail_fast_tasks == ("read_json_value",) for run in runs)
    assert all(
        run.tasks == ("read_json_value", "grep_multi_symbol", "bash_filter_count", "edit_json", "fix_test_minimal")
        for run in runs
    )
    by_profile = {run.profile.name: run for run in runs}
    task_tools = by_profile["omlx-gemma-minimal-tools-ctx-32k"].omp_overrides["task_tools"]
    assert task_tools["read_json_value"] == ("read",)
    assert task_tools["grep_multi_symbol"] == ("grep",)
    assert task_tools["bash_filter_count"] == ("bash",)
    assert task_tools["edit_json"] == ("read", "edit")
    assert task_tools["fix_test_minimal"] == ("find", "read", "edit", "bash")
    assert by_profile["omlx-gemma-warm-repeat-a-ctx-32k"].cache_namespace == "omlx-gemma-warm-repeat-ctx-32k"
    assert by_profile["omlx-gemma-warm-repeat-b-ctx-32k"].cache_namespace == "omlx-gemma-warm-repeat-ctx-32k"
    assert by_profile["omlx-gemma-warm-repeat-a-ctx-32k"].command[
        by_profile["omlx-gemma-warm-repeat-a-ctx-32k"].command.index("--base-path") + 1
    ] == ".cache/engines/omlx-gemma-warm-repeat-ctx-32k"
    assert by_profile["omlx-gemma-warm-repeat-b-ctx-32k"].command[
        by_profile["omlx-gemma-warm-repeat-b-ctx-32k"].command.index("--base-path") + 1
    ] == ".cache/engines/omlx-gemma-warm-repeat-ctx-32k"
    assert by_profile["omlx-gemma-minimal-tools-ctx-64k"].context_window == 65536
    assert by_profile["omlx-gemma-minimal-tools-ctx-135k"].context_window == 135168
    assert "context_recall_135k" in by_profile["omlx-gemma-minimal-tools-ctx-135k"].probes
    assert "context_recall_135k" not in by_profile["omlx-gemma-minimal-tools-ctx-64k"].probes


def test_expand_omp147_read_summary_gate_pairs_on_off_profiles():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "omp147-read-summary-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-omp147-read-off-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-omp147-read-on-135k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-omp147-read-off-200k"),
        ("vllm-mlx", "qwen3.6-35b-a3b-mlx-4bit", "vllm-qwen35-omp147-read-on-200k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-omp147-read-off-135k"),
        ("llama.cpp", "qwen3.6-35b-a3b-mlx-4bit", "llama-qwen35-omp147-read-on-135k"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-omp147-read-off-135k"),
        ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "omlx-qwen35-omp147-read-on-135k"),
    ]
    assert {run.context_window for run in runs} == {135168, 200000}
    assert all(run.task_timeout_seconds == 1800 for run in runs)
    assert all(run.request_timeout_seconds == 2400 for run in runs)
    assert all(run.fail_fast_probes == ("multi_turn", "tool_required", "json_object") for run in runs)
    assert all(
        run.fail_fast_tasks
        == ("read_code_value", "read_code_body_value", "edit_code_constant", "bash_filter_count", "fix_test_minimal")
        for run in runs
    )
    assert all(
        run.tasks
        == (
            "read_code_value",
            "read_code_body_value",
            "edit_code_constant",
            "grep_multi_symbol",
            "bash_filter_count",
            "edit_json",
            "fix_test_minimal",
            "repo_config_repair",
        )
        for run in runs
    )
    by_profile = {run.profile.name: run for run in runs}
    assert by_profile["vllm-qwen35-omp147-read-off-135k"].omp_overrides["settings"] == {
        "read.summarize.enabled": False
    }
    assert by_profile["vllm-qwen35-omp147-read-on-135k"].omp_overrides["settings"] == {
        "read.summarize.enabled": True
    }
    assert by_profile["vllm-qwen35-omp147-read-on-200k"].omp_overrides["provider_context_window"] == 135168
    assert by_profile["vllm-qwen35-omp147-read-on-200k"].command[
        by_profile["vllm-qwen35-omp147-read-on-200k"].command.index("--max-kv-size") + 1
    ] == "200000"
    assert by_profile["llama-qwen35-omp147-read-on-135k"].command[
        by_profile["llama-qwen35-omp147-read-on-135k"].command.index("--ctx-size") + 1
    ] == "135168"
    assert by_profile["omlx-qwen35-omp147-read-off-135k"].command[
        by_profile["omlx-qwen35-omp147-read-off-135k"].command.index("--base-path") + 1
    ] == ".cache/engines/omlx-qwen35-omp147-read-off-135k"
    assert by_profile["omlx-qwen35-omp147-read-on-135k"].command[
        by_profile["omlx-qwen35-omp147-read-on-135k"].command.index("--base-path") + 1
    ] == ".cache/engines/omlx-qwen35-omp147-read-on-135k"


def test_expand_gemma4_mtp_assistant_gate_targets_bf16_and_supported_hooks():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "gemma4-mtp-assistant-gate")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "gemma-4-31b-it-bf16", "vllm-gemma4-bf16-prefill-4096-ctx-32k-control"),
        ("vllm-mlx", "gemma-4-31b-it-bf16", "vllm-gemma4-bf16-native-mtp-ctx-32k"),
        ("rapid-mlx", "gemma-4-31b-it-bf16", "rapid-gemma4-bf16-native-mtp-ctx-32k"),
        ("swiftlm", "gemma-4-31b-it-bf16", "swiftlm-gemma4-bf16-ctx-32k-control"),
        ("swiftlm", "gemma-4-31b-it-bf16", "swiftlm-gemma4-bf16-assistant-draft-3-ctx-32k"),
        ("swiftlm", "gemma-4-31b-it-bf16", "swiftlm-gemma4-bf16-assistant-draft-6-ctx-32k"),
    ]
    assert all(run.request_timeout_seconds == 1800 for run in runs)
    assert all(run.task_timeout_seconds == 900 for run in runs)
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.fail_fast_probes == ("tool_required", "json_object", "tool_required_32k", "json_object_32k", "context_recall_32k") for run in runs)
    assert all(run.fail_fast_tasks == ("read_value", "bash_sum_required", "edit_json") for run in runs)
    assert all(run.tasks == ("read_value", "bash_sum_required", "edit_json", "fix_test_minimal") for run in runs)
    by_profile = {run.profile.name: run.command for run in runs}
    assert by_profile["vllm-gemma4-bf16-native-mtp-ctx-32k"][
        by_profile["vllm-gemma4-bf16-native-mtp-ctx-32k"].index("--mtp-num-draft-tokens") + 1
    ] == "3"
    assert "--enable-mtp" in by_profile["vllm-gemma4-bf16-native-mtp-ctx-32k"]
    assert "--enable-mtp" in by_profile["rapid-gemma4-bf16-native-mtp-ctx-32k"]
    assert "--max-kv-size" not in by_profile["rapid-gemma4-bf16-native-mtp-ctx-32k"]
    assert (
        by_profile["rapid-gemma4-bf16-native-mtp-ctx-32k"][
            by_profile["rapid-gemma4-bf16-native-mtp-ctx-32k"].index("--tool-call-parser") + 1
        ]
        == "gemma4"
    )
    assert (
        by_profile["swiftlm-gemma4-bf16-assistant-draft-3-ctx-32k"][
            by_profile["swiftlm-gemma4-bf16-assistant-draft-3-ctx-32k"].index("--draft-model") + 1
        ]
        == "mlx-community/gemma-4-31B-it-assistant-bf16"
    )
    assert (
        by_profile["swiftlm-gemma4-bf16-assistant-draft-3-ctx-32k"][
            by_profile["swiftlm-gemma4-bf16-assistant-draft-3-ctx-32k"].index("--num-draft-tokens") + 1
        ]
        == "3"
    )
    assert (
        by_profile["swiftlm-gemma4-bf16-assistant-draft-6-ctx-32k"][
            by_profile["swiftlm-gemma4-bf16-assistant-draft-6-ctx-32k"].index("--num-draft-tokens") + 1
        ]
        == "6"
    )


def test_expand_mlx_granite_smoke_targets_all_mlx_engines_with_hermes_parser_and_no_reasoning():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-granite-smoke")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert names == [
        ("vllm-mlx", "granite-4.1-30b-mxfp4", "vllm-granite-prefill-4096-ctx-32k"),
        ("rapid-mlx", "granite-4.1-30b-mxfp4", "rapid-granite-kv4-ctx-32k"),
        ("omlx", "granite-4.1-30b-mxfp4", "omlx-granite-ssd-cache-ctx-32k"),
        ("swiftlm", "granite-4.1-30b-mxfp4", "swiftlm-granite-ctx-32k"),
    ]
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 1200 for run in runs)
    assert all(run.task_timeout_seconds == 600 for run in runs)
    assert all(run.tasks == ("read_code_value", "bash_filter_count", "edit_code_constant") for run in runs)
    by_profile = {run.profile.name: run.command for run in runs}
    assert by_profile["vllm-granite-prefill-4096-ctx-32k"][
        by_profile["vllm-granite-prefill-4096-ctx-32k"].index("--tool-call-parser") + 1
    ] == "hermes"
    assert by_profile["rapid-granite-kv4-ctx-32k"][
        by_profile["rapid-granite-kv4-ctx-32k"].index("--tool-call-parser") + 1
    ] == "hermes"
    assert "--reasoning-parser" not in by_profile["vllm-granite-prefill-4096-ctx-32k"]
    assert "--reasoning-parser" not in by_profile["rapid-granite-kv4-ctx-32k"]
    assert "--no-thinking" in by_profile["rapid-granite-kv4-ctx-32k"]
    assert all(run.omp_overrides["thinking"] is None for run in runs)
    assert "--kv-cache-quantization" in by_profile["rapid-granite-kv4-ctx-32k"]
    assert by_profile["swiftlm-granite-ctx-32k"][
        by_profile["swiftlm-granite-ctx-32k"].index("--ctx-size") + 1
    ] == "32768"
    assert by_profile["omlx-granite-ssd-cache-ctx-32k"][
        by_profile["omlx-granite-ssd-cache-ctx-32k"].index("--base-path") + 1
    ] == ".cache/engines/omlx-granite-ssd-cache-ctx-32k"


def test_expand_deepseek_v4_flash_smoke_targets_release_parser_variants():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-deepseek-v4-flash-smoke")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["mlx-deepseek-v4-flash-smoke"].run_order == "profile"
    assert names == [
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-hermes-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-hermes-thinking-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-qwen-kv4-ctx-32k"),
    ]
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 900 for run in runs)
    assert all(run.task_timeout_seconds == 420 for run in runs)
    assert all(run.fail_fast_probes == ("chat_short", "tool_no_choice") for run in runs)
    assert all(run.fail_fast_tasks == ("read_code_value",) for run in runs)
    assert all(
        run.probes
        == (
            "chat_short",
            "chat_stream",
            "tool_shape",
            "tool_no_choice",
            "tool_required",
            "tool_required_stream",
            "json_object",
        )
        for run in runs
    )
    assert all(run.post_task_probes == ("tool_no_choice", "tool_required", "tool_required_stream", "json_object") for run in runs)
    assert all(run.tasks == ("read_code_value",) for run in runs)
    assert all(run.omp_overrides["provider_max_tokens"] == 1024 for run in runs)
    assert all(run.omp_overrides["thinking"] == "high" for run in runs)
    assert all(run.omp_overrides["compat"]["supportsToolChoice"] is False for run in runs)
    assert all(run.omp_overrides["compat"]["requiresReasoningContentForToolCalls"] is True for run in runs)
    assert all(run.omp_overrides["compat"]["requiresAssistantContentForToolCalls"] is True for run in runs)
    assert all(run.omp_overrides["compat"]["reasoningEffortMap"]["xhigh"] == "max" for run in runs)

    by_profile = {run.profile.name: run for run in runs}
    deepseek = by_profile["rapid-deepseek-v4-flash-kv4-ctx-32k"]
    hermes = by_profile["rapid-deepseek-v4-flash-hermes-kv4-ctx-32k"]
    hermes_thinking = by_profile["rapid-deepseek-v4-flash-hermes-thinking-kv4-ctx-32k"]
    qwen = by_profile["rapid-deepseek-v4-flash-qwen-kv4-ctx-32k"]

    assert deepseek.command[deepseek.command.index("--tool-call-parser") + 1] == "deepseek"
    assert hermes.command[hermes.command.index("--tool-call-parser") + 1] == "hermes"
    assert hermes_thinking.command[hermes_thinking.command.index("--tool-call-parser") + 1] == "hermes"
    assert qwen.command[qwen.command.index("--tool-call-parser") + 1] == "qwen"
    assert all("--reasoning-parser" not in run.command for run in runs)
    assert "--no-thinking" in deepseek.command
    assert "--no-thinking" in hermes.command
    assert "--no-thinking" not in hermes_thinking.command
    assert "--no-thinking" in qwen.command
    assert "--kv-cache-quantization" in deepseek.command
    assert "--kv-cache-quantization" in hermes.command
    assert "--kv-cache-quantization" in hermes_thinking.command
    assert "--kv-cache-quantization" in qwen.command
    assert deepseek.omp_overrides["provider_name"] == "bench-rapid-mlx-deepseek-v4-flash"
    assert hermes.omp_overrides["provider_name"] == "bench-rapid-mlx-deepseek-v4-flash-hermes"
    assert hermes_thinking.omp_overrides["provider_name"] == "bench-rapid-mlx-deepseek-v4-flash-hermes-thinking"
    assert qwen.omp_overrides["provider_name"] == "bench-rapid-mlx-deepseek-v4-flash-qwen"


def test_expand_deepseek_v4_flash_repair_smoke_targets_rapid_release_variants():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "mlx-deepseek-v4-flash-repair-smoke")
    names = [(run.engine.name, run.model.name, run.profile.name) for run in runs]

    assert experiments.run_modes["mlx-deepseek-v4-flash-repair-smoke"].run_order == "profile"
    assert names == [
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-auto-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-thinking-kv4-ctx-32k"),
        ("rapid-mlx", "deepseek-v4-flash-mxfp4", "rapid-deepseek-v4-flash-no-kvquant-ctx-32k"),
    ]
    assert all(run.context_window == 32768 for run in runs)
    assert all(run.request_timeout_seconds == 900 for run in runs)
    assert all(run.task_timeout_seconds == 300 for run in runs)
    assert all(run.fail_fast_probes == ("chat_short",) for run in runs)
    assert all(run.tasks == () for run in runs)
    assert all(
        run.probes
        == (
            "chat_short",
            "chat_stream",
            "deepseek_dsml_tool_required",
            "deepseek_dsml_thinking_tool_required",
            "deepseek_legacy_tool_required",
            "tool_shape",
            "tool_no_choice",
            "tool_required",
            "tool_required_system",
            "tool_required_weather",
            "tool_required_stream",
            "json_object",
        )
        for run in runs
    )

    by_profile = {run.profile.name: run for run in runs}
    rapid_auto = by_profile["rapid-deepseek-v4-flash-auto-kv4-ctx-32k"]
    rapid_thinking = by_profile["rapid-deepseek-v4-flash-thinking-kv4-ctx-32k"]
    rapid_no_kv = by_profile["rapid-deepseek-v4-flash-no-kvquant-ctx-32k"]

    assert rapid_auto.command[rapid_auto.command.index("--tool-call-parser") + 1] == "auto"
    assert "--no-thinking" not in rapid_thinking.command
    assert "--kv-cache-quantization" not in rapid_no_kv.command


def test_expand_swiftlm_overnight_uses_large_mlx_models():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))

    runs = experiments.expand_runs(benchmark, "swiftlm-overnight")

    assert {run.model.name for run in runs} == {
        "qwen3.6-27b-mlx-4bit",
        "qwen3.6-35b-a3b-mlx-4bit",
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

    assert {run.model.name for run in longctx_runs} == {"qwen3.6-27b-mlx-4bit"}
    assert [run.profile.name for run in longctx_runs] == [
        "swiftlm-thinking-gpu-layers-auto-longctx",
        "swiftlm-thinking-gpu-layers-auto-turbo-kv-longctx",
    ]
    assert "long_context_recall" in longctx_runs[0].probes
    assert longctx_runs[0].tasks == ("read_value", "grep_symbol")
    assert {run.model.name for run in moe_runs} == {"qwen3.6-35b-a3b-mlx-4bit"}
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
        "qwen3.6-27b-mlx-4bit",
        "qwen3.6-35b-a3b-mlx-4bit",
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
    assert risk_by_profile["pflash-auto"][risk_by_profile["pflash-auto"].index("--pflash") + 1] == "auto"
    assert risk_by_profile["pflash-auto"][risk_by_profile["pflash-auto"].index("--pflash-threshold") + 1] == "8192"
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
    spec_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "vllm-mlx-spec-risk")}
    decision_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "mlx-decision-stack")}
    overnight_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "mlx-overnight-stack")}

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
    assert "vllm-mtp-qwen-tools" not in combo_by_profile
    assert "vllm-chunked-prefill-2048-stream-8" not in combo_by_profile
    assert "--enable-auto-tool-choice" in combo_by_profile["vllm-stream-8-qwen-tools"]
    assert (
        combo_by_profile["vllm-stream-8-qwen-tools"][
            combo_by_profile["vllm-stream-8-qwen-tools"].index("--tool-call-parser") + 1
        ]
        == "qwen"
    )
    assert "--ssd-cache-dir" in combo_by_profile["vllm-ssd-cache-stream-8"]
    assert (
        overnight_by_profile["vllm-qwen-prefill-4096-ctx-135k"][
            overnight_by_profile["vllm-qwen-prefill-4096-ctx-135k"].index("--max-kv-size") + 1
        ]
        == "135168"
    )
    assert (
        overnight_by_profile["vllm-qwen-prefill-4096-ctx-200k"][
            overnight_by_profile["vllm-qwen-prefill-4096-ctx-200k"].index("--max-kv-size") + 1
        ]
        == "200000"
    )
    assert (
        overnight_by_profile["vllm-qwen-prefill-4096-ctx-200k"][
            overnight_by_profile["vllm-qwen-prefill-4096-ctx-200k"].index("--timeout") + 1
        ]
        == "1800"
    )
    assert (
        overnight_by_profile["vllm-gemma4-prefill-4096-ctx-135k"][
            overnight_by_profile["vllm-gemma4-prefill-4096-ctx-135k"].index("--tool-call-parser") + 1
        ]
        == "gemma4"
    )
    assert "--enable-mtp" in spec_by_profile["vllm-qwen-prefill-4096-ctx-135k-mtp"]
    assert (
        spec_by_profile["vllm-qwen-prefill-4096-ctx-135k-mtp"][
            spec_by_profile["vllm-qwen-prefill-4096-ctx-135k-mtp"].index("--mtp-num-draft-tokens") + 1
        ]
        == "1"
    )
    assert "--continuous-batching" not in spec_by_profile["vllm-qwen-prefill-4096-ctx-135k-simple"]
    assert "--continuous-batching" not in spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"]
    assert "--specprefill" in spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"]
    assert (
        spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"][
            spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"].index("--specprefill-draft-model") + 1
        ]
        == "mlx-community/Qwen3.5-4B-MLX-4bit"
    )
    assert (
        spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"][
            spec_by_profile["vllm-qwen-specprefill-4b-ctx-135k"].index("--specprefill-keep-pct") + 1
        ]
        == "0.5"
    )
    assert (
        decision_by_profile["vllm-qwen-a3b-prefill-4096-ctx-200k"][
            decision_by_profile["vllm-qwen-a3b-prefill-4096-ctx-200k"].index("--max-kv-size") + 1
        ]
        == "200000"
    )
    assert (
        decision_by_profile["vllm-qwen-a3b-prefill-4096-ctx-200k"][
            decision_by_profile["vllm-qwen-a3b-prefill-4096-ctx-200k"].index("--timeout") + 1
        ]
        == "1800"
    )


def test_swiftlm_profile_expansion_applies_expected_command_overrides():
    benchmark = load_benchmark_config(Path("configs/engines.yml"))
    experiments = load_experiment_config(Path("configs/experiments.yml"))
    by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-smoke")}
    risk_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-risk")}
    longctx_by_profile = {run.profile.name: run.command for run in experiments.expand_runs(benchmark, "swiftlm-longctx")}
    moe_by_profile = {run.profile.name: run for run in experiments.expand_runs(benchmark, "swiftlm-moe")}
    overnight_by_profile = {run.profile.name: run for run in experiments.expand_runs(benchmark, "mlx-overnight-stack")}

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
    assert "--thinking" not in overnight_by_profile["swiftlm-qwen-gpu-auto-ctx-135k"].command
    assert (
        overnight_by_profile["swiftlm-qwen-gpu-auto-ctx-135k"].command[
            overnight_by_profile["swiftlm-qwen-gpu-auto-ctx-135k"].command.index("--ctx-size") + 1
        ]
        == "135168"
    )
    assert "--turbo-kv" in overnight_by_profile["swiftlm-qwen-gpu-auto-turbo-kv-ctx-200k"].command
    assert overnight_by_profile["swiftlm-qwen-a3b-stream-experts-ctx-135k"].env_overrides == {"SWIFTLM_TOP_K": "4"}
    assert "--stream-experts" in overnight_by_profile["swiftlm-qwen-a3b-stream-experts-ctx-135k"].command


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


def test_score_profile_result_counts_long_and_streaming_required_tool_probes():
    score = score_profile_result(
        {
            "ok": True,
            "health": {"ok": True},
            "proxy_health": {"ok": True},
            "api_results": [
                {
                    "probe": {
                        "name": "tool_required_135k",
                        "ok": True,
                        "response_shape": "valid_tool_calls",
                    }
                },
                {
                    "probe": {
                        "name": "tool_required_stream",
                        "ok": True,
                        "response_shape": "valid_stream_tool_calls",
                    }
                },
            ],
            "omp_results": [],
            "cleanup": [{"name": "engine", "returncode": 0}],
        },
        {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25},
    )

    assert score["buckets"]["tool_behavior"] == 1.0


def test_score_profile_result_penalizes_excessive_tool_loop():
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
            "omp_results": [
                {
                    "task": "fix_test_minimal",
                    "ok": True,
                    "elapsed_seconds": 290.0,
                    "parsed": {"tool_execution_count": 184},
                    "validation": {"ok": True},
                }
            ],
        },
        {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25},
    )

    assert score["buckets"]["tool_behavior"] == 0.5


def test_score_profile_result_penalizes_small_tool_overuse_without_reliability_failure():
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
            "omp_results": [
                {
                    "task": "bash_fact",
                    "ok": True,
                    "elapsed_seconds": 15.0,
                    "parsed": {"tool_execution_count": 5},
                    "validation": {"ok": True},
                }
            ],
        },
        {"reliability": 0.25, "tool_behavior": 0.25, "speed": 0.25, "resource_behavior": 0.25},
    )

    assert score["buckets"]["reliability"] == 1.0
    assert score["buckets"]["tool_behavior"] == 0.5


def test_score_profile_result_penalizes_high_rss_relative_to_system_memory():
    score = score_profile_result(
        {
            "ok": True,
            "resource_metrics": [
                {"ok": True, "rss_mb": 20_000.0, "system_memory_mb": 64_000.0},
                {"ok": True, "rss_mb": 50_000.0, "system_memory_mb": 64_000.0},
            ],
        },
        {"reliability": 0.0, "tool_behavior": 0.0, "speed": 0.0, "resource_behavior": 1.0},
    )

    assert score["buckets"]["resource_behavior"] == 0.0
    assert score["total"] == 0.0


def test_score_profile_result_keeps_comfortable_rss_at_full_resource_score():
    score = score_profile_result(
        {
            "ok": True,
            "resource_metrics": [
                {"ok": True, "rss_mb": 21_000.0, "system_memory_mb": 64_000.0},
            ],
        },
        {"reliability": 0.0, "tool_behavior": 0.0, "speed": 0.0, "resource_behavior": 1.0},
    )

    assert score["buckets"]["resource_behavior"] == 1.0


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
