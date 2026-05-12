from pathlib import Path
import tomllib


def test_project_scaffold_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "README.md").is_file()
    assert (root / "mise.toml").is_file()
    assert (root / "pyproject.toml").is_file()
    assert (root / "benchmarks" / "__init__.py").is_file()


def test_package_discovery_only_includes_benchmark_package():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())

    assert config["tool"]["setuptools"]["packages"]["find"]["include"] == ["benchmarks*"]


def test_gitignore_excludes_local_benchmark_and_secret_artifacts():
    root = Path(__file__).resolve().parents[1]
    ignored = set((root / ".gitignore").read_text().splitlines())

    assert ".cache/" in ignored
    assert ".venvs/" in ignored
    assert "models/" in ignored
    assert "reports/" in ignored
    assert "backups/" in ignored
    assert ".env" in ignored
    assert ".env.*" in ignored
    assert "docs/superpowers/" in ignored
    assert "research*.md" in ignored


def test_mise_exposes_curated_benchmark_task_surface():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "mise.toml").read_text())
    tasks = config["tasks"]

    expected = {
        "bench",
        "bench-fast",
        "bench-4b",
        "bench-rapid-0615-cache-compat-gate",
        "bench-rapid-0615-cache-compat-gate-bg",
        "bench-rapid-0615-omp-compat-gate",
        "bench-rapid-0615-omp-compat-gate-bg",
        "bench-rapid-0615-context-gate",
        "bench-rapid-0615-context-gate-bg",
        "bench-rapid-pflash-ttft-gate",
        "bench-rapid-pflash-ttft-gate-bg",
        "bench-rapid-prefix-cache-debug",
        "bench-rapid-prefix-cache-debug-bg",
        "bench-omlx-large-gate",
        "bench-omlx-large-gate-bg",
        "bench-omlx-cache-lifecycle-gate",
        "bench-omlx-cache-lifecycle-gate-bg",
        "bench-mlx-long-agentic-gate",
        "bench-mlx-long-agentic-gate-bg",
        "bench-vllm-mlx-tool-compliance-gate",
        "bench-vllm-mlx-tool-compliance-gate-bg",
        "bench-vllm-mlx-qwen35-repair-loop-gate",
        "bench-vllm-mlx-qwen35-repair-loop-gate-bg",
        "bench-vllm-mlx-qwen-quality-gate",
        "bench-vllm-mlx-qwen-quality-gate-bg",
        "bench-vllm-mlx-qwen-prefill-shape-gate",
        "bench-vllm-mlx-qwen-prefill-shape-gate-bg",
        "bench-omp147-read-summary-gate",
        "bench-omp147-read-summary-gate-bg",
        "bench-mlx-deepseek-v4-flash-smoke",
        "bench-mlx-deepseek-v4-flash-smoke-bg",
        "bench-mlx-deepseek-v4-flash-repair-smoke",
        "bench-mlx-deepseek-v4-flash-repair-smoke-bg",
        "bench-mlx-overnight-production-stack",
        "bench-mlx-overnight-production-stack-bg",
        "bench-status",
        "bench-db-latest",
        "bench-db-refresh",
        "bench-web",
        "bench-web-bg",
        "bench-web-tailnet",
        "bench-web-tailnet-bg",
        "bench-prune-dry-run",
        "bench-prune",
        "bench-kill",
        "bench-kill-dry-run",
        "prod-models",
        "prod-render",
        "prod-start",
        "prod-stop",
        "prod-status",
        "prod-omp",
        "prod-smoke",
    }
    assert expected <= set(tasks)

    removed_one_off_benchmarks = {
        "bench-rapid-smoke",
        "bench-rapid-risk",
        "bench-rapid-overnight",
        "bench-rapid-0615-hotfix-full",
        "bench-rapid-0615-hotfix-full-bg",
        "bench-rapid-0610-cache-risk",
        "bench-rapid-0610-cache-confirm",
        "bench-rapid-latest-feature-gate",
        "bench-vllm-mlx-smoke",
        "bench-vllm-mlx-combo-smoke",
        "bench-vllm-mlx-combo-9b-smoke",
        "bench-vllm-mlx-9b-repair-smoke",
        "bench-vllm-mlx-qwen27b-quant-gate",
        "bench-vllm-mlx-qwen35b-quant-gate",
        "bench-vllm-mlx-qwen35b-hparam-gate",
        "bench-vllm-mlx-qwen35b-production-gate",
        "bench-vllm-mlx-qwen35-overclock-gate",
        "bench-qwen35-llamacpp-compare",
        "bench-qwen35-llamacpp-repair",
        "bench-llamacpp-mtp-pr-prompts",
        "bench-qwen35-production-decision-gate",
        "bench-qwen35-head-to-head-gate",
        "bench-qwen35-production-triad-gate",
        "bench-swiftlm-smoke",
        "bench-swiftlm-b644-risk",
        "bench-mlx-gemma-revival-gate",
        "bench-vllm-gemma-risk-gate",
        "bench-gemma-fast-retry-gate",
        "bench-gemma4-mtp-assistant-gate",
        "bench-mlx-overnight-breadth",
        "bench-mlx-data-stack",
        "bench-large-smoke",
        "bench-large-full",
    }
    assert not (removed_one_off_benchmarks & set(tasks))

    assert "benchmarks.run_bench" in tasks["bench"]["run"]
    assert "benchmarks.run_experiments" in "\n".join(tasks["bench-vllm-mlx-tool-compliance-gate"]["run"])
    assert "benchmarks.launch_detached" in tasks["bench-vllm-mlx-tool-compliance-gate-bg"]["run"]
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in tasks["prod-models"]["run"]
    assert "benchmarks.local_server start" in tasks["prod-start"]["run"]
    assert "benchmarks.local_server stop" in tasks["prod-stop"]["run"]
    assert "benchmarks.local_server smoke" in tasks["prod-smoke"]["run"]

    rapid_debug_run = "\n".join(tasks["bench-rapid-prefix-cache-debug"]["run"])
    assert tasks["bench-rapid-prefix-cache-debug"]["depends"] == ["sync", "upgrade-rapid"]
    assert "benchmarks.rapid_prefix_cache_debug" in rapid_debug_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_debug_run
    assert "rapid-prefix-cache-debug" in tasks["bench-rapid-prefix-cache-debug-bg"]["run"]

    rapid_0615_run = "\n".join(tasks["bench-rapid-0615-cache-compat-gate"]["run"])
    assert tasks["bench-rapid-0615-cache-compat-gate"]["depends"] == ["sync", "upgrade-rapid"]
    assert "rapid-0615-cache-compat-gate" in rapid_0615_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_0615_run
    assert "rapid-0615-cache-compat-gate" in tasks["bench-rapid-0615-cache-compat-gate-bg"]["run"]

    rapid_0615_omp_run = "\n".join(tasks["bench-rapid-0615-omp-compat-gate"]["run"])
    assert tasks["bench-rapid-0615-omp-compat-gate"]["depends"] == ["sync", "upgrade-rapid"]
    assert "rapid-0615-omp-compat-gate" in rapid_0615_omp_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_0615_omp_run
    assert "rapid-0615-omp-compat-gate" in tasks["bench-rapid-0615-omp-compat-gate-bg"]["run"]

    rapid_0615_context_run = "\n".join(tasks["bench-rapid-0615-context-gate"]["run"])
    assert tasks["bench-rapid-0615-context-gate"]["depends"] == ["sync", "upgrade-rapid"]
    assert "rapid-0615-context-gate" in rapid_0615_context_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_0615_context_run
    assert "rapid-0615-context-gate" in tasks["bench-rapid-0615-context-gate-bg"]["run"]

    rapid_pflash_ttft_run = "\n".join(tasks["bench-rapid-pflash-ttft-gate"]["run"])
    assert tasks["bench-rapid-pflash-ttft-gate"]["depends"] == ["sync", "upgrade-rapid"]
    assert "rapid-pflash-ttft-gate" in rapid_pflash_ttft_run
    assert "mlx-community/Qwen3.6-27B-4bit" in rapid_pflash_ttft_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_pflash_ttft_run
    assert "rapid-pflash-ttft-gate" in tasks["bench-rapid-pflash-ttft-gate-bg"]["run"]

    rapid_pflash_agentic_run = "\n".join(tasks["bench-rapid-pflash-agentic-stress-gate"]["run"])
    assert tasks["bench-rapid-pflash-agentic-stress-gate"]["depends"] == ["sync", "upgrade-rapid"]
    assert "rapid-pflash-agentic-stress-gate" in rapid_pflash_agentic_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in rapid_pflash_agentic_run
    assert "rapid-pflash-agentic-stress-gate" in tasks["bench-rapid-pflash-agentic-stress-gate-bg"]["run"]

    assert tasks["bench-speculative-tool-stress"]["depends"] == ["sync", "upgrade-rapid"]
    assert "benchmarks.speculative_tool_stress" in tasks["bench-speculative-tool-stress"]["run"]
    assert "${RAPID_MLX_VENV}/bin/python" in tasks["bench-speculative-tool-stress"]["run"]
    assert "speculative-tool-stress" in tasks["bench-speculative-tool-stress-bg"]["run"]

    omlx_run = "\n".join(tasks["bench-omlx-large-gate"]["run"])
    assert "benchmarks.omlx_setup" in omlx_run
    assert "omlx-large-gate" in omlx_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in omlx_run
    assert "omlx-large-gate" in tasks["bench-omlx-large-gate-bg"]["run"]

    lifecycle_run = "\n".join(tasks["bench-omlx-cache-lifecycle-gate"]["run"])
    assert "benchmarks.omlx_setup" in lifecycle_run
    assert "omlx-cache-lifecycle-gate" in lifecycle_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in lifecycle_run
    assert "omlx-cache-lifecycle-gate" in tasks["bench-omlx-cache-lifecycle-gate-bg"]["run"]

    long_agentic_run = "\n".join(tasks["bench-mlx-long-agentic-gate"]["run"])
    assert tasks["bench-mlx-long-agentic-gate"]["depends"] == ["sync", "install-llama-cpp"]
    assert "benchmarks.omlx_setup" in long_agentic_run
    assert "mlx-long-agentic-gate" in long_agentic_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in long_agentic_run
    assert "unsloth/Qwen3.6-35B-A3B-GGUF" in long_agentic_run
    assert "mlx-long-agentic-gate" in tasks["bench-mlx-long-agentic-gate-bg"]["run"]

    repair_run = "\n".join(tasks["bench-vllm-mlx-qwen35-repair-loop-gate"]["run"])
    assert tasks["bench-vllm-mlx-qwen35-repair-loop-gate"]["depends"] == ["sync", "upgrade-vllm-mlx"]
    assert "vllm-mlx-qwen35-repair-loop-gate" in repair_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in repair_run

    quality_run = "\n".join(tasks["bench-vllm-mlx-qwen-quality-gate"]["run"])
    assert tasks["bench-vllm-mlx-qwen-quality-gate"]["depends"] == ["sync"]
    assert "vllm-mlx-qwen-quality-gate" in quality_run
    assert "mlx-community/Qwen3.6-27B-4bit" in quality_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in quality_run
    assert "vllm-mlx-qwen-quality-gate" in tasks["bench-vllm-mlx-qwen-quality-gate-bg"]["run"]

    prefill_shape_run = "\n".join(tasks["bench-vllm-mlx-qwen-prefill-shape-gate"]["run"])
    assert tasks["bench-vllm-mlx-qwen-prefill-shape-gate"]["depends"] == ["sync"]
    assert "vllm-mlx-qwen-prefill-shape-gate" in prefill_shape_run
    assert "mlx-community/Qwen3.6-27B-4bit" in prefill_shape_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in prefill_shape_run
    assert "vllm-mlx-qwen-prefill-shape-gate" in tasks["bench-vllm-mlx-qwen-prefill-shape-gate-bg"]["run"]

    read_gate = "\n".join(tasks["bench-omp147-read-summary-gate"]["run"])
    assert tasks["bench-omp147-read-summary-gate"]["depends"] == ["sync", "install-llama-cpp"]
    assert "benchmarks.omlx_setup" in read_gate
    assert "omp147-read-summary-gate" in read_gate
    assert "unsloth/Qwen3.6-35B-A3B-GGUF" in read_gate

    deepseek_smoke = "\n".join(tasks["bench-mlx-deepseek-v4-flash-smoke"]["run"])
    assert tasks["bench-mlx-deepseek-v4-flash-smoke"]["depends"] == ["sync", "upgrade-rapid"]
    assert "zsh -lic" in deepseek_smoke
    assert "benchmarks.patch_rapid_tool_injection" not in deepseek_smoke
    assert "hf download mlx-community/DeepSeek-V4-Flash-mxfp4" in deepseek_smoke
    assert "mlx-deepseek-v4-flash-smoke" in deepseek_smoke
    assert "benchmarks.omlx_setup" not in deepseek_smoke
    assert "mlx-deepseek-v4-flash-smoke" in tasks["bench-mlx-deepseek-v4-flash-smoke-bg"]["run"]

    deepseek_repair = "\n".join(tasks["bench-mlx-deepseek-v4-flash-repair-smoke"]["run"])
    assert tasks["bench-mlx-deepseek-v4-flash-repair-smoke"]["depends"] == [
        "sync",
        "upgrade-rapid",
    ]
    assert "hf download mlx-community/DeepSeek-V4-Flash-mxfp4" in deepseek_repair
    assert "mlx-deepseek-v4-flash-repair-smoke" in deepseek_repair
    assert "mlx-deepseek-v4-flash-repair-smoke" in tasks["bench-mlx-deepseek-v4-flash-repair-smoke-bg"]["run"]

    production_stack_run = "\n".join(tasks["bench-mlx-overnight-production-stack"]["run"])
    assert tasks["bench-mlx-overnight-production-stack"]["depends"] == ["sync", "install-llama-cpp"]
    assert "mlx-overnight-production-stack" in production_stack_run
    assert "benchmarks.omlx_setup" in production_stack_run
    assert "mlx-community/Qwen3.6-27B-4bit" in production_stack_run
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in production_stack_run
    assert "unsloth/Qwen3.6-35B-A3B-GGUF" in production_stack_run
    assert "gemma" not in production_stack_run.lower()
    assert "rapid-0610" not in production_stack_run

    assert "benchmarks.kill_servers" in tasks["bench-kill"]["run"]
    assert "--dry-run" in tasks["bench-kill-dry-run"]["run"]
    assert "benchmarks.dashboard" in tasks["bench-web"]["run"]
    assert "--host ${BENCH_WEB_HOST:-0.0.0.0}" in tasks["bench-web-tailnet"]["run"]
    assert "benchmarks.report_prune" in tasks["bench-prune"]["run"]


def test_mise_exposes_engine_install_upgrade_and_model_helpers():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "mise.toml").read_text())
    tasks = config["tasks"]

    for task in [
        "install-vllm-mlx",
        "install-rapid-mlx",
        "install-swiftlm",
        "install-omlx",
        "install-llama-cpp",
        "upgrade-rapid-mlx",
        "upgrade-rapid",
        "upgrade-vllm-mlx",
        "upgrade-swiftlm",
        "upgrade-omlx",
        "upgrade-llama-cpp",
        "upgrade-engines",
        "server-versions",
        "models-large-mlx",
        "models-large-gguf",
        "models-large",
    ]:
        assert task in tasks

    install_rapid = "\n".join(tasks["install-rapid-mlx"]["run"])
    upgrade_rapid = "\n".join(tasks["upgrade-rapid-mlx"]["run"])
    assert "RAPID_MLX_SOURCE" in config["env"]
    assert (
        "uv pip install --python ${RAPID_MLX_VENV}/bin/python --reinstall-package rapid-mlx -e ${RAPID_MLX_SOURCE}"
        in install_rapid
    )
    assert (
        "uv pip install --python ${RAPID_MLX_VENV}/bin/python --reinstall-package rapid-mlx -e ${RAPID_MLX_SOURCE}"
        in upgrade_rapid
    )
    assert "patch_rapid_chat_template" not in install_rapid
    assert "patch_rapid_chat_template" not in upgrade_rapid
    assert "rapid-mlx==" not in install_rapid
    assert "--upgrade --refresh-package rapid-mlx --reinstall-package rapid-mlx rapid-mlx" in upgrade_rapid
    assert "rapid-mlx==" not in upgrade_rapid
    assert "version('rapid-mlx')" in upgrade_rapid
    assert tasks["upgrade-rapid"]["depends"] == ["upgrade-rapid-mlx"]

    assert "--upgrade --force-reinstall git+https://github.com/waybarrios/vllm-mlx.git" in "\n".join(
        tasks["upgrade-vllm-mlx"]["run"]
    )
    assert "version('vllm-mlx')" in "\n".join(tasks["upgrade-vllm-mlx"]["run"])
    assert tasks["upgrade-engines"]["depends"] == [
        "upgrade-rapid-mlx",
        "upgrade-vllm-mlx",
        "upgrade-omlx",
        "upgrade-swiftlm",
        "upgrade-llama-cpp",
    ]

    server_versions = "\n".join(tasks["server-versions"]["run"])
    assert "rapid-mlx --version" in server_versions
    assert "version('vllm-mlx')" in server_versions
    assert "version('omlx')" in server_versions
    assert "LLAMA_CPP_SERVER" in server_versions

    assert "git clone https://github.com/ggml-org/llama.cpp" in "\n".join(tasks["install-llama-cpp"]["run"])
    assert "--target llama-server" in "\n".join(tasks["install-llama-cpp"]["run"])
    assert "git pull --ff-only" in "\n".join(tasks["upgrade-llama-cpp"]["run"])

    assert "mlx-community/Qwen3.6-27B-4bit" in "\n".join(tasks["models-large-mlx"]["run"])
    assert "mlx-community/Qwen3.6-35B-A3B-4bit" in "\n".join(tasks["models-large-mlx"]["run"])
    assert "unsloth/Qwen3.6-35B-A3B-GGUF" in tasks["models-large-gguf"]["run"]
    assert "Brooooooklyn" not in "\n".join(tasks["models-large-mlx"]["run"])
    assert tasks["models-large"]["depends"] == ["models-large-mlx", "models-large-gguf"]
