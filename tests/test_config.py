from pathlib import Path
from dataclasses import fields

import pytest

from benchmarks.config import ModelConfig, load_benchmark_config


def test_loads_engine_and_model_matrix():
    config = load_benchmark_config(Path("configs/engines.yml"))

    assert [engine.name for engine in config.engines] == [
        "vllm-mlx",
        "rapid-mlx",
    ]
    assert [model.name for model in config.models] == [
        "qwen3.5-4b",
        "qwen3.5-9b",
    ]
    assert [model.name for model in config.large_models] == [
        "qwen3.6-27b-mlx-4bit",
        "qwen3.6-35b-a3b-mlx-4bit",
        "gemma-4-31b-it-q4-k-m",
        "gemma-4-31b-it-bf16",
    ]
    assert [model.name for model in config.experiment_models] == [
        "gpt-oss-120b-mlx-4bit",
        "granite-4.1-30b-mxfp4",
        "deepseek-v4-flash-mxfp4",
        "kir-ai-deterministic",
        "kir-ai-qwen36-27b-mlx",
    ]
    assert config.request_defaults.max_tokens == 256
    assert config.report_root == Path("reports/benchmarks")
    assert [engine.name for engine in config.experiment_engines] == [
        "swiftlm",
        "omlx",
        "llama.cpp",
        "kir-ai-origin-main",
    ]
    assert [field.name for field in fields(ModelConfig)] == [
        "name",
        "mlx_ref",
        "context_window",
        "hf_ref",
        "gguf_ref",
        "gguf_file",
        "gguf_local_dir",
    ]


def test_engine_model_pairs_are_mlx_only():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = [(pair.engine.name, pair.model.name, pair.model_ref) for pair in config.engine_model_pairs()]

    assert ("vllm-mlx", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in pairs
    assert ("rapid-mlx", "qwen3.5-9b", "mlx-community/Qwen3.5-9B-4bit") in pairs
    assert sorted({engine for engine, _, _ in pairs}) == ["rapid-mlx", "vllm-mlx"]
    assert all(model_ref.startswith("mlx-community/") for _, _, model_ref in pairs)
    assert len(pairs) == 4


def test_experiment_engine_pairs_include_swiftlm_without_changing_baseline_pairs():
    config = load_benchmark_config(Path("configs/engines.yml"))
    baseline_pairs = [(pair.engine.name, pair.model.name) for pair in config.engine_model_pairs()]
    experiment_pairs = [(pair.engine.name, pair.model.name, pair.model_ref) for pair in config.experiment_engine_model_pairs()]

    assert ("swiftlm", "qwen3.5-4b") not in baseline_pairs
    assert ("swiftlm", "qwen3.5-9b") not in baseline_pairs
    assert ("swiftlm", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in experiment_pairs
    assert ("swiftlm", "qwen3.5-9b", "mlx-community/Qwen3.5-9B-4bit") in experiment_pairs
    assert ("vllm-mlx", "qwen3.6-27b-mlx-4bit", "mlx-community/Qwen3.6-27B-4bit") in experiment_pairs
    assert (
        "vllm-mlx",
        "qwen3.6-35b-a3b-mlx-4bit",
        "mlx-community/Qwen3.6-35B-A3B-4bit",
    ) in experiment_pairs
    assert ("swiftlm", "gemma-4-31b-it-q4-k-m", "mlx-community/gemma-4-31b-it-4bit") in experiment_pairs
    assert ("swiftlm", "gemma-4-31b-it-bf16", "mlx-community/gemma-4-31B-it-bf16") in experiment_pairs
    assert ("vllm-mlx", "gpt-oss-120b-mlx-4bit", "mlx-community/gpt-oss-120b-4bit") in experiment_pairs
    assert ("rapid-mlx", "gpt-oss-120b-mlx-4bit", "mlx-community/gpt-oss-120b-4bit") in experiment_pairs
    assert ("vllm-mlx", "granite-4.1-30b-mxfp4", "mlx-community/granite-4.1-30b-mxfp4") in experiment_pairs
    assert ("swiftlm", "granite-4.1-30b-mxfp4", "mlx-community/granite-4.1-30b-mxfp4") in experiment_pairs
    assert ("vllm-mlx", "deepseek-v4-flash-mxfp4", "mlx-community/DeepSeek-V4-Flash-mxfp4") in experiment_pairs
    assert ("rapid-mlx", "deepseek-v4-flash-mxfp4", "mlx-community/DeepSeek-V4-Flash-mxfp4") in experiment_pairs
    assert ("omlx", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in experiment_pairs
    assert ("omlx", "qwen3.6-35b-a3b-mlx-4bit", "mlx-community/Qwen3.6-35B-A3B-4bit") in experiment_pairs
    assert (
        "llama.cpp",
        "qwen3.6-35b-a3b-mlx-4bit",
        "unsloth/Qwen3.6-35B-A3B-GGUF",
    ) in experiment_pairs
    assert (
        "llama.cpp",
        "gpt-oss-120b-mlx-4bit",
        "ggml-org/gpt-oss-120b-GGUF",
    ) in experiment_pairs
    assert ("kir-ai-origin-main", "kir-ai-deterministic", "local-qwen36") in experiment_pairs
    assert ("kir-ai-origin-main", "kir-ai-qwen36-27b-mlx", "local-qwen36-27b") in experiment_pairs
    assert not any("Brooooooklyn" in model_ref for _, _, model_ref in experiment_pairs)
    assert sorted({engine for engine, _, _ in experiment_pairs}) == [
        "kir-ai-origin-main",
        "llama.cpp",
        "omlx",
        "rapid-mlx",
        "swiftlm",
        "vllm-mlx",
    ]
    assert len(experiment_pairs) == 40


def test_large_model_refs_match_requested_mlx_artifacts():
    config = load_benchmark_config(Path("configs/engines.yml"))
    by_name = {model.name: model for model in config.large_models}

    assert by_name["qwen3.6-27b-mlx-4bit"].mlx_ref == "mlx-community/Qwen3.6-27B-4bit"
    assert by_name["qwen3.6-35b-a3b-mlx-4bit"].mlx_ref == "mlx-community/Qwen3.6-35B-A3B-4bit"
    assert by_name["qwen3.6-35b-a3b-mlx-4bit"].gguf_ref == "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert by_name["qwen3.6-35b-a3b-mlx-4bit"].gguf_file == "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    assert by_name["gemma-4-31b-it-q4-k-m"].mlx_ref == "mlx-community/gemma-4-31b-it-4bit"
    assert by_name["gemma-4-31b-it-bf16"].mlx_ref == "mlx-community/gemma-4-31B-it-bf16"

    experiment_by_name = {model.name: model for model in config.experiment_models}
    gpt_oss = experiment_by_name["gpt-oss-120b-mlx-4bit"]
    assert gpt_oss.mlx_ref == "mlx-community/gpt-oss-120b-4bit"
    assert gpt_oss.gguf_ref == "ggml-org/gpt-oss-120b-GGUF"
    assert gpt_oss.gguf_file == "gpt-oss-120b-mxfp4-00001-of-00003.gguf"
    assert gpt_oss.context_window == 131072
    granite_mxfp4 = experiment_by_name["granite-4.1-30b-mxfp4"]
    assert granite_mxfp4.mlx_ref == "mlx-community/granite-4.1-30b-mxfp4"
    assert granite_mxfp4.context_window == 131072
    deepseek_v4 = experiment_by_name["deepseek-v4-flash-mxfp4"]
    assert deepseek_v4.mlx_ref == "mlx-community/DeepSeek-V4-Flash-mxfp4"
    assert deepseek_v4.context_window == 131072
    kir_ai = experiment_by_name["kir-ai-deterministic"]
    assert kir_ai.hf_ref == "local-qwen36"
    assert kir_ai.context_window == 8192
    kir_ai_mlx = experiment_by_name["kir-ai-qwen36-27b-mlx"]
    assert kir_ai_mlx.hf_ref == "local-qwen36-27b"
    assert kir_ai_mlx.context_window == 32768


def test_active_config_files_do_not_reference_brooooooklyn_artifacts():
    root = Path(__file__).resolve().parents[1]
    active_paths = [
        root / "configs" / "engines.yml",
        root / "configs" / "experiments.yml",
        root / "mise.toml",
        root / "README.md",
    ]

    for path in active_paths:
        assert "Brooooooklyn" not in path.read_text()


def test_rapid_mlx_qwen35_uses_hermes_tool_parser():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.engines if engine.name == "rapid-mlx")
    model = config.models[0]
    command = engine.command(host=config.host, model=model)

    assert "--enable-auto-tool-choice" in command
    assert "--tool-call-parser" in command
    assert "hermes" in command
    assert "qwen3_xml" not in command


def test_swiftlm_experiment_engine_command_uses_openai_server_flags():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = config.experiment_engines[0]
    model = config.models[0]
    command = engine.command(host=config.host, model=model)

    assert engine.name == "swiftlm"
    assert engine.cwd == Path(".cache/swiftlm/SwiftLM/.build/release")
    assert command[:2] == [".cache/swiftlm/SwiftLM/.build/release/SwiftLM", "--model"]
    assert model.mlx_ref in command
    assert "--host" in command
    assert "--port" in command
    assert "8014" in command


def test_omlx_experiment_engine_discovers_models_from_hf_cache_and_uses_repo_basename_as_served_model():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.experiment_engines if engine.name == "omlx")
    model = next(model for model in config.large_models if model.name == "qwen3.6-35b-a3b-mlx-4bit")
    served_model = engine.served_model_name(model, profile="omlx-qwen-a3b-ssd-cache-ctx-135k")
    command = engine.command(host=config.host, model=model, served_model=served_model)

    assert served_model == "Qwen3.6-35B-A3B-4bit"
    assert command[:3] == [".venvs/omlx/bin/omlx", "serve", "--model-dir"]
    assert ".cache/huggingface/hub" in command
    assert "--base-path" in command
    assert "--max-process-memory" in command
    assert "8016" in command


def test_llamacpp_experiment_engine_uses_local_gguf_path_and_flash_attention_flags():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.experiment_engines if engine.name == "llama.cpp")
    model = next(model for model in config.large_models if model.name == "qwen3.6-35b-a3b-mlx-4bit")
    command = engine.command(host=config.host, model=model)

    assert engine.kind == "gguf"
    assert command[:2] == [".cache/llama.cpp/build/bin/llama-server", "--model"]
    assert ".cache/gguf/qwen3.6-35b-a3b-ud-q4-k-xl/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" in command
    assert "--flash-attn" in command
    assert command[command.index("--flash-attn") + 1] == "on"
    assert "--jinja" in command
    assert command[command.index("--reasoning") + 1] == "off"
    assert "--chat-template-kwargs" not in command
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "q8_0"
    assert command[command.index("--alias") + 1] == "llama.cpp-qwen3.6-35b-a3b-mlx-4bit"
    assert command[command.index("--ctx-size") + 1] == "32768"


def test_baseline_engines_use_engine_specific_proxy_normalization():
    config = load_benchmark_config(Path("configs/engines.yml"))
    by_name = {engine.name: engine for engine in config.engines}

    assert by_name["vllm-mlx"].normalize_message_content is False
    assert by_name["vllm-mlx"].normalize_system_messages is False
    assert by_name["rapid-mlx"].normalize_message_content is True
    assert by_name["rapid-mlx"].normalize_system_messages is True


def test_kir_ai_origin_main_experiment_engine_runs_from_origin_main_export():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.experiment_engines if engine.name == "kir-ai-origin-main")
    model = next(model for model in config.experiment_models if model.name == "kir-ai-deterministic")
    command = engine.command(host=config.host, model=model)

    assert engine.kind == "hf"
    assert engine.normalize_message_content is True
    assert engine.normalize_system_messages is True
    assert engine.served_model_name(model, profile="kir-ai-deterministic-smoke") == "local-qwen36"
    assert command[:4] == [".venvs/bench/bin/python", "-m", "benchmarks.kir_ai_origin", "serve"]
    assert "--source-repo" in command
    assert "../kir-ai" in command
    assert "--revision" in command
    assert "origin/main" in command
    assert "--workspace" in command
    assert ".cache/kir-ai/origin-main" in command
    assert "--addr" in command
    assert "127.0.0.1:8021" in command
    assert command[command.index("--model-id") + 1] == "local-qwen36"
    assert "--deterministic-test-backend" not in command


def test_port_collision_raises_value_error(tmp_path: Path):
    config_yaml = tmp_path / "engines.yml"
    config_yaml.write_text(
        """
report_root: reports/benchmarks
host: "127.0.0.1"
request_defaults:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 256
  timeout_seconds: 120
models:
  - name: test-model
    mlx_ref: test/model
    context_window: 4096
engines:
  - name: engine-a
    kind: mlx
    port: 9001
    proxy_port: 9101
    executable: /bin/a
    args: []
  - name: engine-b
    kind: mlx
    port: 9001
    proxy_port: 9102
    executable: /bin/b
    args: []
"""
    )

    with pytest.raises(ValueError, match="Port collision"):
        load_benchmark_config(config_yaml)


def test_proxy_port_collision_raises_value_error(tmp_path: Path):
    config_yaml = tmp_path / "engines.yml"
    config_yaml.write_text(
        """
report_root: reports/benchmarks
host: "127.0.0.1"
request_defaults:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 256
  timeout_seconds: 120
models:
  - name: test-model
    mlx_ref: test/model
    context_window: 4096
engines:
  - name: engine-a
    kind: mlx
    port: 9001
    proxy_port: 9101
    executable: /bin/a
    args: []
  - name: engine-b
    kind: mlx
    port: 9002
    proxy_port: 9101
    executable: /bin/b
    args: []
"""
    )

    with pytest.raises(ValueError, match="Port collision"):
        load_benchmark_config(config_yaml)
