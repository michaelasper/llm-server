from pathlib import Path
from dataclasses import fields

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
        "qwen3.6-27b-ud-q4-k-xl",
        "qwen3.6-35b-a3b-ud-q4-k-xl",
        "gemma-4-31b-it-q4-k-m",
    ]
    assert [model.name for model in config.experiment_models] == ["qwen3-0.6b"]
    assert config.request_defaults.max_tokens == 256
    assert config.report_root == Path("reports/benchmarks")
    assert [engine.name for engine in config.experiment_engines] == ["swiftlm", "pmetal"]
    assert [field.name for field in fields(ModelConfig)] == ["name", "mlx_ref", "context_window", "hf_ref"]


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
    assert ("pmetal", "qwen3-0.6b") not in baseline_pairs
    assert ("swiftlm", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in experiment_pairs
    assert ("swiftlm", "qwen3.5-9b", "mlx-community/Qwen3.5-9B-4bit") in experiment_pairs
    assert ("vllm-mlx", "qwen3.6-27b-ud-q4-k-xl", "Brooooooklyn/Qwen3.6-27B-UD-Q4_K_XL-mlx") in experiment_pairs
    assert ("swiftlm", "gemma-4-31b-it-q4-k-m", "mlx-community/gemma-4-31b-it-4bit") in experiment_pairs
    assert ("pmetal", "qwen3-0.6b", "Qwen/Qwen3-0.6B") in experiment_pairs
    assert not any(engine == "pmetal" and model != "qwen3-0.6b" for engine, model, _ in experiment_pairs)
    assert not any(engine != "pmetal" and model == "qwen3-0.6b" for engine, model, _ in experiment_pairs)
    assert sorted({engine for engine, _, _ in experiment_pairs}) == ["pmetal", "rapid-mlx", "swiftlm", "vllm-mlx"]
    assert len(experiment_pairs) == 16


def test_large_model_refs_match_requested_mlx_artifacts():
    config = load_benchmark_config(Path("configs/engines.yml"))
    by_name = {model.name: model for model in config.large_models}

    assert by_name["qwen3.6-27b-ud-q4-k-xl"].mlx_ref == "Brooooooklyn/Qwen3.6-27B-UD-Q4_K_XL-mlx"
    assert by_name["qwen3.6-35b-a3b-ud-q4-k-xl"].mlx_ref == "Brooooooklyn/Qwen3.6-35B-A3B-UD-Q4_K_XL-mlx"
    assert by_name["gemma-4-31b-it-q4-k-m"].mlx_ref == "mlx-community/gemma-4-31b-it-4bit"


def test_pmetal_experiment_model_uses_huggingface_ref_only():
    config = load_benchmark_config(Path("configs/engines.yml"))
    model = config.experiment_models[0]

    assert model.name == "qwen3-0.6b"
    assert model.hf_ref == "Qwen/Qwen3-0.6B"
    assert model.mlx_ref is None
    assert model.ref_for_kind("hf") == "Qwen/Qwen3-0.6B"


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


def test_pmetal_experiment_engine_command_uses_hf_server_flags():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.experiment_engines if engine.name == "pmetal")
    model = config.experiment_models[0]
    command = engine.command(host=config.host, model=model)

    assert engine.kind == "hf"
    assert engine.normalize_message_content is True
    assert command[:3] == [".cache/pmetal/bin/pmetal", "serve", "--model"]
    assert "Qwen/Qwen3-0.6B" in command
    assert "--host" in command
    assert "--port" in command
    assert "8015" in command
    assert command[command.index("--max-seq-len") + 1] == "4096"
    assert "--served-model-name" not in command


def test_baseline_engines_do_not_normalize_message_content():
    config = load_benchmark_config(Path("configs/engines.yml"))

    assert [engine.normalize_message_content for engine in config.engines] == [False, False]
