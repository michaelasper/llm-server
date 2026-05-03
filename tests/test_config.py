from pathlib import Path

from benchmarks.config import load_benchmark_config


def test_loads_engine_and_model_matrix():
    config = load_benchmark_config(Path("configs/engines.yml"))

    assert [engine.name for engine in config.engines] == [
        "vllm-mlx",
        "rapid-mlx",
        "llama-cpp",
    ]
    assert [model.name for model in config.models] == [
        "qwen3.5-4b",
        "qwen3.5-9b",
    ]
    assert config.request_defaults.max_tokens == 256
    assert config.report_root == Path("reports/benchmarks")


def test_engine_model_pairs_skip_unsupported_formats():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = [(pair.engine.name, pair.model.name, pair.model_ref) for pair in config.engine_model_pairs()]

    assert ("vllm-mlx", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in pairs
    assert ("rapid-mlx", "qwen3.5-9b", "mlx-community/Qwen3.5-9B-4bit") in pairs
    assert (
        "llama-cpp",
        "qwen3.5-4b",
        "models/gguf/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_1.gguf",
    ) in pairs
    assert len(pairs) == 6


def test_llama_cpp_reasoning_flag_stays_string_off():
    config = load_benchmark_config(Path("configs/engines.yml"))
    engine = next(engine for engine in config.engines if engine.name == "llama-cpp")
    model = config.models[0]
    command = engine.command(host=config.host, model=model)

    assert "--reasoning" in command
    assert "off" in command
    assert "False" not in command
