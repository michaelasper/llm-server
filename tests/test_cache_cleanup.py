from pathlib import Path

import pytest

from benchmarks.cache_cleanup import clean_engine_caches


def test_clean_engine_caches_removes_generated_engine_cache_only(tmp_path: Path):
    engine_cache = tmp_path / ".cache" / "engines" / "vllm-profile"
    model_cache = tmp_path / ".cache" / "huggingface" / "hub" / "model"
    engine_cache.mkdir(parents=True)
    model_cache.mkdir(parents=True)
    (engine_cache / "kv.bin").write_text("cache")
    (model_cache / "weights.safetensors").write_text("weights")

    result = clean_engine_caches(tmp_path)

    assert result["ok"] is True
    assert result["removed_count"] == 1
    assert not engine_cache.exists()
    assert (model_cache / "weights.safetensors").read_text() == "weights"


def test_clean_engine_caches_preserves_omlx_model_settings(tmp_path: Path):
    base_path = tmp_path / ".cache" / "engines" / "omlx-gemma-ctx-32k"
    settings_path = base_path / "model_settings.json"
    generated_cache = base_path / "ssd" / "block.bin"
    generated_cache.parent.mkdir(parents=True)
    settings_path.write_text('{"version": 1}\n')
    generated_cache.write_text("cache")
    (base_path / "settings.json").write_text("{}\n")

    result = clean_engine_caches(tmp_path, preserve_paths=[settings_path])

    assert result["ok"] is True
    assert settings_path.read_text() == '{"version": 1}\n'
    assert not generated_cache.exists()
    assert not (base_path / "settings.json").exists()
    assert result["preserved"] == [str(settings_path)]


def test_clean_engine_caches_rejects_preserve_paths_outside_engine_cache(tmp_path: Path):
    outside = tmp_path / ".cache" / "huggingface" / "hub" / "model"
    outside.mkdir(parents=True)

    with pytest.raises(ValueError, match="preserve path outside engine cache"):
        clean_engine_caches(tmp_path, preserve_paths=[outside])
