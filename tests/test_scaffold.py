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


def test_mise_exposes_baseline_and_experiment_benchmark_tasks():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "mise.toml").read_text())

    assert "bench" in config["tasks"]
    assert "bench-4b" in config["tasks"]
    assert "bench-rapid-smoke" in config["tasks"]
    assert "bench-rapid-risk" in config["tasks"]
    assert "bench-rapid-overnight" in config["tasks"]
    assert "bench-vllm-mlx-smoke" in config["tasks"]
    assert "bench-vllm-mlx-risk" in config["tasks"]
    assert "bench-vllm-mlx-combo-smoke" in config["tasks"]
    assert "bench-vllm-mlx-overnight" in config["tasks"]
    assert "bench-swiftlm-smoke" in config["tasks"]
    assert "bench-swiftlm-risk" in config["tasks"]
    assert "bench-swiftlm-longctx" in config["tasks"]
    assert "bench-swiftlm-moe" in config["tasks"]
    assert "bench-swiftlm-overnight" in config["tasks"]
    assert "bench-pmetal-smoke" in config["tasks"]
    assert "bench-large-smoke" in config["tasks"]
    assert "bench-large-full" in config["tasks"]
    assert "bench-kill" in config["tasks"]
    assert "bench-kill-dry-run" in config["tasks"]
    assert "upgrade-rapid-mlx" in config["tasks"]
    assert "upgrade-vllm-mlx" in config["tasks"]
    assert "upgrade-swiftlm" in config["tasks"]
    assert "upgrade-pmetal" in config["tasks"]
    assert "upgrade-engines" in config["tasks"]
    assert "server-versions" in config["tasks"]
    assert "models-large-mlx" in config["tasks"]
    assert "models-large" in config["tasks"]
    assert "install-swiftlm" in config["tasks"]
    assert "install-pmetal" in config["tasks"]
    assert "benchmarks.run_bench" in config["tasks"]["bench"]["run"]
    assert "benchmarks.run_experiments" in config["tasks"]["bench-rapid-smoke"]["run"]
    assert "rapid-mlx==0.6.8" in "\n".join(config["tasks"]["install-rapid-mlx"]["run"])
    assert "--upgrade rapid-mlx==0.6.8" in "\n".join(config["tasks"]["upgrade-rapid-mlx"]["run"])
    assert "--upgrade --force-reinstall git+https://github.com/waybarrios/vllm-mlx.git" in "\n".join(
        config["tasks"]["upgrade-vllm-mlx"]["run"]
    )
    assert "version('vllm-mlx')" in "\n".join(config["tasks"]["upgrade-vllm-mlx"]["run"])
    assert config["tasks"]["upgrade-engines"]["depends"] == [
        "upgrade-rapid-mlx",
        "upgrade-vllm-mlx",
        "upgrade-swiftlm",
        "upgrade-pmetal",
    ]
    assert "rapid-mlx --version" in "\n".join(config["tasks"]["server-versions"]["run"])
    assert "version('vllm-mlx')" in "\n".join(config["tasks"]["server-versions"]["run"])
    assert "pmetal --version" in "\n".join(config["tasks"]["server-versions"]["run"])
    assert "https://github.com/Epistates/pmetal.git" in "\n".join(config["tasks"]["install-pmetal"]["run"])
    assert "--features serve" in "\n".join(config["tasks"]["install-pmetal"]["run"])
    assert "CARGO_TARGET_DIR=${PMETAL_DIR}/target cargo install" in "\n".join(
        config["tasks"]["install-pmetal"]["run"]
    )
    assert "CARGO_TARGET_DIR=${PMETAL_DIR}/target cargo install" in "\n".join(
        config["tasks"]["upgrade-pmetal"]["run"]
    )
    assert config["env"]["PMETAL_COMMIT"] == "f630f4dd1e6b0ed3cb279ea4c048888e7b4f86c0"
    assert "rapid-risk" in config["tasks"]["bench-rapid-risk"]["run"]
    assert "vllm-mlx-smoke" in config["tasks"]["bench-vllm-mlx-smoke"]["run"]
    assert "vllm-mlx-risk" in config["tasks"]["bench-vllm-mlx-risk"]["run"]
    assert "vllm-mlx-combo-smoke" in config["tasks"]["bench-vllm-mlx-combo-smoke"]["run"]
    assert "swiftlm-smoke" in config["tasks"]["bench-swiftlm-smoke"]["run"]
    assert "swiftlm-risk" in config["tasks"]["bench-swiftlm-risk"]["run"]
    assert "swiftlm-longctx" in config["tasks"]["bench-swiftlm-longctx"]["run"]
    assert "swiftlm-moe" in config["tasks"]["bench-swiftlm-moe"]["run"]
    assert "swiftlm-overnight" in config["tasks"]["bench-swiftlm-overnight"]["run"]
    assert "large MLX models" in config["tasks"]["bench-swiftlm-overnight"]["description"]
    assert "pmetal-smoke" in config["tasks"]["bench-pmetal-smoke"]["run"]
    assert "large-smoke" in config["tasks"]["bench-large-smoke"]["run"]
    assert "benchmarks.kill_servers" in config["tasks"]["bench-kill"]["run"]
    assert "--dry-run" in config["tasks"]["bench-kill-dry-run"]["run"]
    assert "Brooooooklyn/Qwen3.6-27B-UD-Q4_K_XL-mlx" in "\n".join(config["tasks"]["models-large-mlx"]["run"])
    assert config["tasks"]["models-large"]["depends"] == ["models-large-mlx"]
