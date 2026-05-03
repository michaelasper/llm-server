from pathlib import Path
import tomllib


def test_project_scaffold_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "mise.toml").is_file()
    assert (root / "pyproject.toml").is_file()
    assert (root / "benchmarks" / "__init__.py").is_file()


def test_package_discovery_only_includes_benchmark_package():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())

    assert config["tool"]["setuptools"]["packages"]["find"]["include"] == ["benchmarks*"]
