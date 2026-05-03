from pathlib import Path


def test_project_scaffold_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "mise.toml").is_file()
    assert (root / "pyproject.toml").is_file()
    assert (root / "benchmarks" / "__init__.py").is_file()
