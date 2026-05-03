from pathlib import Path

from benchmarks.omp_tasks import create_task_workspace, validate_task


def test_read_value_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("read_value", tmp_path)
    assert (workspace / "secret.txt").read_text().strip() == "LOCAL_BENCH_VALUE=delta-42"
    result = validate_task("read_value", workspace, "The value is delta-42.")
    assert result["ok"] is True


def test_edit_file_validator_detects_fixed_typo(tmp_path: Path):
    workspace = create_task_workspace("edit_file", tmp_path)
    (workspace / "note.txt").write_text("The benchmark is reliable.\n")
    result = validate_task("edit_file", workspace, "Fixed.")
    assert result["ok"] is True


def test_snake_validator_requires_files(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert "index.html" in result["missing_files"]


def test_fix_test_validator_accepts_static_add_fix(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is True


def test_fix_test_validator_rejects_non_static_solution(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text(
        "import os\n\n\ndef add(a, b):\n    os.system('echo unsafe')\n    return a + b\n"
    )
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is False
    assert result["static_ok"] is False


def test_fix_test_validator_rejects_unexpected_python_file(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    (workspace / "helper.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is False
    assert result["static_ok"] is False
    assert result["unexpected_python_files"] == ["helper.py"]
