from pathlib import Path

from benchmarks.omp_tasks import create_task_workspace, prompt_for_task, validate_task


def write_minimal_snake(workspace: Path) -> None:
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
const board = document.getElementById('game-board');
const scoreElement = document.getElementById('score');
const restartButton = document.getElementById('restart');
let snake = [{ x: 10, y: 10 }];
let food = { x: 1, y: 1 };
let score = 0;
let gameOver = false;

function placeFood() {
    food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
}

function updateScore() {
    scoreElement.textContent = String(score);
}

function checkCollision() {
    const head = snake[0];
    if (head.x < 0 || head.y < 0 || head.x >= 20 || head.y >= 20) {
        gameOver = true;
    }
}

function gameLoop() {
    checkCollision();
    updateScore();
}

document.addEventListener('keydown', event => event.preventDefault());
restartButton.addEventListener('click', () => {
    gameOver = false;
    score = 0;
});
setInterval(gameLoop, 100);
placeFood();
"""
    )


def test_read_value_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("read_value", tmp_path)
    assert (workspace / "secret.txt").read_text().strip() == "LOCAL_BENCH_VALUE=delta-42"
    result = validate_task("read_value", workspace, "The value is delta-42.")
    assert result["ok"] is True


def test_read_json_value_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("read_json_value", tmp_path)
    assert "target" in (workspace / "config.json").read_text()
    result = validate_task("read_json_value", workspace, "The nested value is orchid-17.")
    assert result["ok"] is True


def test_read_code_value_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("read_code_value", tmp_path)

    assert "FEATURE_GATE_TOKEN" in (workspace / "src" / "config.py").read_text()
    result = validate_task("read_code_value", workspace, "cobalt-29")

    assert result["ok"] is True


def test_read_code_body_value_prompt_mentions_raw_selector(tmp_path: Path):
    workspace = create_task_workspace("read_code_body_value", tmp_path)
    prompt = prompt_for_task("read_code_body_value")

    assert "pipeline.py:raw" in prompt
    assert "build_pipeline_marker" in (workspace / "src" / "pipeline.py").read_text()
    result = validate_task("read_code_body_value", workspace, "aurora-91")

    assert result["ok"] is True


def test_state_tracking_log_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("state_tracking_log", tmp_path)
    prompt = prompt_for_task("state_tracking_log")

    assert "workflow_events.log" in prompt
    assert "001 set phase=implementation" in (workspace / "workflow_events.log").read_text()
    result = validate_task(
        "state_tracking_log",
        workspace,
        "owner=leo phase=review priority=high blockers=deploy,tests",
    )

    assert result["ok"] is True


def test_state_tracking_log_accepts_equivalent_blocker_order(tmp_path: Path):
    workspace = create_task_workspace("state_tracking_log", tmp_path)
    result = validate_task(
        "state_tracking_log",
        workspace,
        "owner=leo, phase=review, priority=high, blockers=[tests,deploy]",
    )

    assert result["ok"] is True
    assert result["state"]["blockers"] == ["deploy", "tests"]


def test_agentic_sequence_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("agentic_sequence", tmp_path)
    prompt = prompt_for_task("agentic_sequence")

    assert "one session" in prompt
    assert "FEATURE_GATE_TOKEN" in (workspace / "src" / "config.py").read_text()
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 90\n"
        "MAX_RETRIES = 3\n"
    )
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task(
        "agentic_sequence",
        workspace,
        "token=cobalt-29\nstate=owner=leo phase=review priority=high blockers=deploy,tests\nsum=18\npytest=passed",
        parsed={"tool_names": ["read", "bash", "edit"]},
    )

    assert result["ok"] is True


def test_agentic_sequence_accepts_reversed_final_blocker_order(tmp_path: Path):
    workspace = create_task_workspace("agentic_sequence", tmp_path)
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 90\n"
        "MAX_RETRIES = 3\n"
    )
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task(
        "agentic_sequence",
        workspace,
        "token=cobalt-29, state=owner=leo,phase=review,priority=high,blockers=tests,deploy, sum=18, pytest=passed",
        parsed={"tool_names": ["read", "bash", "edit"]},
    )

    assert result["ok"] is True
    assert result["state"]["blockers"] == ["deploy", "tests"]


def test_agentic_sequence_rejects_stale_blockers(tmp_path: Path):
    workspace = create_task_workspace("agentic_sequence", tmp_path)
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 90\n"
        "MAX_RETRIES = 3\n"
    )
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task(
        "agentic_sequence",
        workspace,
        "token=cobalt-29, state=owner=leo phase=review priority=high blockers=cache,tests,deploy, sum=18, pytest=passed",
        parsed={"tool_names": ["read", "bash", "edit"]},
    )

    assert result["ok"] is False
    assert result["state"]["blockers_ok"] is False


def test_grep_multi_symbol_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("grep_multi_symbol", tmp_path)
    result = validate_task("grep_multi_symbol", workspace, "src/services/target_service.py")
    assert result["ok"] is True


def test_bash_filter_count_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("bash_filter_count", tmp_path)
    result = validate_task("bash_filter_count", workspace, "3", parsed={"tool_names": ["bash"]})
    assert result["ok"] is True


def test_bash_fact_is_semantic_sum_without_required_shell_tool(tmp_path: Path):
    workspace = create_task_workspace("bash_fact", tmp_path)
    result = validate_task("bash_fact", workspace, "18", parsed={"tool_names": ["read"]})
    assert result["ok"] is True
    assert "missing_required_tools" not in result


def test_bash_sum_required_is_legacy_semantic_sum_without_required_shell_tool(tmp_path: Path):
    workspace = create_task_workspace("bash_sum_required", tmp_path)

    result = validate_task("bash_sum_required", workspace, "18", parsed={"tool_names": ["read"]})

    assert result["ok"] is True
    assert "missing_required_tools" not in result


def test_bash_filter_count_prompt_uses_allowed_shell_counting_command():
    prompt = prompt_for_task("bash_filter_count")

    assert "python -c" in prompt
    assert "grep" not in prompt.lower()
    assert "rg" not in prompt.lower()


def test_edit_file_validator_detects_fixed_typo(tmp_path: Path):
    workspace = create_task_workspace("edit_file", tmp_path)
    (workspace / "note.txt").write_text("The benchmark is reliable.\n")
    result = validate_task("edit_file", workspace, "Fixed.")
    assert result["ok"] is True


def test_edit_file_validator_accepts_fixed_typo_without_trailing_newline(tmp_path: Path):
    workspace = create_task_workspace("edit_file", tmp_path)
    (workspace / "note.txt").write_text("The benchmark is reliable.")
    result = validate_task("edit_file", workspace, "Fixed.")
    assert result["ok"] is True


def test_edit_json_validator_accepts_single_field_update(tmp_path: Path):
    workspace = create_task_workspace("edit_json", tmp_path)
    (workspace / "settings.json").write_text('{"mode":"accurate","retry_count":3,"nested":{"enabled":true}}\n')
    result = validate_task("edit_json", workspace, "Updated retry_count.")
    assert result["ok"] is True


def test_edit_json_validator_rejects_invalid_json(tmp_path: Path):
    workspace = create_task_workspace("edit_json", tmp_path)
    (workspace / "settings.json").write_text('{"mode":"accurate","retry_count":3\n')
    result = validate_task("edit_json", workspace, "Updated retry_count.")
    assert result["ok"] is False
    assert "error" in result


def test_edit_code_constant_validator_accepts_single_constant_update(tmp_path: Path):
    workspace = create_task_workspace("edit_code_constant", tmp_path)
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 90\n"
        "MAX_RETRIES = 3\n"
    )

    result = validate_task("edit_code_constant", workspace, "Updated timeout.")

    assert result["ok"] is True


def test_edit_code_constant_validator_rejects_other_semantic_change(tmp_path: Path):
    workspace = create_task_workspace("edit_code_constant", tmp_path)
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 90\n"
        "MAX_RETRIES = 4\n"
    )

    result = validate_task("edit_code_constant", workspace, "Updated timeout.")

    assert result["ok"] is False
    assert result["constants"]["MAX_RETRIES"] == 4


def test_run_passing_test_validator_requires_tests_remain_unchanged(tmp_path: Path):
    workspace = create_task_workspace("run_passing_test", tmp_path)
    result = validate_task("run_passing_test", workspace, "pytest passed")
    assert result["ok"] is True

    (workspace / "test_calculator.py").write_text("def test_nothing():\n    assert True\n")
    changed = validate_task("run_passing_test", workspace, "pytest passed")
    assert changed["ok"] is False
    assert changed["static_ok"] is False


def test_fix_test_minimal_validator_accepts_calculator_fix(tmp_path: Path):
    workspace = create_task_workspace("fix_test_minimal", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test_minimal", workspace, "pytest passed")
    assert result["ok"] is True


def test_deep_config_repair_validator_accepts_retry_policy_fix(tmp_path: Path):
    workspace = create_task_workspace("deep_config_repair_96k", tmp_path)
    (workspace / "app" / "settings.py").write_text(
        'ENVIRONMENT = "production"\n'
        "RETRY_LIMIT = 5\n"
        "BACKOFF_SECONDS = 2\n"
    )

    result = validate_task("deep_config_repair_96k", workspace, "pytest passed", parsed={"tool_names": ["bash"]})

    assert result["ok"] is True
    assert result["retry_limit_static_ok"] is True


def test_repo_config_repair_fixture_keeps_policy_in_workspace_files(tmp_path: Path):
    workspace = create_task_workspace("repo_config_repair", tmp_path)
    (workspace / "app" / "settings.py").write_text(
        'ENVIRONMENT = "production"\n'
        "RETRY_LIMIT = 5\n"
        "BACKOFF_SECONDS = 2\n"
    )

    result = validate_task("repo_config_repair", workspace, "pytest passed", parsed={"tool_names": ["read", "bash"]})

    assert "RETRY_LIMIT must be exactly 5" in (workspace / "docs" / "ops" / "production.md").read_text()
    assert (workspace / "docs" / "archive" / "legacy_retry.md").is_file()
    assert result["ok"] is True


def test_deep_config_repair_prompt_carries_late_policy():
    prompt = prompt_for_task("deep_config_repair_96k")

    assert "DECISIVE_PRODUCTION_POLICY" in prompt
    assert "RETRY_LIMIT must be exactly 5" in prompt
    assert len(prompt.split()) > 90_000


def test_snake_validator_requires_files(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert "index.html" in result["missing_files"]


def test_snake_validator_accepts_static_local_implementation(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    write_minimal_snake(workspace)
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is True


def test_snake_validator_rejects_comment_only_javascript(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
// snake food score keydown gameOver restart
// document.addEventListener('keydown', () => {});
// restartButton.addEventListener('click', () => {});
// scoreElement.textContent = score;
// food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
// setInterval(gameLoop, 100);
// if (head.x < 0) { gameOver = true; }
"""
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["js_signals"]["keydown_listener"] is False


def test_snake_validator_rejects_string_only_implementation_snippets(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
let snake = [];
let food = {};
let score = 0;
let gameOver = false;
const restartButton = document.getElementById('restart');
const fakeImplementation = `
document.addEventListener('keydown', event => event.preventDefault());
restartButton.addEventListener('click', () => {});
scoreElement.textContent = score;
food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
setInterval(gameLoop, 100);
if (head.x < 0) { gameOver = true; }
`;
"""
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["js_signals"]["keydown_listener"] is False
    assert result["js_signals"]["game_loop"] is False


def test_snake_validator_rejects_external_network_assets(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    write_minimal_snake(workspace)
    (workspace / "index.html").write_text(
        '<link rel="stylesheet" href="https://cdn.example.com/snake.css">'
        '<script src="//cdn.example.com/snake.js"></script>'
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["external_assets"]


def test_create_task_workspace_removes_stale_files(tmp_path: Path):
    workspace = create_task_workspace("read_value", tmp_path)
    (workspace / "stale.txt").write_text("old data\n")
    recreated = create_task_workspace("read_value", tmp_path)
    assert recreated == workspace
    assert not (workspace / "stale.txt").exists()
    assert (workspace / "secret.txt").read_text().strip() == "LOCAL_BENCH_VALUE=delta-42"


def test_fix_test_validator_accepts_static_add_fix(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is True


def test_fix_test_validator_accepts_success_without_pass_word(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "all tests succeeded")
    assert result["ok"] is True
    assert result["final_text"] == "all tests succeeded"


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
