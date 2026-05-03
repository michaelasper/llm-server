from pathlib import Path

from benchmarks.omp_tasks import create_task_workspace, validate_task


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
