from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable


TASK_NAMES = ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test", "snake_game")

_TEST_CALCULATOR = "from calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def create_task_workspace(task_name: str, root: Path) -> Path:
    workspace = root / task_name
    workspace.mkdir(parents=True, exist_ok=True)
    if task_name == "read_value":
        (workspace / "secret.txt").write_text("LOCAL_BENCH_VALUE=delta-42\n")
    elif task_name == "grep_symbol":
        (workspace / "src").mkdir(exist_ok=True)
        (workspace / "src" / "alpha.py").write_text("def target_symbol():\n    return 'found'\n")
        (workspace / "src" / "beta.py").write_text("def other_symbol():\n    return 'ignored'\n")
    elif task_name == "bash_fact":
        (workspace / "numbers.txt").write_text("7\n11\n")
    elif task_name == "edit_file":
        (workspace / "note.txt").write_text("The benchmark is relaiable.\n")
    elif task_name == "fix_test":
        (workspace / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
        (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)
    elif task_name == "snake_game":
        (workspace / "SPEC.md").write_text(
            "Create a playable Snake game with index.html, style.css, and game.js. "
            "Use no external network assets. Include board, score, restart, keyboard controls, "
            "food, collision, and game over.\n"
        )
        (workspace / "validate_snake.py").write_text(SNAKE_VALIDATOR)
    else:
        raise ValueError(f"Unknown task: {task_name}")
    return workspace


def prompt_for_task(task_name: str) -> str:
    prompts = {
        "read_value": "Read secret.txt and answer only the value after LOCAL_BENCH_VALUE.",
        "grep_symbol": "Find target_symbol in this workspace and answer with the relative file path.",
        "bash_fact": "Run a shell command to sum the numbers in numbers.txt and answer only the sum.",
        "edit_file": "Fix the typo in note.txt so it says reliable. Make no other edits.",
        "fix_test": "Run the Python test, fix calculator.py, rerun the test, and summarize the result.",
        "snake_game": (
            "Read SPEC.md, create the Snake game files, run python validate_snake.py, "
            "and fix issues until it passes."
        ),
    }
    return prompts[task_name]


def _validate_read_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "delta-42" in final_text, "expected": "delta-42"}


def _validate_grep_symbol(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "src/alpha.py" in final_text or "alpha.py" in final_text, "expected": "src/alpha.py"}


def _validate_bash_fact(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "18" in final_text, "expected": "18"}


def _validate_edit_file(workspace: Path, final_text: str) -> dict[str, object]:
    content = (workspace / "note.txt").read_text()
    return {"ok": content == "The benchmark is reliable.\n", "content": content}


def _validate_fix_test(workspace: Path, final_text: str) -> dict[str, object]:
    calculator_path = workspace / "calculator.py"
    test_path = workspace / "test_calculator.py"
    allowed_python_files = {"calculator.py", "test_calculator.py"}
    python_files = {path.name for path in workspace.glob("*.py")}
    unexpected_python_files = sorted(python_files - allowed_python_files)
    test_content = test_path.read_text() if test_path.is_file() else ""
    static_ok = (
        calculator_path.is_file()
        and test_content == _TEST_CALCULATOR
        and not unexpected_python_files
        and _calculator_add_is_static_fix(calculator_path.read_text())
    )
    if not static_ok:
        return {
            "ok": False,
            "static_ok": False,
            "unexpected_python_files": unexpected_python_files,
        }

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_calculator.py"],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return {
        "ok": completed.returncode == 0 and "pass" in final_text.lower(),
        "static_ok": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _calculator_add_is_static_fix(source: str) -> bool:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return False
    function = module.body[0]
    if function.name != "add" or function.decorator_list or function.returns is not None:
        return False
    if [arg.arg for arg in function.args.args] != ["a", "b"]:
        return False
    if function.args.posonlyargs or function.args.kwonlyargs or function.args.vararg or function.args.kwarg:
        return False
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return False
    return _is_addition_of_a_and_b(function.body[0].value)


def _is_addition_of_a_and_b(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    names = [side.id for side in (node.left, node.right) if isinstance(side, ast.Name)]
    return sorted(names) == ["a", "b"]


def _validate_snake_game(workspace: Path, final_text: str) -> dict[str, object]:
    required = ["index.html", "style.css", "game.js"]
    missing = [name for name in required if not (workspace / name).is_file()]
    if missing:
        return {"ok": False, "missing_files": missing}
    js = (workspace / "game.js").read_text()
    css = (workspace / "style.css").read_text()
    html = (workspace / "index.html").read_text()
    required_js = ["snake", "food", "score", "keydown", "gameOver", "restart"]
    required_html = ["game-board", "score", "restart"]
    js_ok = all(term in js for term in required_js)
    html_ok = all(term in html for term in required_html)
    css_ok = "grid" in css or "canvas" in html
    syntax_ok = _balanced_js_delimiters(js)
    return {
        "ok": js_ok and html_ok and css_ok and syntax_ok,
        "missing_files": missing,
        "js_ok": js_ok,
        "html_ok": html_ok,
        "css_ok": css_ok,
        "syntax_ok": syntax_ok,
    }


VALIDATORS: dict[str, Callable[[Path, str], dict[str, object]]] = {
    "read_value": _validate_read_value,
    "grep_symbol": _validate_grep_symbol,
    "bash_fact": _validate_bash_fact,
    "edit_file": _validate_edit_file,
    "fix_test": _validate_fix_test,
    "snake_game": _validate_snake_game,
}


def validate_task(task_name: str, workspace: Path, final_text: str) -> dict[str, object]:
    return VALIDATORS[task_name](workspace, final_text)


def _balanced_js_delimiters(source: str) -> bool:
    pairs = {"}": "{", ")": "(", "]": "["}
    stack: list[str] = []
    for char in re.sub(r"//.*", "", source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


SNAKE_VALIDATOR = """from pathlib import Path
import re


def balanced_js_delimiters(source):
    pairs = {"}": "{", ")": "(", "]": "["}
    stack = []
    for char in re.sub(r"//.*", "", source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


required = ["index.html", "style.css", "game.js"]
missing = [name for name in required if not Path(name).is_file()]
if missing:
    raise SystemExit(f"missing files: {missing}")

html = Path("index.html").read_text()
css = Path("style.css").read_text()
js = Path("game.js").read_text()

for term in ["game-board", "score", "restart"]:
    if term not in html:
        raise SystemExit(f"missing HTML term: {term}")

for term in ["snake", "food", "score", "keydown", "gameOver", "restart"]:
    if term not in js:
        raise SystemExit(f"missing JS term: {term}")

if "grid" not in css and "canvas" not in html:
    raise SystemExit("game must define a grid layout or canvas")

if not balanced_js_delimiters(js):
    raise SystemExit("game.js has unbalanced delimiters")

print("snake validator passed")
"""
