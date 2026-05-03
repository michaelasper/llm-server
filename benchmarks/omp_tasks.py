from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable


TASK_NAMES = ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test", "snake_game")

_TEST_CALCULATOR = "from calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def create_task_workspace(task_name: str, root: Path) -> Path:
    workspace = root / task_name
    if workspace.exists():
        shutil.rmtree(workspace)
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
            "final_text": final_text,
        }

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_calculator.py"],
        cwd=workspace,
        capture_output=True,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        text=True,
        timeout=5,
        check=False,
    )
    return {
        "ok": completed.returncode == 0,
        "static_ok": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "final_text": final_text,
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
    external_assets = _external_asset_refs(html, css, js)
    required_html = ["game-board", "score", "restart"]
    js_signals = _snake_js_signals(js)
    js_ok = all(js_signals.values())
    html_ok = all(term in html for term in required_html)
    css_ok = "grid" in css or "canvas" in html
    syntax_ok = _balanced_js_delimiters(js)
    return {
        "ok": not external_assets and js_ok and html_ok and css_ok and syntax_ok,
        "missing_files": missing,
        "external_assets": external_assets,
        "js_ok": js_ok,
        "js_signals": js_signals,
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
    for char in _mask_js_comments_and_strings(source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


def _snake_js_signals(source: str) -> dict[str, bool]:
    code = _mask_js_comments_and_strings(source)
    return {
        "snake_state": bool(re.search(r"\bsnake\b", code)),
        "food_state": bool(re.search(r"\bfood\b", code)),
        "score_state": bool(re.search(r"\bscore\b", code)),
        "game_over_state": bool(re.search(r"\bgameOver\b", code)),
        "restart_state": bool(re.search(r"\brestart\w*\b", code)),
        "keydown_listener": _has_event_listener(source, code, "keydown") or bool(
            re.search(r"(?:\.onkeydown\s*=|\bonkeydown\s*=)", code)
        ),
        "restart_click_handler": _has_restart_click_handler(source, code),
        "score_update": bool(
            re.search(
                r"(?:score\w*)[\s\S]{0,240}(?:textContent|innerText|innerHTML)\s*=",
                code,
            )
            or re.search(r"(?:textContent|innerText|innerHTML)\s*=[\s\S]{0,120}\bscore\b", code)
        ),
        "food_randomization": bool(
            re.search(r"\bfood\b[\s\S]{0,240}Math\.random|Math\.random[\s\S]{0,240}\bfood\b", code)
        ),
        "game_loop": bool(re.search(r"\b(?:setInterval|requestAnimationFrame)\s*\(", code)),
        "collision_game_over": bool(
            re.search(
                r"\bif\s*\([^)]*(?:head|snake)[^)]*(?:<|>|===|==|!==|!=|collision|includes|some)"
                r"[^)]*\)[\s\S]{0,240}gameOver\s*=",
                code,
            )
        ),
    }


def _has_event_listener(source: str, masked: str, event_name: str) -> bool:
    pattern = r"addEventListener\s*\(\s*(?P<quote>['\"])(?P<event>[\s\S]*?)(?P=quote)"
    for match in re.finditer(pattern, masked):
        if source[match.start("event") : match.end("event")] == event_name:
            return True
    return False


def _has_restart_click_handler(source: str, masked: str) -> bool:
    listener_pattern = (
        r"(?:restart\w*)[\s\S]{0,240}"
        r"addEventListener\s*\(\s*(?P<quote>['\"])(?P<event>[\s\S]*?)(?P=quote)"
    )
    for match in re.finditer(listener_pattern, masked):
        if source[match.start("event") : match.end("event")] == "click":
            return True
    return bool(re.search(r"(?:restart\w*)[\s\S]{0,240}(?:\.onclick\s*=|\bonclick\s*=)", masked))


def _external_asset_refs(html: str, css: str, js: str) -> list[str]:
    css_without_comments = re.sub(r"/\*[\s\S]*?\*/", "", css)
    js_without_comments = _strip_js_comments(js)
    combined = "\n".join([html, css_without_comments, js_without_comments])
    patterns = [
        r"""(?i)\b(?:src|href)\s*=\s*["']\s*(?:https?:)?//[^"']+""",
        r"""(?i)\b(?:src|href)\s*=\s*["'][^"']*\bcdn\.[^"']*""",
        r"""(?i)@import\s+(?:url\()?["']?\s*(?:https?:)?//[^\s"')]+""",
        r"""(?i)url\(\s*["']?\s*(?:https?:)?//[^\s"')]+""",
        r"""(?i)\bhttps?://[^\s"')<>]+""",
        r"""(?i)(?://)?cdn\.[^\s"')<>]+""",
    ]
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(match.group(0) for match in re.finditer(pattern, combined))
    return sorted(set(matches))


def _strip_js_comments(source: str) -> str:
    output: list[str] = []
    i = 0
    quote: str | None = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            output.append(char)
            if char == "\\" and i + 1 < len(source):
                output.append(source[i + 1])
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


def _mask_js_comments_and_strings(source: str) -> str:
    output: list[str] = []
    i = 0
    quote: str | None = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            if char == "\\" and i + 1 < len(source):
                output.extend("  ")
                i += 2
                continue
            if char == quote:
                output.append(char)
                quote = None
            else:
                output.append("\n" if char == "\n" else " ")
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


SNAKE_VALIDATOR = """from pathlib import Path
import re


def balanced_js_delimiters(source):
    pairs = {"}": "{", ")": "(", "]": "["}
    stack = []
    for char in mask_js_comments_and_strings(source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


def snake_js_signals(source):
    code = mask_js_comments_and_strings(source)
    return {
        "snake_state": bool(re.search(r"\\bsnake\\b", code)),
        "food_state": bool(re.search(r"\\bfood\\b", code)),
        "score_state": bool(re.search(r"\\bscore\\b", code)),
        "game_over_state": bool(re.search(r"\\bgameOver\\b", code)),
        "restart_state": bool(re.search(r"\\brestart\\w*\\b", code)),
        "keydown_listener": has_event_listener(source, code, "keydown") or bool(
            re.search(r"(?:\\.onkeydown\\s*=|\\bonkeydown\\s*=)", code)
        ),
        "restart_click_handler": has_restart_click_handler(source, code),
        "score_update": bool(
            re.search(
                r"(?:score\\w*)[\\s\\S]{0,240}(?:textContent|innerText|innerHTML)\\s*=",
                code,
            )
            or re.search(r"(?:textContent|innerText|innerHTML)\\s*=[\\s\\S]{0,120}\\bscore\\b", code)
        ),
        "food_randomization": bool(
            re.search(r"\\bfood\\b[\\s\\S]{0,240}Math\\.random|Math\\.random[\\s\\S]{0,240}\\bfood\\b", code)
        ),
        "game_loop": bool(re.search(r"\\b(?:setInterval|requestAnimationFrame)\\s*\\(", code)),
        "collision_game_over": bool(
            re.search(
                r"\\bif\\s*\\([^)]*(?:head|snake)[^)]*(?:<|>|===|==|!==|!=|collision|includes|some)"
                r"[^)]*\\)[\\s\\S]{0,240}gameOver\\s*=",
                code,
            )
        ),
    }


def has_event_listener(source, masked, event_name):
    pattern = r"addEventListener\\s*\\(\\s*(?P<quote>['\\"])(?P<event>[\\s\\S]*?)(?P=quote)"
    for match in re.finditer(pattern, masked):
        if source[match.start("event") : match.end("event")] == event_name:
            return True
    return False


def has_restart_click_handler(source, masked):
    listener_pattern = (
        r"(?:restart\\w*)[\\s\\S]{0,240}"
        r"addEventListener\\s*\\(\\s*(?P<quote>['\\"])(?P<event>[\\s\\S]*?)(?P=quote)"
    )
    for match in re.finditer(listener_pattern, masked):
        if source[match.start("event") : match.end("event")] == "click":
            return True
    return bool(re.search(r"(?:restart\\w*)[\\s\\S]{0,240}(?:\\.onclick\\s*=|\\bonclick\\s*=)", masked))


def external_asset_refs(html, css, js):
    css_without_comments = re.sub(r"/\\*[\\s\\S]*?\\*/", "", css)
    js_without_comments = strip_js_comments(js)
    combined = "\\n".join([html, css_without_comments, js_without_comments])
    patterns = [
        r"(?i)\\b(?:src|href)\\s*=\\s*['\\"]\\s*(?:https?:)?//[^'\\"]+",
        r"(?i)\\b(?:src|href)\\s*=\\s*['\\"][^'\\"]*\\bcdn\\.[^'\\"]*",
        r"(?i)@import\\s+(?:url\\()?['\\"]?\\s*(?:https?:)?//[^\\s'\\\")]+",
        r"(?i)url\\(\\s*['\\"]?\\s*(?:https?:)?//[^\\s'\\\")]+",
        r"(?i)\\bhttps?://[^\\s'\\\")<>]+",
        r"(?i)(?://)?cdn\\.[^\\s'\\\")<>]+",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(match.group(0) for match in re.finditer(pattern, combined))
    return sorted(set(matches))


def strip_js_comments(source):
    output = []
    i = 0
    quote = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            output.append(char)
            if char == "\\\\" and i + 1 < len(source):
                output.append(source[i + 1])
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\\n" if source[i] == "\\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


def mask_js_comments_and_strings(source):
    output = []
    i = 0
    quote = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            if char == "\\\\" and i + 1 < len(source):
                output.extend("  ")
                i += 2
                continue
            if char == quote:
                output.append(char)
                quote = None
            else:
                output.append("\\n" if char == "\\n" else " ")
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\\n" if source[i] == "\\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


required = ["index.html", "style.css", "game.js"]
missing = [name for name in required if not Path(name).is_file()]
if missing:
    raise SystemExit(f"missing files: {missing}")

html = Path("index.html").read_text()
css = Path("style.css").read_text()
js = Path("game.js").read_text()

external_assets = external_asset_refs(html, css, js)
if external_assets:
    raise SystemExit(f"external network assets are not allowed: {external_assets}")

for term in ["game-board", "score", "restart"]:
    if term not in html:
        raise SystemExit(f"missing HTML term: {term}")

signals = snake_js_signals(js)
missing_signals = [name for name, ok in signals.items() if not ok]
if missing_signals:
    raise SystemExit(f"missing JS implementation signals: {missing_signals}")

if "grid" not in css and "canvas" not in html:
    raise SystemExit("game must define a grid layout or canvas")

if not balanced_js_delimiters(js):
    raise SystemExit("game.js has unbalanced delimiters")

print("snake validator passed")
"""
