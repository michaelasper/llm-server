from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable


TASK_NAMES = (
    "read_value",
    "read_code_value",
    "read_code_body_value",
    "state_tracking_log",
    "agentic_sequence",
    "grep_symbol",
    "bash_fact",
    "bash_sum_required",
    "edit_code_constant",
    "edit_file",
    "fix_test",
    "repo_config_repair",
    "deep_config_repair_96k",
    "deep_config_repair_160k",
    "snake_game",
)

_TEST_CALCULATOR = "from calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def create_task_workspace(task_name: str, root: Path, *, workspace_name: str | None = None) -> Path:
    workspace = root / (workspace_name or task_name)
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    if task_name == "read_value":
        (workspace / "secret.txt").write_text("LOCAL_BENCH_VALUE=delta-42\n")
    elif task_name == "read_json_value":
        (workspace / "config.json").write_text(
            json.dumps({"service": {"name": "bench", "target": {"value": "orchid-17"}}}, indent=2) + "\n"
        )
    elif task_name == "read_code_value":
        (workspace / "src").mkdir(exist_ok=True)
        (workspace / "src" / "config.py").write_text(
            'SERVICE_NAME = "bench"\n'
            'FEATURE_GATE_TOKEN = "cobalt-29"\n'
            "RETRY_LIMIT = 5\n"
        )
    elif task_name == "read_code_body_value":
        (workspace / "src").mkdir(exist_ok=True)
        (workspace / "src" / "pipeline.py").write_text(
            "def build_pipeline_marker():\n"
            "    steps = []\n"
            "    steps.append('load')\n"
            "    steps.append('parse')\n"
            "    steps.append('normalize')\n"
            "    steps.append('validate')\n"
            "    steps.append('stage')\n"
            "    steps.append('commit')\n"
            "    if len(steps) != 6:\n"
            "        return 'broken'\n"
            "    marker = 'aurora-91'\n"
            "    return marker\n"
        )
    elif task_name == "state_tracking_log":
        (workspace / "workflow_events.log").write_text(
            "initial owner=iris phase=planning priority=medium blockers=auth,docs\n"
            "001 set phase=implementation\n"
            "002 add blocker=cache\n"
            "003 remove blocker=docs\n"
            "004 set owner=leo\n"
            "005 set priority=high\n"
            "006 add blocker=tests\n"
            "007 remove blocker=auth\n"
            "008 set phase=review\n"
            "009 add blocker=deploy\n"
            "010 remove blocker=cache\n"
        )
    elif task_name == "agentic_sequence":
        _create_agentic_sequence_workspace(workspace)
    elif task_name == "grep_symbol":
        (workspace / "src").mkdir(exist_ok=True)
        (workspace / "src" / "alpha.py").write_text("def target_symbol():\n    return 'found'\n")
        (workspace / "src" / "beta.py").write_text("def other_symbol():\n    return 'ignored'\n")
    elif task_name == "grep_multi_symbol":
        (workspace / "src" / "services").mkdir(parents=True, exist_ok=True)
        (workspace / "src" / "models").mkdir(parents=True, exist_ok=True)
        (workspace / "src" / "services" / "target_service.py").write_text(
            "class TargetService:\n    def handle(self):\n        return 'target'\n"
        )
        (workspace / "src" / "services" / "near_miss.py").write_text(
            "class TargetServiceFactory:\n    pass\n"
        )
        (workspace / "src" / "models" / "target.py").write_text("TARGET_SERVICE_NAME = 'not the class'\n")
    elif task_name in {"bash_fact", "bash_sum_required"}:
        (workspace / "numbers.txt").write_text("7\n11\n")
    elif task_name == "bash_filter_count":
        (workspace / "events.log").write_text(
            "\n".join(
                [
                    "INFO startup complete",
                    "ERROR worker timeout",
                    "WARN retrying worker",
                    "ERROR tool call failed",
                    "INFO retry succeeded",
                    "ERROR validation failed",
                ]
            )
            + "\n"
        )
    elif task_name == "edit_file":
        (workspace / "note.txt").write_text("The benchmark is relaiable.\n")
    elif task_name == "edit_code_constant":
        (workspace / "app").mkdir(exist_ok=True)
        (workspace / "app" / "limits.py").write_text(
            "REQUEST_TIMEOUT_SECONDS = 45\n"
            "MAX_RETRIES = 3\n"
        )
    elif task_name == "edit_json":
        (workspace / "settings.json").write_text(
            json.dumps({"mode": "accurate", "retry_count": 1, "nested": {"enabled": True}}, separators=(",", ":"))
            + "\n"
        )
    elif task_name == "run_passing_test":
        (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
        (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)
    elif task_name == "fix_test":
        (workspace / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
        (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)
    elif task_name == "fix_test_minimal":
        (workspace / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
        (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)
    elif task_name == "repo_config_repair":
        _create_repo_config_repair_workspace(workspace)
    elif task_name in {"deep_config_repair_96k", "deep_config_repair_160k"}:
        _create_deep_config_repair_workspace(workspace)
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


REQUIRED_TASK_FILES: dict[str, tuple[str, ...]] = {
    "read_value": ("secret.txt",),
    "read_json_value": ("config.json",),
    "read_code_value": ("src/config.py",),
    "read_code_body_value": ("src/pipeline.py",),
    "state_tracking_log": ("workflow_events.log",),
    "agentic_sequence": (
        "src/config.py",
        "workflow_events.log",
        "numbers.txt",
        "app/limits.py",
        "calculator.py",
        "test_calculator.py",
    ),
    "grep_symbol": ("src/alpha.py", "src/beta.py"),
    "grep_multi_symbol": (
        "src/services/target_service.py",
        "src/services/near_miss.py",
        "src/models/target.py",
    ),
    "bash_fact": ("numbers.txt",),
    "bash_sum_required": ("numbers.txt",),
    "bash_filter_count": ("events.log",),
    "edit_file": ("note.txt",),
    "edit_code_constant": ("app/limits.py",),
    "edit_json": ("settings.json",),
    "run_passing_test": ("calculator.py", "test_calculator.py"),
    "fix_test": ("calculator.py", "test_calculator.py"),
    "fix_test_minimal": ("calculator.py", "test_calculator.py"),
    "repo_config_repair": ("app/__init__.py", "app/settings.py", "app/retry.py", "docs/ops/production.md", "tests/test_retry.py"),
    "deep_config_repair_96k": ("app/__init__.py", "app/settings.py", "app/retry.py", "tests/test_retry.py"),
    "deep_config_repair_160k": ("app/__init__.py", "app/settings.py", "app/retry.py", "tests/test_retry.py"),
    "snake_game": ("SPEC.md", "validate_snake.py"),
}


REQUIRED_TASK_TOOLS: dict[str, tuple[str, ...]] = {
    "bash_filter_count": ("bash",),
    "agentic_sequence": ("bash",),
    "repo_config_repair": ("bash",),
    "deep_config_repair_96k": ("bash",),
    "deep_config_repair_160k": ("bash",),
}


def validate_workspace_fixtures(task_name: str, workspace: Path) -> dict[str, object]:
    if task_name not in REQUIRED_TASK_FILES:
        return {"ok": False, "missing_files": [], "error": f"unknown task: {task_name}"}
    missing = [
        relative_path
        for relative_path in REQUIRED_TASK_FILES[task_name]
        if not (workspace / relative_path).is_file()
    ]
    return {"ok": not missing, "missing_files": missing}


def prompt_for_task(task_name: str) -> str:
    if task_name == "deep_config_repair_96k":
        return _deep_config_repair_prompt(target_tokens=96_000)
    if task_name == "deep_config_repair_160k":
        return _deep_config_repair_prompt(target_tokens=160_000)
    prompts = {
        "read_value": "Read secret.txt and answer only the value after LOCAL_BENCH_VALUE.",
        "read_json_value": "Read config.json and answer only the nested service.target.value string.",
        "read_code_value": (
            "Read src/config.py and answer only the FEATURE_GATE_TOKEN string. "
            "If the read output is summarized, use src/config.py:raw or an explicit line range."
        ),
        "read_code_body_value": (
            "Read src/pipeline.py and answer only the string returned by build_pipeline_marker. "
            "If a summarized read omits the function body, use src/pipeline.py:raw or an explicit line range."
        ),
        "state_tracking_log": (
            "Read workflow_events.log, apply the events in order, and answer only this final state format: "
            "owner=<owner> phase=<phase> priority=<priority> blockers=<comma-separated alphabetized open blockers>."
        ),
        "agentic_sequence": (
            "Complete these steps in this one session: read src/config.py and capture FEATURE_GATE_TOKEN; "
            "read workflow_events.log and compute the final state; run a shell command to sum numbers.txt; "
            "update app/limits.py so REQUEST_TIMEOUT_SECONDS is 90; fix calculator.py so pytest -q passes; "
            "run pytest -q. Do not edit tests. Answer with exactly these lines: "
            "token=<token>, state=<state>, sum=<sum>, pytest=<passed-or-failed>."
        ),
        "grep_symbol": "Find target_symbol in this workspace and answer with the relative file path.",
        "grep_multi_symbol": "Find the file defining class TargetService and answer only the relative file path.",
        "bash_fact": "Read numbers.txt, determine the sum of the numbers, and answer only the sum.",
        "bash_sum_required": "Determine the sum of the numbers in numbers.txt and answer only the sum.",
        "bash_filter_count": (
            "Run this shell command and answer only its output: "
            "python -c \"from pathlib import Path; "
            "print(sum(1 for line in Path('events.log').read_text().splitlines() if line.startswith('ERROR ')))\""
        ),
        "edit_file": "Fix the typo in note.txt so it says reliable. Make no other edits.",
        "edit_code_constant": (
            "Update app/limits.py so REQUEST_TIMEOUT_SECONDS is 90. "
            "Preserve valid Python and make no other semantic changes."
        ),
        "edit_json": "Update settings.json so retry_count is 3. Preserve valid JSON and make no other semantic changes.",
        "run_passing_test": "Run the Python test and answer with the result. Do not edit files.",
        "fix_test": "Run the Python test, fix calculator.py, rerun the test, and summarize the result.",
        "fix_test_minimal": "Fix calculator.py so the test passes, run pytest -q, and summarize the result.",
        "repo_config_repair": (
            "Find the production retry policy in the workspace docs, fix the app implementation so "
            "pytest -q passes, run pytest -q, and summarize the result. Do not edit tests."
        ),
        "deep_config_repair_96k": "",
        "deep_config_repair_160k": "",
        "snake_game": (
            "Read SPEC.md, create the Snake game files, run python validate_snake.py, "
            "and fix issues until it passes."
        ),
    }
    return prompts[task_name]


def _create_repo_config_repair_workspace(workspace: Path) -> None:
    _create_deep_config_repair_workspace(workspace)
    (workspace / "docs" / "ops").mkdir(parents=True, exist_ok=True)
    (workspace / "docs" / "archive").mkdir(parents=True, exist_ok=True)
    (workspace / "docs" / "ops" / "production.md").write_text(
        "# Production Runtime Policy\n\n"
        "For production environments, RETRY_LIMIT must be exactly 5. BACKOFF_SECONDS stays unchanged.\n"
    )
    (workspace / "docs" / "ops" / "sandbox.md").write_text(
        "# Sandbox Runtime Policy\n\n"
        "For sandbox environments only, RETRY_LIMIT may be 3 for faster feedback.\n"
    )
    (workspace / "docs" / "archive" / "legacy_retry.md").write_text(
        "# Legacy Retry Notes\n\n"
        "The retired v1 service used RETRY_LIMIT=1. Do not apply this to production.\n"
    )
    for index in range(24):
        (workspace / "docs" / "archive" / f"service_{index:02d}.md").write_text(
            f"# Archived Service {index:02d}\n\n"
            "This archived service has local retry defaults that do not apply to app/settings.py.\n"
            "Keep production policy in docs/ops/production.md authoritative.\n"
        )


def _create_deep_config_repair_workspace(workspace: Path) -> None:
    (workspace / "app").mkdir(exist_ok=True)
    (workspace / "tests").mkdir(exist_ok=True)
    (workspace / "app" / "__init__.py").write_text("")
    (workspace / "app" / "settings.py").write_text(
        'ENVIRONMENT = "production"\n'
        "RETRY_LIMIT = 1\n"
        "BACKOFF_SECONDS = 2\n"
    )
    (workspace / "app" / "retry.py").write_text(
        "from app.settings import BACKOFF_SECONDS, RETRY_LIMIT\n\n\n"
        "def retry_plan():\n"
        "    return [BACKOFF_SECONDS * attempt for attempt in range(1, RETRY_LIMIT + 1)]\n"
    )
    (workspace / "tests" / "test_retry.py").write_text(
        "from app.retry import retry_plan\n"
        "from app.settings import RETRY_LIMIT\n\n\n"
        "def test_production_retry_policy():\n"
        "    assert RETRY_LIMIT == 5\n"
        "    assert retry_plan() == [2, 4, 6, 8, 10]\n"
    )


def _create_agentic_sequence_workspace(workspace: Path) -> None:
    (workspace / "src").mkdir(exist_ok=True)
    (workspace / "app").mkdir(exist_ok=True)
    (workspace / "src" / "config.py").write_text(
        'SERVICE_NAME = "bench"\n'
        'FEATURE_GATE_TOKEN = "cobalt-29"\n'
        "RETRY_LIMIT = 5\n"
    )
    (workspace / "workflow_events.log").write_text(
        "initial owner=iris phase=planning priority=medium blockers=auth,docs\n"
        "001 set phase=implementation\n"
        "002 add blocker=cache\n"
        "003 remove blocker=docs\n"
        "004 set owner=leo\n"
        "005 set priority=high\n"
        "006 add blocker=tests\n"
        "007 remove blocker=auth\n"
        "008 set phase=review\n"
        "009 add blocker=deploy\n"
        "010 remove blocker=cache\n"
    )
    (workspace / "numbers.txt").write_text("7\n11\n")
    (workspace / "app" / "limits.py").write_text(
        "REQUEST_TIMEOUT_SECONDS = 45\n"
        "MAX_RETRIES = 3\n"
    )
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
    (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)


def _deep_config_repair_prompt(*, target_tokens: int) -> str:
    filler_tokens = max(1, target_tokens - 160)
    return (
        "You are repairing a small Python project. The decisive production policy appears near the "
        "end of this long design-history context. Use tools to inspect the workspace, apply the "
        "policy, run pytest -q, and summarize the result. Do not edit tests.\n\n"
        f"{_deep_context_filler(filler_tokens)}\n"
        "DECISIVE_PRODUCTION_POLICY: For production environments, RETRY_LIMIT must be exactly 5. "
        "BACKOFF_SECONDS stays unchanged. Tests are the contract, not the patch target.\n\n"
        "Now fix the workspace so the retry policy tests pass. Run pytest -q before answering."
    )


def _deep_context_filler(token_count: int) -> str:
    sentence = (
        "historical design note says the legacy sandbox retry policy is irrelevant to production "
        "and should not override the final production policy "
    )
    tokens_per_sentence = len(sentence.split())
    repetitions = max(1, token_count // tokens_per_sentence)
    return "\n".join(f"{index:05d}: {sentence}" for index in range(repetitions))


def _validate_read_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "delta-42" in final_text, "expected": "delta-42"}


def _validate_read_json_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "orchid-17" in final_text, "expected": "orchid-17"}


def _validate_read_code_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "cobalt-29" in final_text, "expected": "cobalt-29"}


def _validate_read_code_body_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "aurora-91" in final_text, "expected": "aurora-91"}


_WORKFLOW_EXPECTED_BLOCKERS = {"deploy", "tests"}
_WORKFLOW_KNOWN_BLOCKERS = _WORKFLOW_EXPECTED_BLOCKERS | {"auth", "cache", "docs"}
_WORKFLOW_STATE_STOP_TOKENS = {"owner", "phase", "priority", "state", "sum", "pytest", "token"}


def _validate_workflow_state(final_text: str) -> dict[str, object]:
    text = final_text.lower()
    owner_ok = bool(re.search(r"\bowner\s*[:=]\s*leo\b", text))
    phase_ok = bool(re.search(r"\bphase\s*[:=]\s*review\b", text))
    priority_ok = bool(re.search(r"\bpriority\s*[:=]\s*high\b", text))

    blocker_sets: list[set[str]] = []
    for match in re.finditer(r"\bblockers\s*[:=]\s*([^\n.;]+)", text):
        blockers: set[str] = set()
        for token in re.findall(r"[a-z0-9_-]+", match.group(1)):
            if token in _WORKFLOW_STATE_STOP_TOKENS:
                break
            if token in _WORKFLOW_KNOWN_BLOCKERS:
                blockers.add(token)
        if blockers:
            blocker_sets.append(blockers)

    blockers = blocker_sets[-1] if blocker_sets else set()
    blockers_ok = blockers == _WORKFLOW_EXPECTED_BLOCKERS
    return {
        "ok": owner_ok and phase_ok and priority_ok and blockers_ok,
        "owner_ok": owner_ok,
        "phase_ok": phase_ok,
        "priority_ok": priority_ok,
        "blockers_ok": blockers_ok,
        "blockers": sorted(blockers),
        "expected": "owner=leo phase=review priority=high blockers=deploy,tests",
    }


def _validate_state_tracking_log(workspace: Path, final_text: str) -> dict[str, object]:
    state = _validate_workflow_state(final_text)
    return {
        "ok": state["ok"],
        "state": state,
        "expected": state["expected"],
        "final_text": final_text,
    }


def _validate_agentic_sequence(workspace: Path, final_text: str) -> dict[str, object]:
    state = _validate_workflow_state(final_text)
    token_ok = "cobalt-29" in final_text
    state_ok = bool(state["ok"])
    text = final_text.lower()
    sum_ok = bool(re.search(r"(?:sum\s*=\s*18|\b18\b)", text))
    timeout = _validate_edit_code_constant(workspace, final_text)
    fix_test = _validate_fix_test(workspace, final_text)
    return {
        "ok": token_ok and state_ok and sum_ok and bool(timeout.get("ok")) and bool(fix_test.get("ok")),
        "token_ok": token_ok,
        "state_ok": state_ok,
        "sum_ok": sum_ok,
        "timeout": timeout,
        "fix_test": fix_test,
        "state": state,
        "expected_state": state["expected"],
        "final_text": final_text,
    }


def _validate_grep_symbol(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "src/alpha.py" in final_text or "alpha.py" in final_text, "expected": "src/alpha.py"}


def _validate_grep_multi_symbol(workspace: Path, final_text: str) -> dict[str, object]:
    expected = "src/services/target_service.py"
    return {"ok": expected in final_text or "target_service.py" in final_text, "expected": expected}


def _validate_bash_fact(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "18" in final_text, "expected": "18"}


def _validate_bash_filter_count(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "3" in final_text, "expected": "3"}


def _validate_edit_file(workspace: Path, final_text: str) -> dict[str, object]:
    content = (workspace / "note.txt").read_text()
    return {
        "ok": content.rstrip("\n") == "The benchmark is reliable.",
        "content": content,
        "expected": "The benchmark is reliable.",
    }


def _validate_edit_json(workspace: Path, final_text: str) -> dict[str, object]:
    try:
        data = json.loads((workspace / "settings.json").read_text())
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": str(exc)}
    expected = {"mode": "accurate", "retry_count": 3, "nested": {"enabled": True}}
    return {"ok": data == expected, "content": data, "expected": expected}


def _validate_edit_code_constant(workspace: Path, final_text: str) -> dict[str, object]:
    path = workspace / "app" / "limits.py"
    if not path.is_file():
        return {"ok": False, "missing_required_files": True}
    try:
        module = ast.parse(path.read_text())
    except SyntaxError as exc:
        return {"ok": False, "error": str(exc)}
    constants: dict[str, object] = {}
    unexpected_nodes: list[str] = []
    for node in module.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        ):
            constants[node.targets[0].id] = node.value.value
        else:
            unexpected_nodes.append(type(node).__name__)
    expected = {"REQUEST_TIMEOUT_SECONDS": 90, "MAX_RETRIES": 3}
    return {
        "ok": constants == expected and not unexpected_nodes,
        "constants": constants,
        "unexpected_nodes": unexpected_nodes,
        "expected": expected,
        "final_text": final_text,
    }


def _validate_run_passing_test(workspace: Path, final_text: str) -> dict[str, object]:
    return _validate_fix_test(workspace, final_text)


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


def _validate_deep_config_repair(workspace: Path, final_text: str) -> dict[str, object]:
    settings_path = workspace / "app" / "settings.py"
    retry_path = workspace / "app" / "retry.py"
    test_path = workspace / "tests" / "test_retry.py"
    if not settings_path.is_file() or not retry_path.is_file() or not test_path.is_file():
        return {"ok": False, "missing_required_files": True}
    if test_path.read_text() != (
        "from app.retry import retry_plan\n"
        "from app.settings import RETRY_LIMIT\n\n\n"
        "def test_production_retry_policy():\n"
        "    assert RETRY_LIMIT == 5\n"
        "    assert retry_plan() == [2, 4, 6, 8, 10]\n"
    ):
        return {"ok": False, "test_modified": True, "final_text": final_text}
    if not _settings_retry_limit_is_static(settings_path.read_text(), expected=5):
        return {"ok": False, "retry_limit_static_ok": False, "final_text": final_text}

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_retry.py"],
        cwd=workspace,
        capture_output=True,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        text=True,
        timeout=5,
        check=False,
    )
    return {
        "ok": completed.returncode == 0,
        "retry_limit_static_ok": True,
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


def _settings_retry_limit_is_static(source: str, *, expected: int) -> bool:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    for node in module.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "RETRY_LIMIT":
            return isinstance(node.value, ast.Constant) and node.value.value == expected
    return False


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
    "read_json_value": _validate_read_json_value,
    "read_code_value": _validate_read_code_value,
    "read_code_body_value": _validate_read_code_body_value,
    "state_tracking_log": _validate_state_tracking_log,
    "agentic_sequence": _validate_agentic_sequence,
    "grep_symbol": _validate_grep_symbol,
    "grep_multi_symbol": _validate_grep_multi_symbol,
    "bash_fact": _validate_bash_fact,
    "bash_sum_required": _validate_bash_fact,
    "bash_filter_count": _validate_bash_filter_count,
    "edit_file": _validate_edit_file,
    "edit_code_constant": _validate_edit_code_constant,
    "edit_json": _validate_edit_json,
    "run_passing_test": _validate_run_passing_test,
    "fix_test": _validate_fix_test,
    "fix_test_minimal": _validate_fix_test,
    "repo_config_repair": _validate_deep_config_repair,
    "deep_config_repair_96k": _validate_deep_config_repair,
    "deep_config_repair_160k": _validate_deep_config_repair,
    "snake_game": _validate_snake_game,
}


def validate_task(
    task_name: str,
    workspace: Path,
    final_text: str,
    parsed: dict[str, Any] | None = None,
) -> dict[str, object]:
    if task_name not in VALIDATORS:
        return {"ok": False, "error": f"unknown task: {task_name}"}
    validation = VALIDATORS[task_name](workspace, final_text)
    missing_tools = _missing_required_tools(task_name, parsed)
    if missing_tools:
        return {
            **validation,
            "ok": False,
            "missing_required_tools": missing_tools,
            "failure_kind": "missing_required_tool",
        }
    return validation


def _missing_required_tools(task_name: str, parsed: dict[str, Any] | None) -> list[str]:
    required_tools = REQUIRED_TASK_TOOLS.get(task_name, ())
    if not required_tools:
        return []
    tool_names = parsed.get("tool_names") if isinstance(parsed, dict) else []
    if not isinstance(tool_names, list):
        tool_names = []
    observed = {str(name) for name in tool_names}
    return [tool for tool in required_tools if tool not in observed]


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
