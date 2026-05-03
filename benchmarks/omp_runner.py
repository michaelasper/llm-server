from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_tasks import create_task_workspace, prompt_for_task, validate_task


def parse_omp_json_output(output: str) -> dict[str, Any]:
    payload = _load_json_payload(output)
    if payload is None:
        return {
            "json_ok": False,
            "tool_execution_count": 0,
            "tool_names": [],
            "final_text": output,
        }

    messages = payload.get("messages", []) if isinstance(payload, dict) else []
    if not isinstance(messages, list):
        messages = []

    tool_names: list[str] = []
    final_text = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        tool_name = _tool_name_from_message(message)
        if tool_name:
            tool_names.append(tool_name)
        content = _final_text_from_message(message)
        if content:
            final_text = content

    if not final_text and isinstance(payload, dict):
        final_text = _string_value(payload, "content") or _string_value(payload, "text") or _string_value(payload, "output")

    return {
        "json_ok": True,
        "tool_execution_count": len(tool_names),
        "tool_names": tool_names,
        "final_text": final_text,
    }


def run_omp_task(
    *,
    engine: EngineConfig,
    model: ModelConfig,
    task_name: str,
    run_root: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    workspace = create_task_workspace(task_name, run_root / "workspaces" / f"{engine.name}-{model.name}")
    session_dir = run_root / "omp-sessions" / f"{engine.name}-{model.name}-{task_name}"
    session_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "omp",
        "-p",
        "--mode=json",
        "--session-dir",
        str(session_dir),
        "--model",
        f"bench-{engine.name}/{model.name}",
        "--thinking=low",
        prompt_for_task(task_name),
    ]

    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=workspace,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_seconds,
    )
    elapsed = time.monotonic() - started
    parsed = parse_omp_json_output(completed.stdout)
    validation = validate_task(task_name, workspace, parsed["final_text"])
    return {
        "engine": engine.name,
        "model": model.name,
        "task": task_name,
        "command": command,
        "workspace": str(workspace),
        "session_dir": str(session_dir),
        "elapsed_seconds": elapsed,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "parsed": parsed,
        "validation": validation,
        "ok": completed.returncode == 0 and bool(validation.get("ok")),
    }


def _load_json_payload(output: str) -> dict[str, Any] | list[Any] | None:
    try:
        return json.loads(output)
    except (TypeError, json.JSONDecodeError):
        pass

    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, (dict, list)):
            return payload
    return None


def _tool_name_from_message(message: dict[str, Any]) -> str:
    message_type = message.get("type")
    if message_type in {"tool_use", "tool"}:
        name = message.get("name") or message.get("toolName") or message.get("tool_name")
        return name if isinstance(name, str) else ""

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        if isinstance(first, dict):
            function = first.get("function")
            if isinstance(function, dict):
                return _string_value(function, "name")
            return _string_value(first, "name")
    return ""


def _final_text_from_message(message: dict[str, Any]) -> str:
    message_type = message.get("type")
    role = message.get("role")
    if message_type in {"final", "assistant"} or role == "assistant":
        return _string_value(message, "content") or _string_value(message, "text")
    return ""


def _string_value(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""
