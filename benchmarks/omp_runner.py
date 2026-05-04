from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_tasks import create_task_workspace, prompt_for_task, validate_task, validate_workspace_fixtures


class WorkspaceFixtureError(RuntimeError):
    pass


def parse_omp_json_output(output: str) -> dict[str, Any]:
    events = _load_json_events(output)
    if not events:
        return {
            "json_ok": False,
            "tool_execution_count": 0,
            "tool_names": [],
            "final_text": output,
        }

    tool_names: list[str] = []
    seen_tool_call_ids: set[str] = set()
    final_text = ""
    for event in events:
        if isinstance(event, dict):
            tool_name = _tool_name_from_event(event, seen_tool_call_ids)
            if tool_name:
                tool_names.append(tool_name)
            content = _final_text_from_event(event)
            if content:
                final_text = content

        messages = event.get("messages", []) if isinstance(event, dict) else []
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            tool_name = _tool_name_from_message(message)
            if tool_name:
                tool_names.append(tool_name)
            content = _final_text_from_message(message)
            if content:
                final_text = content

    if not final_text:
        for event in reversed(events):
            if isinstance(event, dict):
                final_text = _string_value(event, "content") or _string_value(event, "text") or _string_value(event, "output")
                if final_text:
                    break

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
    served_model: str | None = None,
    provider_name: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    run_root = run_root.resolve()
    run_name = _run_name(engine=engine, model=model, profile=profile)
    workspace = create_task_workspace(task_name, run_root / "workspaces" / run_name)
    session_dir = run_root / "omp-sessions" / f"{run_name}-{task_name}"
    session_dir.mkdir(parents=True, exist_ok=True)
    provider = provider_name or f"bench-{engine.name}"
    model_id = served_model or engine.served_model_name(model)
    fixture_validation = validate_workspace_fixtures(task_name, workspace)
    if not fixture_validation.get("ok"):
        error = WorkspaceFixtureError(f"Missing OMP task fixtures for {task_name}: {fixture_validation['missing_files']}")
        return {
            "engine": engine.name,
            "model": model.name,
            **({"profile": profile} if profile else {}),
            "served_model": model_id,
            "task": task_name,
            "command": [],
            "workspace": str(workspace),
            "session_dir": str(session_dir),
            "elapsed_seconds": 0.0,
            "exit_code": None,
            "stdout": "",
            "stderr": str(error),
            "parsed": {
                "json_ok": False,
                "tool_execution_count": 0,
                "tool_names": [],
                "final_text": "",
            },
            "validation": fixture_validation,
            "error": {"type": type(error).__name__, "message": str(error)},
            "ok": False,
        }
    command = [
        "omp",
        "-p",
        "--mode=json",
        "--session-dir",
        str(session_dir),
        "--model",
        f"{provider}/{model_id}",
        "--thinking=low",
        prompt_for_task(task_name),
    ]

    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=workspace,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - started
        stdout = _text_or_empty(exc.output)
        stderr = _text_or_empty(exc.stderr)
        return _failed_run_result(
            engine=engine,
            model=model,
            task_name=task_name,
            command=command,
            workspace=workspace,
            session_dir=session_dir,
            elapsed=elapsed,
            stdout=stdout,
            stderr=stderr,
            error=exc,
            served_model=model_id,
            profile=profile,
        )
    except OSError as exc:
        elapsed = time.monotonic() - started
        return _failed_run_result(
            engine=engine,
            model=model,
            task_name=task_name,
            command=command,
            workspace=workspace,
            session_dir=session_dir,
            elapsed=elapsed,
            stdout="",
            stderr=str(exc),
            error=exc,
            served_model=model_id,
            profile=profile,
        )

    elapsed = time.monotonic() - started
    parsed = parse_omp_json_output(completed.stdout)
    validation = validate_task(task_name, workspace, parsed["final_text"])
    return {
        "engine": engine.name,
        "model": model.name,
        **({"profile": profile} if profile else {}),
        "served_model": model_id,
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


def _failed_run_result(
    *,
    engine: EngineConfig,
    model: ModelConfig,
    task_name: str,
    command: list[str],
    workspace: Path,
    session_dir: Path,
    elapsed: float,
    stdout: str,
    stderr: str,
    error: BaseException,
    served_model: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    parsed = parse_omp_json_output(stdout)
    return {
        "engine": engine.name,
        "model": model.name,
        **({"profile": profile} if profile else {}),
        "served_model": served_model or engine.served_model_name(model),
        "task": task_name,
        "command": command,
        "workspace": str(workspace),
        "session_dir": str(session_dir),
        "elapsed_seconds": elapsed,
        "exit_code": None,
        "stdout": stdout,
        "stderr": stderr,
        "parsed": parsed,
        "validation": {"ok": False, "skipped": True, "reason": "omp subprocess failed"},
        "error": {"type": type(error).__name__, "message": str(error)},
        "ok": False,
    }


def _run_name(*, engine: EngineConfig, model: ModelConfig, profile: str | None) -> str:
    name = f"{engine.name}-{model.name}"
    if profile:
        return f"{name}-{profile}"
    return name


def _load_json_events(output: str) -> list[dict[str, Any] | list[Any]]:
    try:
        payload = json.loads(output)
    except (TypeError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, (dict, list))]

    events: list[dict[str, Any] | list[Any]] = []
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(event, (dict, list)):
            events.append(event)
    events.reverse()
    return events


def _tool_name_from_event(event: dict[str, Any], seen_tool_call_ids: set[str]) -> str:
    event_type = event.get("type")
    if event_type in {"tool_execution_start", "tool_execution_end", "tool_use", "tool"}:
        tool_call_id = event.get("toolCallId") or event.get("tool_call_id") or event.get("id")
        if isinstance(tool_call_id, str):
            if tool_call_id in seen_tool_call_ids:
                return ""
            seen_tool_call_ids.add(tool_call_id)
        name = event.get("toolName") or event.get("name") or event.get("tool_name")
        return name if isinstance(name, str) else ""
    return ""


def _final_text_from_event(event: dict[str, Any]) -> str:
    event_type = event.get("type")
    if event_type in {"message_update", "message_end"}:
        message = event.get("message")
        if isinstance(message, dict):
            return _text_from_content(message.get("content"))
    return ""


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
        return _string_value(message, "content") or _string_value(message, "text") or _text_from_content(message.get("content"))
    return ""


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    text_parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            text_parts.append(item["text"])
    return "".join(text_parts)


def _string_value(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _text_or_empty(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)
