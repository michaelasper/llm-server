from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.exceptions import WorkspaceFixtureError
from benchmarks.omp_subprocess import PROCESS_TERMINATION_GRACE_SECONDS, _OmpSubprocessResult, _run_omp_subprocess
from benchmarks.omp_tasks import create_task_workspace, prompt_for_task, validate_task, validate_workspace_fixtures
from benchmarks.omp_tool_loop import (
    DEFAULT_TOOL_LOOP_REPEAT_THRESHOLD,
    OmpToolLoopError,
    _assistant_turn_summary,
    _classify_tool_loop,
    _detect_tool_loop,
    _error_message_from_event,
    _final_text_from_event,
    _final_text_from_message,
    _load_json_events,
    _messages_from_event,
    _string_value,
    _tool_name_from_event,
    _tool_names_from_message,
)
from benchmarks.utils import excerpt_strict


__all__ = ["WorkspaceFixtureError", "OmpToolLoopError"]


def parse_omp_json_output(output: str, *, tool_loop_threshold: int = DEFAULT_TOOL_LOOP_REPEAT_THRESHOLD) -> dict[str, Any]:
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
    error_message = ""
    for event in events:
        if isinstance(event, dict):
            if not error_message:
                error_message = _error_message_from_event(event)
            tool_name = _tool_name_from_event(event, seen_tool_call_ids)
            if tool_name:
                tool_names.append(tool_name)
            content = _final_text_from_event(event)
            if content:
                final_text = content

        for message in _messages_from_event(event):
            tool_names.extend(_tool_names_from_message(message, seen_tool_call_ids))
            content = _final_text_from_message(message)
            if content:
                final_text = content
            if not error_message:
                error_message = _string_value(message, "errorMessage") or _string_value(message, "error")

    if not final_text:
        for event in reversed(events):
            if isinstance(event, dict):
                final_text = _string_value(event, "content") or _string_value(event, "text") or _string_value(event, "output")
                if final_text:
                    break

    parsed = {
        "json_ok": True,
        "tool_execution_count": len(tool_names),
        "tool_names": tool_names,
        "final_text": final_text,
    }
    parsed.update(_assistant_turn_summary(events))
    tool_loop = _detect_tool_loop(events, repeat_threshold=tool_loop_threshold)
    if tool_loop:
        parsed["tool_loop"] = tool_loop
    tool_loop_classifier = _classify_tool_loop(events)
    if tool_loop_classifier:
        parsed["tool_loop_classifier"] = tool_loop_classifier
    if error_message:
        parsed["error_message"] = error_message
    return parsed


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
    thinking: str | None = "low",
    tools: tuple[str, ...] | None = None,
    disable_skills: bool = False,
    disable_rules: bool = False,
    disable_extensions: bool = False,
    disable_title: bool = False,
    workspace_name: str | None = None,
    session_name: str | None = None,
) -> dict[str, Any]:
    run_root = run_root.resolve()
    run_name = _run_name(engine=engine, model=model, profile=profile)
    workspace_root = run_root / "workspaces" / run_name
    workspace = (
        create_task_workspace(task_name, workspace_root, workspace_name=workspace_name)
        if workspace_name
        else create_task_workspace(task_name, workspace_root)
    )
    session_dir = run_root / "omp-sessions" / f"{run_name}-{session_name or task_name}"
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
    ]
    if thinking:
        command.append(f"--thinking={thinking}")
    if tools:
        command.append(f"--tools={','.join(tools)}")
    if disable_skills:
        command.append("--no-skills")
    if disable_rules:
        command.append("--no-rules")
    if disable_extensions:
        command.append("--no-extensions")
    if disable_title:
        command.append("--no-title")
    command.append(prompt_for_task(task_name))

    started = time.monotonic()
    completed = _run_omp_subprocess(command, cwd=workspace, timeout_seconds=timeout_seconds)
    if completed.error:
        elapsed = time.monotonic() - started
        return _failed_run_result(
            engine=engine,
            model=model,
            task_name=task_name,
            command=command,
            workspace=workspace,
            session_dir=session_dir,
            elapsed=elapsed,
            stdout=completed.stdout,
            stderr=completed.stderr,
            error=completed.error,
            served_model=model_id,
            profile=profile,
        )

    elapsed = time.monotonic() - started
    parsed = parse_omp_json_output(completed.stdout)
    validation = validate_task(task_name, workspace, parsed["final_text"], parsed=parsed)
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


def run_omp_task_with_retries(
    *,
    engine: EngineConfig,
    model: ModelConfig,
    task_name: str,
    run_root: Path,
    timeout_seconds: int,
    retry_attempts: int,
    served_model: str | None = None,
    provider_name: str | None = None,
    profile: str | None = None,
    thinking: str | None = "low",
    tools: tuple[str, ...] | None = None,
    disable_skills: bool = False,
    disable_rules: bool = False,
    disable_extensions: bool = False,
    disable_title: bool = False,
) -> dict[str, Any]:
    attempts_requested = max(1, int(retry_attempts))
    if attempts_requested == 1:
        return run_omp_task(
            engine=engine,
            model=model,
            task_name=task_name,
            run_root=run_root,
            timeout_seconds=timeout_seconds,
            served_model=served_model,
            provider_name=provider_name,
            profile=profile,
            thinking=thinking,
            tools=tools,
            disable_skills=disable_skills,
            disable_rules=disable_rules,
            disable_extensions=disable_extensions,
            disable_title=disable_title,
        )

    attempt_results: list[dict[str, Any]] = []
    compact_attempts: list[dict[str, Any]] = []
    total_elapsed = 0.0
    first_success_attempt: int | None = None
    time_to_success: float | None = None
    for attempt in range(1, attempts_requested + 1):
        attempt_suffix = f"{task_name}-attempt-{attempt}"
        result = run_omp_task(
            engine=engine,
            model=model,
            task_name=task_name,
            run_root=run_root,
            timeout_seconds=timeout_seconds,
            served_model=served_model,
            provider_name=provider_name,
            profile=profile,
            thinking=thinking,
            tools=tools,
            disable_skills=disable_skills,
            disable_rules=disable_rules,
            disable_extensions=disable_extensions,
            disable_title=disable_title,
            workspace_name=attempt_suffix,
            session_name=attempt_suffix,
        )
        result_elapsed = result.get("elapsed_seconds")
        if isinstance(result_elapsed, (int, float)):
            total_elapsed += float(result_elapsed)
        attempt_results.append(result)
        compact_attempts.append(_compact_attempt_result(result, attempt=attempt))
        if result.get("ok"):
            first_success_attempt = attempt
            time_to_success = total_elapsed
            break

    selected = _first_success_or_last(attempt_results)
    summarized = dict(selected)
    summarized["elapsed_seconds"] = total_elapsed
    summarized["attempts"] = compact_attempts
    summarized["retry"] = {
        "enabled": True,
        "attempts_requested": attempts_requested,
        "attempts_used": len(attempt_results),
        "first_success_attempt": first_success_attempt,
        "failed_attempts": sum(1 for item in attempt_results if not item.get("ok")),
        "total_elapsed_seconds": total_elapsed,
        "time_to_success_seconds": time_to_success,
        "clean_workspace_per_attempt": True,
        "total_tool_execution_count": sum(_tool_execution_count(item) for item in attempt_results),
    }
    summarized["ok"] = first_success_attempt is not None
    return summarized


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


def _first_success_or_last(results: list[dict[str, Any]]) -> dict[str, Any]:
    for result in results:
        if result.get("ok"):
            return result
    return results[-1]


def _compact_attempt_result(result: dict[str, Any], *, attempt: int) -> dict[str, Any]:
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    validation = result.get("validation") if isinstance(result.get("validation"), dict) else {}
    compact: dict[str, Any] = {
        "attempt": attempt,
        "ok": bool(result.get("ok")),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "exit_code": result.get("exit_code"),
        "workspace": result.get("workspace"),
        "session_dir": result.get("session_dir"),
        "tool_execution_count": _tool_execution_count(result),
        "tool_names": parsed.get("tool_names", []),
        "validation": validation,
        "final_text_excerpt": excerpt_strict(parsed.get("final_text")),
    }
    if result.get("error"):
        compact["error"] = result.get("error")
    if parsed.get("tool_loop"):
        compact["tool_loop"] = parsed.get("tool_loop")
    if parsed.get("tool_loop_classifier"):
        compact["tool_loop_classifier"] = parsed.get("tool_loop_classifier")
    stderr_excerpt = excerpt_strict(result.get("stderr"))
    if stderr_excerpt:
        compact["stderr_excerpt"] = stderr_excerpt
    return compact


def _tool_execution_count(result: dict[str, Any]) -> int:
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    value = parsed.get("tool_execution_count", 0)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _run_name(*, engine: EngineConfig, model: ModelConfig, profile: str | None) -> str:
    name = f"{engine.name}-{model.name}"
    if profile:
        return f"{name}-{profile}"
    return name
