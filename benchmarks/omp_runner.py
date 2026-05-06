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
        "final_text_excerpt": _excerpt(parsed.get("final_text")),
    }
    if result.get("error"):
        compact["error"] = result.get("error")
    stderr_excerpt = _excerpt(result.get("stderr"))
    if stderr_excerpt:
        compact["stderr_excerpt"] = stderr_excerpt
    return compact


def _tool_execution_count(result: dict[str, Any]) -> int:
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    value = parsed.get("tool_execution_count", 0)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _excerpt(value: Any, *, limit: int = 500) -> str:
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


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
            if message.get("role") == "user":
                return ""
            return _text_from_content(message.get("content"))
    return ""


def _error_message_from_event(event: dict[str, Any]) -> str:
    message = event.get("message")
    if isinstance(message, dict):
        return _string_value(message, "errorMessage") or _string_value(message, "error")
    return _string_value(event, "errorMessage") or _string_value(event, "error")


def _assistant_turn_summary(events: list[dict[str, Any] | list[Any]]) -> dict[str, Any]:
    messages = _assistant_messages_from_events(events)
    if not messages:
        return {}
    durations = [_number_value(message.get("duration")) for message in messages]
    ttfts = [_number_value(message.get("ttft")) for message in messages]
    durations = [value for value in durations if value is not None]
    ttfts = [value for value in ttfts if value is not None]
    return {
        "assistant_turn_count": len(messages),
        "assistant_total_input_tokens": sum(_usage_int(message, "input") for message in messages),
        "assistant_total_output_tokens": sum(_usage_int(message, "output") for message in messages),
        "assistant_cache_read_tokens": sum(_usage_int(message, "cacheRead", "cache_read") for message in messages),
        "assistant_cache_write_tokens": sum(_usage_int(message, "cacheWrite", "cache_write") for message in messages),
        "assistant_turn_durations_ms": durations,
        "assistant_ttft_ms": ttfts,
    }


def _assistant_messages_from_events(events: list[dict[str, Any] | list[Any]]) -> list[dict[str, Any]]:
    messages = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if _is_assistant_message(message):
            messages.append(message)
    if messages:
        return messages

    for event in events:
        if not isinstance(event, dict) or event.get("type") != "agent_end":
            continue
        event_messages = event.get("messages")
        if not isinstance(event_messages, list):
            continue
        messages.extend(message for message in event_messages if _is_assistant_message(message))
    return messages


def _is_assistant_message(message: Any) -> bool:
    return isinstance(message, dict) and message.get("role") == "assistant"


def _usage_int(message: dict[str, Any], *keys: str) -> int:
    usage = message.get("usage")
    if not isinstance(usage, dict):
        return 0
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _number_value(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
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
