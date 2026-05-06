from __future__ import annotations

from typing import Any


DEFAULT_TOOL_EXECUTION_LIMIT = 64

TOOL_EXECUTION_LIMITS = {
    "read_value": 4,
    "read_json_value": 4,
    "bash_fact": 4,
    "bash_filter_count": 4,
    "grep_symbol": 4,
    "grep_multi_symbol": 6,
    "bash_sum_required": 4,
    "edit_file": 12,
    "edit_json": 12,
    "run_passing_test": 8,
    "fix_test_minimal": 32,
    "fix_test": 80,
    "repo_config_repair": 96,
    "deep_config_repair_96k": 96,
    "deep_config_repair_160k": 128,
}


def tool_efficiency_warning(task_name: Any, tool_execution_count: Any) -> str:
    count = _int_or_none(tool_execution_count)
    if count is None or count <= 0:
        return ""
    limit = TOOL_EXECUTION_LIMITS.get(str(task_name or ""), DEFAULT_TOOL_EXECUTION_LIMIT)
    if count <= limit or excessive_tool_failure(task_name, count):
        return ""
    return f"tool_execution_count {count} exceeded efficiency target {limit}"


def tool_efficiency_penalty(task_name: Any, tool_execution_count: Any) -> bool:
    count = _int_or_none(tool_execution_count)
    if count is None or count <= 0:
        return False
    limit = TOOL_EXECUTION_LIMITS.get(str(task_name or ""), DEFAULT_TOOL_EXECUTION_LIMIT)
    return count > limit


def excessive_tool_failure(task_name: Any, tool_execution_count: Any) -> str:
    count = _int_or_none(tool_execution_count)
    if count is None or count <= 0:
        return ""
    limit = TOOL_EXECUTION_LIMITS.get(str(task_name or ""), DEFAULT_TOOL_EXECUTION_LIMIT)
    if count <= _hard_tool_execution_limit(limit):
        return ""
    return f"tool_execution_count {count} exceeded limit {limit}"


def _hard_tool_execution_limit(limit: int) -> int:
    return limit + max(2, limit // 4)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None
