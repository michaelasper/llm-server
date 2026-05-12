from __future__ import annotations

import json
from typing import Any


def classify_stream_tool_response(deltas: list[dict[str, Any]], expected_tool_name: str = "lookup_value") -> str:
    calls: dict[int, dict[str, str | None]] = {}
    saw_content = False
    for delta in deltas:
        content = delta.get("content")
        if isinstance(content, str) and content.strip():
            saw_content = True
        tool_calls = delta.get("tool_calls")
        if tool_calls is None:
            continue
        if not isinstance(tool_calls, list):
            return "malformed_stream_tool_calls"
        for position, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                return "malformed_stream_tool_calls"
            index = call.get("index", position)
            if not isinstance(index, int):
                return "malformed_stream_tool_calls"
            state = calls.setdefault(index, {"type": None, "name": "", "arguments": ""})
            call_type = call.get("type")
            if isinstance(call_type, str):
                state["type"] = call_type
            function = call.get("function")
            if function is None:
                continue
            if not isinstance(function, dict):
                return "malformed_stream_tool_calls"
            name = function.get("name")
            if isinstance(name, str):
                state["name"] = f"{state['name']}{name}"
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                state["arguments"] = f"{state['arguments']}{arguments}"

    if not calls:
        return "stream_text_fallback" if saw_content else "empty"

    for state in calls.values():
        if state["type"] not in (None, "function"):
            return "malformed_stream_tool_calls"
        if state["name"] != expected_tool_name:
            return "malformed_stream_tool_calls"
        arguments = state["arguments"]
        if not arguments:
            return "malformed_stream_tool_calls"
        try:
            parsed_args = json.loads(arguments)
        except Exception:
            return "malformed_stream_tool_calls"
        if not isinstance(parsed_args, dict):
            return "malformed_stream_tool_calls"
    return "valid_stream_tool_calls"


def classify_tool_response(payload: dict[str, Any], expected_tool_name: str = "lookup_value") -> str:
    choices = payload.get("choices", [])
    if not choices:
        return "empty"
    message = choices[0].get("message", {})
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for call in tool_calls:
            if not isinstance(call, dict):
                return "malformed_tool_calls"
            if call.get("type") != "function":
                return "malformed_tool_calls"
            function = call.get("function", {})
            if not isinstance(function, dict):
                return "malformed_tool_calls"
            if function.get("name") != expected_tool_name:
                return "malformed_tool_calls"
            args = function.get("arguments", "")
            if not isinstance(args, str):
                return "malformed_tool_calls"
            try:
                parsed_args = json.loads(args)
            except Exception:
                return "malformed_tool_calls"
            if not isinstance(parsed_args, dict):
                return "malformed_tool_calls"
        return "valid_tool_calls"
    if message.get("content"):
        return "text_fallback"
    return "empty"


def _is_json_object(content: str) -> bool:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict)
