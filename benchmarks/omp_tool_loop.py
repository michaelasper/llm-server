from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
from typing import Any

from benchmarks.exceptions import ToolLoopError
from benchmarks.utils import excerpt_strict


DEFAULT_TOOL_LOOP_REPEAT_THRESHOLD = 5
DEFAULT_TOOL_LOOP_CLASSIFIER_REPEAT_THRESHOLD = 3
DEFAULT_TOOL_LOOP_CLASSIFIER_SIMILARITY_THRESHOLD = 0.35


class OmpToolLoopError(ToolLoopError):
    def __init__(self, tool_loop: dict[str, Any]):
        super().__init__(
            "OMP repeated failed tool call "
            f"{tool_loop.get('repeat_count')} times: {tool_loop.get('tool_name')} "
            f"{tool_loop.get('arguments_excerpt')}; last error: {tool_loop.get('error_excerpt')}",
            tool_loop=tool_loop,
        )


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


def _messages_from_event(event: Any) -> list[dict[str, Any]]:
    if not isinstance(event, dict):
        return []
    messages: list[dict[str, Any]] = []
    message = event.get("message")
    if isinstance(message, dict):
        messages.append(message)
    event_messages = event.get("messages")
    if isinstance(event_messages, list):
        messages.extend(message for message in event_messages if isinstance(message, dict))
    return messages


def _tool_names_from_message(message: dict[str, Any], seen_tool_call_ids: set[str]) -> list[str]:
    names: list[str] = []
    for call in _tool_calls_from_message(message):
        tool_call_id = _string_value(call, "id")
        if tool_call_id:
            if tool_call_id in seen_tool_call_ids:
                continue
            seen_tool_call_ids.add(tool_call_id)
        name = _string_value(call, "name")
        if name:
            names.append(name)
    return names


def _tool_calls_from_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    message_type = message.get("type")
    if message_type in {"tool_use", "tool"}:
        name = message.get("name") or message.get("toolName") or message.get("tool_name")
        if isinstance(name, str):
            calls.append(
                {
                    "id": (
                        _string_value(message, "id")
                        or _string_value(message, "toolCallId")
                        or _string_value(message, "tool_call_id")
                    ),
                    "name": name,
                    "arguments": message.get("arguments") or message.get("input"),
                }
            )

    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "toolCall":
                continue
            name = item.get("name") or item.get("toolName") or item.get("tool_name")
            if isinstance(name, str):
                calls.append(
                    {
                        "id": (
                            _string_value(item, "id")
                            or _string_value(item, "toolCallId")
                            or _string_value(item, "tool_call_id")
                        ),
                        "name": name,
                        "arguments": item.get("arguments"),
                    }
                )

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for item in tool_calls:
            if not isinstance(item, dict):
                continue
            function = item.get("function")
            if isinstance(function, dict):
                name = _string_value(function, "name")
                arguments = function.get("arguments")
            else:
                name = _string_value(item, "name")
                arguments = item.get("arguments")
            if name:
                calls.append(
                    {
                        "id": (
                            _string_value(item, "id")
                            or _string_value(item, "toolCallId")
                            or _string_value(item, "tool_call_id")
                        ),
                        "name": name,
                        "arguments": arguments,
                    }
                )
    return calls


def _detect_tool_loop(
    events: list[dict[str, Any] | list[Any]],
    *,
    repeat_threshold: int,
) -> dict[str, Any] | None:
    if repeat_threshold <= 0:
        return None
    pending_calls: dict[str, dict[str, Any]] = {}
    seen_tool_result_ids: set[str] = set()
    repeated_failures: dict[tuple[str, str, str], int] = {}
    for event in events:
        for message in _messages_from_event(event):
            for call in _tool_calls_from_message(message):
                tool_call_id = _string_value(call, "id")
                if tool_call_id:
                    pending_calls[tool_call_id] = call
            result = _tool_result_from_message(message)
            if not result or not result["is_error"]:
                continue
            tool_call_id = _string_value(result, "tool_call_id")
            if tool_call_id:
                if tool_call_id in seen_tool_result_ids:
                    continue
                seen_tool_result_ids.add(tool_call_id)
            call = pending_calls.get(tool_call_id, {})
            tool_name = _string_value(call, "name") or _string_value(result, "tool_name")
            if not tool_name:
                continue
            arguments_excerpt = _arguments_excerpt(call.get("arguments"))
            error_excerpt = excerpt_strict(result.get("text"), limit=240)
            key = (tool_name, arguments_excerpt, error_excerpt)
            repeated_failures[key] = repeated_failures.get(key, 0) + 1
            repeat_count = repeated_failures[key]
            if repeat_count >= repeat_threshold:
                return {
                    "detected": True,
                    "repeat_count": repeat_count,
                    "threshold": repeat_threshold,
                    "tool_name": tool_name,
                    "arguments_excerpt": arguments_excerpt,
                    "error_excerpt": error_excerpt,
                }
    return None


def _classify_tool_loop(
    events: list[dict[str, Any] | list[Any]],
    *,
    repeat_threshold: int = DEFAULT_TOOL_LOOP_CLASSIFIER_REPEAT_THRESHOLD,
    similarity_threshold: float = DEFAULT_TOOL_LOOP_CLASSIFIER_SIMILARITY_THRESHOLD,
) -> dict[str, Any] | None:
    if repeat_threshold <= 1:
        return None
    pending_calls: dict[str, dict[str, Any]] = {}
    seen_tool_result_ids: set[str] = set()
    failures_by_tool: dict[str, list[dict[str, Any]]] = {}
    successful_result_indexes_by_tool: dict[str, list[int]] = {}
    result_index = 0
    for event in events:
        for message in _messages_from_event(event):
            for call in _tool_calls_from_message(message):
                tool_call_id = _string_value(call, "id")
                if tool_call_id:
                    pending_calls[tool_call_id] = call
            result = _tool_result_from_message(message)
            if not result:
                continue
            tool_call_id = _string_value(result, "tool_call_id")
            if tool_call_id:
                if tool_call_id in seen_tool_result_ids:
                    continue
                seen_tool_result_ids.add(tool_call_id)
            result_index += 1
            call = pending_calls.get(tool_call_id, {})
            tool_name = _string_value(call, "name") or _string_value(result, "tool_name")
            if not tool_name:
                continue
            if not result["is_error"]:
                successful_result_indexes_by_tool.setdefault(tool_name, []).append(result_index)
                continue
            failures_by_tool.setdefault(tool_name, []).append(
                {
                    "index": result_index,
                    "arguments": call.get("arguments"),
                    "normalized_arguments": _normalize_tool_arguments(call.get("arguments")),
                    "arguments_excerpt": _arguments_excerpt(call.get("arguments")),
                    "error_excerpt": excerpt_strict(result.get("text"), limit=240),
                }
            )

    for tool_name, failures in failures_by_tool.items():
        if len(failures) < repeat_threshold:
            continue
        candidate = _best_similar_failure_window(failures, repeat_threshold=repeat_threshold)
        if not candidate:
            continue
        first_index = int(candidate["first_failure_index"])
        last_index = int(candidate["last_failure_index"])
        successful_indexes = successful_result_indexes_by_tool.get(tool_name, [])
        successful_during_window = [index for index in successful_indexes if first_index <= index <= last_index]
        successful_after_first_failure = [index for index in successful_indexes if index >= first_index]
        if successful_after_first_failure:
            continue
        average_similarity = float(candidate["average_similarity"])
        max_similarity = float(candidate["max_similarity"])
        if average_similarity < similarity_threshold and max_similarity < min(0.75, similarity_threshold + 0.25):
            continue
        return {
            "detected": True,
            "classifier": "similar_failed_tool_args",
            "repeat_count": candidate["repeat_count"],
            "threshold": repeat_threshold,
            "tool_name": tool_name,
            "similarity_threshold": similarity_threshold,
            "average_similarity": round(average_similarity, 3),
            "max_similarity": round(max_similarity, 3),
            "successful_tool_results_in_window": len(successful_during_window),
            "successful_tool_results_after_first_failure": len(successful_after_first_failure),
            "first_failure_index": first_index,
            "last_failure_index": last_index,
            "arguments_excerpt": candidate["arguments_excerpt"],
            "error_excerpt": candidate["error_excerpt"],
        }
    return None


def _best_similar_failure_window(
    failures: list[dict[str, Any]],
    *,
    repeat_threshold: int,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for start in range(0, len(failures) - repeat_threshold + 1):
        window = failures[start : start + repeat_threshold]
        similarities = _pairwise_argument_similarities(window)
        if not similarities:
            continue
        average_similarity = sum(similarities) / len(similarities)
        max_similarity = max(similarities)
        score = (average_similarity, max_similarity)
        if best and score <= (float(best["average_similarity"]), float(best["max_similarity"])):
            continue
        representative = max(window, key=lambda item: len(str(item.get("normalized_arguments") or "")))
        best = {
            "repeat_count": len(window),
            "average_similarity": average_similarity,
            "max_similarity": max_similarity,
            "first_failure_index": window[0]["index"],
            "last_failure_index": window[-1]["index"],
            "arguments_excerpt": representative["arguments_excerpt"],
            "error_excerpt": window[-1]["error_excerpt"],
        }
    return best


def _pairwise_argument_similarities(window: list[dict[str, Any]]) -> list[float]:
    similarities: list[float] = []
    for left_index, left in enumerate(window):
        left_args = str(left.get("normalized_arguments") or "")
        for right in window[left_index + 1 :]:
            right_args = str(right.get("normalized_arguments") or "")
            if not left_args and not right_args:
                similarities.append(1.0)
                continue
            similarities.append(SequenceMatcher(a=left_args, b=right_args, autojunk=False).ratio())
    return similarities


def _normalize_tool_arguments(arguments: Any) -> str:
    text = _arguments_text(arguments).lower()
    text = re.sub(r"\b\d+[a-z]{2}\|", "", text)
    text = re.sub(r"\b\d+\|", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tool_result_from_message(message: dict[str, Any]) -> dict[str, Any] | None:
    role = message.get("role")
    message_type = message.get("type")
    if role not in {"toolResult", "tool", "tool_result"} and message_type not in {"tool_result", "tool_execution_end"}:
        return None
    text = _text_from_content(message.get("content")) or _string_value(message, "content")
    error_text = _string_value(message, "errorMessage") or _string_value(message, "error")
    is_error = message.get("isError") is True or message.get("is_error") is True or bool(error_text)
    if not is_error and _looks_like_tool_error_text(text):
        is_error = True
    return {
        "tool_call_id": (
            _string_value(message, "toolCallId")
            or _string_value(message, "tool_call_id")
            or _string_value(message, "id")
        ),
        "tool_name": (
            _string_value(message, "toolName")
            or _string_value(message, "tool_name")
            or _string_value(message, "name")
        ),
        "text": error_text or text,
        "is_error": is_error,
    }


def _arguments_excerpt(arguments: Any) -> str:
    return excerpt_strict(_arguments_text(arguments), limit=240)


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, (dict, list)):
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    elif arguments is None:
        return ""
    return str(arguments)


def _looks_like_tool_error_text(text: str) -> bool:
    lowered = text.lower()
    return lowered.startswith("blocked:") or " error:" in lowered or lowered.startswith("error:")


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
        if not isinstance(event, dict) or event.get("type") != "message":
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
    names = _tool_names_from_message(message, set())
    return names[0] if names else ""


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
