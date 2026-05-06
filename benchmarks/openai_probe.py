from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from benchmarks.config import RequestDefaults


@dataclass
class ProbeResult:
    name: str
    ok: bool
    status_code: int | None
    elapsed_seconds: float
    ttft_seconds: float | None
    output_tokens: int
    tokens_per_second: float | None
    response_shape: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    return len(text.split())


def parse_sse_chunks(body: str) -> list[str]:
    chunks: list[str] = []
    for line in body.splitlines():
        chunk = _content_from_sse_line(line)
        if chunk is not None:
            chunks.append(chunk)
    return chunks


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


def run_chat_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    prompt: str,
    stream: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            if stream:
                return _run_streaming_chat_probe(
                    client=client,
                    url=_chat_completions_url(base_url),
                    payload=_chat_payload(model, prompt, defaults, stream=True),
                    name=name,
                    started=started,
                )

            response = client.post(
                _chat_completions_url(base_url),
                json=_chat_payload(model, prompt, defaults, stream=False),
            )
        elapsed = time.monotonic() - started
        if response.status_code >= 400:
            return _response_error_result(name=name, response=response, started=started, shape="http_error")

        payload, json_error = _json_payload_or_error(response)
        if json_error is not None:
            return _response_error_result(
                name=name,
                response=response,
                started=started,
                shape="error",
                error=json_error,
            )
        content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        output_tokens = estimate_tokens(content)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and bool(content),
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape="chat",
        )
    except Exception as exc:
        return _error_result(name=name, started=started, error=exc)


def run_tool_shape_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "tool_shape",
    required: bool = False,
    context_tokens: int | None = None,
    context_marker: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    tool_choice: str | dict[str, Any]
    if required:
        tool_choice = {"type": "function", "function": {"name": "lookup_value"}}
    else:
        tool_choice = "auto"
    prompt = "Use the lookup_value tool for key alpha."
    if context_tokens:
        prompt = _context_prefixed_instruction(
            target_tokens=context_tokens,
            marker_name="LONG_CONTEXT_TOOL_MARKER",
            marker_value=context_marker or name,
            instruction=prompt,
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_value",
                    "description": "Lookup a value by key.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
        "tool_choice": tool_choice,
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
    }
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            response = client.post(_chat_completions_url(base_url), json=payload)
        elapsed = time.monotonic() - started
        if response.status_code >= 400:
            return _response_error_result(name=name, response=response, started=started, shape="http_error")

        response_payload, json_error = _json_payload_or_error(response)
        if json_error is not None:
            return _response_error_result(
                name=name,
                response=response,
                started=started,
                shape="error",
                error=json_error,
            )
        shape = classify_tool_response(response_payload)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and shape == "valid_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape=shape,
        )
    except Exception as exc:
        return _error_result(name=name, started=started, error=exc)


def run_streaming_tool_shape_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "tool_required_stream",
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Use the lookup_value tool for key alpha."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_value",
                    "description": "Lookup a value by key.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "lookup_value"}},
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
        "stream": True,
    }
    deltas: list[dict[str, Any]] = []
    ttft: float | None = None
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            with client.stream("POST", _chat_completions_url(base_url), json=payload) as response:
                status_code = response.status_code
                if status_code >= 400:
                    response.read()
                    return _response_error_result(name=name, response=response, started=started, shape="http_error")
                for line in response.iter_lines():
                    delta = _delta_from_sse_line(line)
                    if delta is None:
                        continue
                    if ttft is None and (delta.get("content") or delta.get("tool_calls")):
                        ttft = time.monotonic() - started
                    deltas.append(delta)
        elapsed = time.monotonic() - started
        shape = classify_stream_tool_response(deltas)
        return ProbeResult(
            name=name,
            ok=status_code < 400 and shape == "valid_stream_tool_calls",
            status_code=status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=ttft,
            output_tokens=0,
            tokens_per_second=None,
            response_shape=shape,
        )
    except Exception as exc:
        return _error_result(name=name, started=started, error=exc)


def run_multi_turn_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    messages = [
        {"role": "system", "content": "You are checking multi-turn state handling."},
        {"role": "user", "content": "Remember the marker: memory ok."},
        {"role": "assistant", "content": "I will remember the marker."},
        {"role": "user", "content": "Reply with only the marker."},
    ]
    return _run_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name="multi_turn",
        messages=messages,
        is_ok=lambda content: "memory ok" in content.lower(),
        response_shape_for=lambda content: "chat",
        transport=transport,
    )


def run_json_object_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "json_object",
    context_tokens: int | None = None,
    context_marker: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    prompt = 'Return exactly a JSON object with keys "status" and "value".'
    if context_tokens:
        prompt = _context_prefixed_instruction(
            target_tokens=context_tokens,
            marker_name="LONG_CONTEXT_JSON_MARKER",
            marker_value=context_marker or name,
            instruction=prompt,
        )
    return _run_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name=name,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        is_ok=_is_json_object,
        response_shape_for=lambda content: "json_object" if _is_json_object(content) else "text_fallback",
        extra_payload={"response_format": {"type": "json_object"}},
        transport=transport,
    )


def run_long_context_recall_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    return run_context_recall_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name="long_context_recall",
        target_tokens=1600,
        head_marker="cedar-91",
        tail_marker="maple-91",
        transport=transport,
    )


def run_context_recall_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    target_tokens: int,
    head_marker: str,
    tail_marker: str,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    prompt = build_context_recall_prompt(
        target_tokens=target_tokens,
        head_marker=head_marker,
        tail_marker=tail_marker,
    )
    return _run_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name=name,
        messages=[{"role": "user", "content": prompt}],
        is_ok=lambda content: head_marker in content and tail_marker in content,
        response_shape_for=lambda content: "chat",
        transport=transport,
    )


def run_context_lifecycle_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    target_tokens: int,
    head_marker: str,
    tail_marker: str,
    grow_turns: int = 4,
    tool_result_tokens: int = 2048,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    messages = [
        {
            "role": "system",
            "content": "You are validating long-context cache behavior in a growing coding-agent transcript.",
        },
        {
            "role": "user",
            "content": _build_context_lifecycle_seed_prompt(
                target_tokens=target_tokens,
                head_marker=head_marker,
                tail_marker=tail_marker,
            ),
        },
    ]
    output_tokens = 0
    last_status_code: int | None = None
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            seed = _post_messages_for_content(
                client=client,
                base_url=base_url,
                model=model,
                messages=messages,
                defaults=defaults,
            )
            last_status_code = seed["status_code"]
            if not seed["ok"]:
                return _lifecycle_result(
                    name=name,
                    started=started,
                    status_code=last_status_code,
                    output_tokens=output_tokens,
                    ok=False,
                    error=f"seed request failed: {seed['error']}",
                )
            output_tokens += estimate_tokens(seed["content"])
            if "lifecycle-seeded" not in seed["content"].lower():
                return _lifecycle_result(
                    name=name,
                    started=started,
                    status_code=last_status_code,
                    output_tokens=output_tokens,
                    ok=False,
                    error="seed response did not acknowledge lifecycle marker",
                )
            messages.append({"role": "assistant", "content": seed["content"]})

            for turn in range(1, grow_turns + 1):
                turn_marker = f"lifecycle-turn-{turn}-ok"
                messages.append(
                    {
                        "role": "user",
                        "content": _lifecycle_tool_result_block(
                            turn=turn,
                            marker=turn_marker,
                            tool_result_tokens=tool_result_tokens,
                        ),
                    }
                )
                response = _post_messages_for_content(
                    client=client,
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    defaults=defaults,
                )
                last_status_code = response["status_code"]
                if not response["ok"]:
                    return _lifecycle_result(
                        name=name,
                        started=started,
                        status_code=last_status_code,
                        output_tokens=output_tokens,
                        ok=False,
                        error=f"turn {turn} request failed: {response['error']}",
                    )
                output_tokens += estimate_tokens(response["content"])
                if turn_marker not in response["content"].lower():
                    return _lifecycle_result(
                        name=name,
                        started=started,
                        status_code=last_status_code,
                        output_tokens=output_tokens,
                        ok=False,
                        error=f"turn {turn} response missed marker {turn_marker}",
                    )
                messages.append({"role": "assistant", "content": response["content"]})

            messages.append(
                {
                    "role": "user",
                    "content": f"Now recall the original markers. Reply with only: {head_marker} {tail_marker}",
                }
            )
            final = _post_messages_for_content(
                client=client,
                base_url=base_url,
                model=model,
                messages=messages,
                defaults=defaults,
            )
            last_status_code = final["status_code"]
            if not final["ok"]:
                return _lifecycle_result(
                    name=name,
                    started=started,
                    status_code=last_status_code,
                    output_tokens=output_tokens,
                    ok=False,
                    error=f"final recall request failed: {final['error']}",
                )
            output_tokens += estimate_tokens(final["content"])
            ok = head_marker in final["content"] and tail_marker in final["content"]
            return _lifecycle_result(
                name=name,
                started=started,
                status_code=last_status_code,
                output_tokens=output_tokens,
                ok=ok,
                error=None if ok else "final recall missed original lifecycle markers",
            )
    except Exception as exc:
        return _error_result(name=name, started=started, error=exc)


def build_context_recall_prompt(*, target_tokens: int, head_marker: str, tail_marker: str) -> str:
    per_segment = max(1, target_tokens // 3)
    head_filler = _context_filler("head", per_segment)
    middle_filler = _context_filler("middle", per_segment)
    tail_filler = _context_filler("tail", max(1, target_tokens - (per_segment * 2)))
    return (
        "You are checking long-context retention. Two marker values are embedded in filler text. "
        "At the end, reply with only both marker values separated by a single space.\n"
        f"{head_filler}\nHEAD_CONTEXT_MARKER={head_marker}\n"
        f"{middle_filler}\nTAIL_CONTEXT_MARKER={tail_marker}\n"
        f"{tail_filler}\nReply with only: {head_marker} {tail_marker}"
    )


def _build_context_lifecycle_seed_prompt(*, target_tokens: int, head_marker: str, tail_marker: str) -> str:
    per_segment = max(1, target_tokens // 3)
    head_filler = _context_filler("head", per_segment)
    middle_filler = _context_filler("middle", per_segment)
    tail_filler = _context_filler("tail", max(1, target_tokens - (per_segment * 2)))
    return (
        "You are checking long-context retention across a growing agent transcript. "
        "Two marker values are embedded in filler text. Preserve them for later recall, "
        "but for this first turn reply with only: lifecycle-seeded\n"
        f"{head_filler}\nHEAD_CONTEXT_MARKER={head_marker}\n"
        f"{middle_filler}\nTAIL_CONTEXT_MARKER={tail_marker}\n"
        f"{tail_filler}\nReply with only: lifecycle-seeded"
    )


def _context_prefixed_instruction(
    *,
    target_tokens: int,
    marker_name: str,
    marker_value: str,
    instruction: str,
) -> str:
    filler_tokens = max(1, target_tokens - 24)
    return (
        "The following filler context checks request behavior under long prompts. "
        f"{marker_name}={marker_value}\n"
        f"{_context_filler('middle', filler_tokens)}\n"
        "Ignore the filler context and follow this instruction exactly:\n"
        f"{instruction}"
    )


def _context_filler(prefix: str, token_count: int) -> str:
    vocabularies = {
        "head": ("cedar", "river", "plain", "signal", "north", "amber", "field", "quiet"),
        "middle": ("maple", "stone", "clear", "silver", "south", "brisk", "valley", "steady"),
        "tail": ("spruce", "cloud", "green", "copper", "west", "bright", "ridge", "simple"),
    }
    vocabulary = vocabularies.get(prefix, ("context",))
    return " ".join(vocabulary[index % len(vocabulary)] for index in range(token_count))


def _lifecycle_tool_result_block(*, turn: int, marker: str, tool_result_tokens: int) -> str:
    return (
        f"Simulated OMP tool result turn {turn}. Preserve the original context markers while this transcript grows.\n"
        f"{_context_filler('middle', max(1, tool_result_tokens))}\n"
        f"Reply with only: {marker}"
    )


def _chat_completions_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/chat/completions"


def _chat_payload(model: str, prompt: str, defaults: RequestDefaults, stream: bool) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
        "stream": stream,
    }


def _messages_payload(
    model: str,
    messages: list[dict[str, str]],
    defaults: RequestDefaults,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
        "stream": False,
    }
    if extra_payload:
        payload.update(extra_payload)
    return payload


def _run_content_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    messages: list[dict[str, str]],
    is_ok,
    response_shape_for,
    extra_payload: dict[str, Any] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            response = client.post(
                _chat_completions_url(base_url),
                json=_messages_payload(model, messages, defaults, extra_payload=extra_payload),
            )
        elapsed = time.monotonic() - started
        if response.status_code >= 400:
            return _response_error_result(name=name, response=response, started=started, shape="http_error")
        payload, json_error = _json_payload_or_error(response)
        if json_error is not None:
            return _response_error_result(name=name, response=response, started=started, shape="error", error=json_error)
        content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        output_tokens = estimate_tokens(content)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and isinstance(content, str) and is_ok(content),
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape=response_shape_for(content if isinstance(content, str) else ""),
        )
    except Exception as exc:
        return _error_result(name=name, started=started, error=exc)


def _post_messages_for_content(
    *,
    client: httpx.Client,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    defaults: RequestDefaults,
) -> dict[str, Any]:
    response = client.post(
        _chat_completions_url(base_url),
        json=_messages_payload(model, messages, defaults),
    )
    if response.status_code >= 400:
        return {"ok": False, "status_code": response.status_code, "content": "", "error": _error_text_from_response(response)}
    payload, json_error = _json_payload_or_error(response)
    if json_error is not None:
        return {"ok": False, "status_code": response.status_code, "content": "", "error": json_error}
    content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content:
        return {"ok": False, "status_code": response.status_code, "content": "", "error": "empty content"}
    return {"ok": True, "status_code": response.status_code, "content": content, "error": None}


def _lifecycle_result(
    *,
    name: str,
    started: float,
    status_code: int | None,
    output_tokens: int,
    ok: bool,
    error: str | None,
) -> ProbeResult:
    elapsed = time.monotonic() - started
    return ProbeResult(
        name=name,
        ok=ok,
        status_code=status_code,
        elapsed_seconds=elapsed,
        ttft_seconds=None,
        output_tokens=output_tokens,
        tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
        response_shape="context_lifecycle" if ok else "context_lifecycle_failed",
        error=error,
    )


def _is_json_object(content: str) -> bool:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict)


def _run_streaming_chat_probe(
    *,
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    name: str,
    started: float,
) -> ProbeResult:
    chunks: list[str] = []
    ttft: float | None = None
    with client.stream("POST", url, json=payload) as response:
        status_code = response.status_code
        if status_code >= 400:
            response.read()
            return _response_error_result(name=name, response=response, started=started, shape="http_error")
        for line in response.iter_lines():
            chunk = _content_from_sse_line(line)
            if chunk is None:
                continue
            if ttft is None:
                ttft = time.monotonic() - started
            chunks.append(chunk)
    elapsed = time.monotonic() - started
    content = "".join(chunks)
    output_tokens = estimate_tokens(content)
    return ProbeResult(
        name=name,
        ok=status_code < 400 and bool(content),
        status_code=status_code,
        elapsed_seconds=elapsed,
        ttft_seconds=ttft,
        output_tokens=output_tokens,
        tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
        response_shape="stream",
    )


def _content_from_sse_line(line: str) -> str | None:
    payload = _payload_from_sse_line(line)
    if payload is None:
        return None
    delta = payload.get("choices", [{}])[0].get("delta", {})
    content = delta.get("content")
    if isinstance(content, str):
        return content
    return None


def _delta_from_sse_line(line: str) -> dict[str, Any] | None:
    payload = _payload_from_sse_line(line)
    if payload is None:
        return None
    delta = payload.get("choices", [{}])[0].get("delta", {})
    return delta if isinstance(delta, dict) else None


def _payload_from_sse_line(line: str) -> dict[str, Any] | None:
    if not line.startswith("data: "):
        return None
    data = line.removeprefix("data: ").strip()
    if data == "[DONE]":
        return None
    payload = json.loads(data)
    return payload if isinstance(payload, dict) else None


def _error_result(*, name: str, started: float, error: Exception) -> ProbeResult:
    return ProbeResult(
        name=name,
        ok=False,
        status_code=None,
        elapsed_seconds=time.monotonic() - started,
        ttft_seconds=None,
        output_tokens=0,
        tokens_per_second=None,
        response_shape="error",
        error=repr(error),
    )


def _json_payload_or_error(response: httpx.Response) -> tuple[dict[str, Any], str | None]:
    try:
        payload = response.json()
    except json.JSONDecodeError:
        return {}, f"Invalid JSON response: {_body_snippet(response.text)}"
    if not isinstance(payload, dict):
        return {}, f"Invalid JSON response: expected object, got {type(payload).__name__}"
    return payload, None


def _response_error_result(
    *,
    name: str,
    response: httpx.Response,
    started: float,
    shape: str,
    error: str | None = None,
) -> ProbeResult:
    elapsed = time.monotonic() - started
    return ProbeResult(
        name=name,
        ok=False,
        status_code=response.status_code,
        elapsed_seconds=elapsed,
        ttft_seconds=None,
        output_tokens=0,
        tokens_per_second=None,
        response_shape=shape,
        error=error or _error_text_from_response(response),
    )


def _error_text_from_response(response: httpx.Response) -> str:
    payload, json_error = _json_payload_or_error(response)
    if json_error is None:
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
    return f"HTTP {response.status_code}: {_body_snippet(response.text)}"


def _body_snippet(body: str, limit: int = 500) -> str:
    text = body.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."
