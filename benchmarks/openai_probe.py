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
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    tool_choice: str | dict[str, Any]
    if required:
        tool_choice = {"type": "function", "function": {"name": "lookup_value"}}
    else:
        tool_choice = "auto"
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
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    return _run_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name="json_object",
        messages=[
            {
                "role": "user",
                "content": 'Return exactly a JSON object with keys "status" and "value".',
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
    filler = " ".join(f"context-{index}" for index in range(800))
    prompt = f"{filler}\nLONG_CONTEXT_MARKER=cedar-91\n{filler}\nReply with only the marker value."
    return _run_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name="long_context_recall",
        messages=[{"role": "user", "content": prompt}],
        is_ok=lambda content: "cedar-91" in content,
        response_shape_for=lambda content: "chat",
        transport=transport,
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
    if not line.startswith("data: "):
        return None
    data = line.removeprefix("data: ").strip()
    if data == "[DONE]":
        return None
    payload = json.loads(data)
    delta = payload.get("choices", [{}])[0].get("delta", {})
    content = delta.get("content")
    if isinstance(content, str):
        return content
    return None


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
