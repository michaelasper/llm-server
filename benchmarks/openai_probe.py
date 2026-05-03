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


def classify_tool_response(payload: dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices:
        return "empty"
    message = choices[0].get("message", {})
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for call in tool_calls:
            if not isinstance(call, dict):
                return "malformed_tool_calls"
            function = call.get("function", {})
            if not isinstance(function, dict):
                return "malformed_tool_calls"
            args = function.get("arguments", "")
            try:
                json.loads(args)
            except Exception:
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
        payload = response.json()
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
        "tool_choice": "auto",
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
    }
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            response = client.post(_chat_completions_url(base_url), json=payload)
        shape = classify_tool_response(response.json())
        elapsed = time.monotonic() - started
        return ProbeResult(
            name="tool_shape",
            ok=response.status_code < 400 and shape == "valid_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape=shape,
        )
    except Exception as exc:
        return _error_result(name="tool_shape", started=started, error=exc)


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
