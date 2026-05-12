from __future__ import annotations

import asyncio
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, Request, Response
from starlette.responses import StreamingResponse

HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
SENSITIVE_HEADERS = {"authorization", "x-api-key"}
STREAM_HEARTBEAT_ID = "chatcmpl-proxy-heartbeat"


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    redacted = dict(headers)
    for key in list(redacted):
        if key.lower() in SENSITIVE_HEADERS:
            redacted[key] = "[redacted]"
    return redacted


def classify_proxy_payload(payload: dict[str, Any]) -> dict[str, int]:
    tools = payload.get("tools")
    choices = payload.get("choices", [])
    assistant_tool_calls = 0
    if not isinstance(choices, list):
        choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message", {})
        delta = choice.get("delta", {})
        calls = []
        if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
            calls.extend(message["tool_calls"])
        if isinstance(delta, dict) and isinstance(delta.get("tool_calls"), list):
            calls.extend(delta["tool_calls"])
        if isinstance(calls, list):
            assistant_tool_calls += len(calls)
    return {
        "tool_definitions": len(tools) if isinstance(tools, list) else 0,
        "assistant_tool_calls": assistant_tool_calls,
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def create_proxy_app(
    *,
    target_base_url: str,
    trace_path: Path,
    normalize_message_content: bool = False,
    normalize_system_messages: bool = False,
    stream_heartbeat_seconds: float | None = None,
) -> FastAPI:
    app = FastAPI()
    heartbeat_interval = _positive_float_or_none(stream_heartbeat_seconds)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request) -> Response:
        started = time.monotonic()
        body = await request.body()
        request_json = _decode_json_body(body)
        if normalize_system_messages:
            request_json = normalize_openai_system_messages(request_json)
        if normalize_message_content:
            request_json = normalize_openai_message_content(request_json)
        if normalize_system_messages or normalize_message_content:
            if request_json is not None:
                body = json.dumps(request_json).encode("utf-8")
        target_url = _join_target_url(target_base_url, path)
        request_headers = dict(request.headers)

        upstream_args = {
            "method": request.method,
            "url": target_url,
            "params": request.query_params,
            "content": body,
            "headers": _forward_headers(request_headers),
        }
        if _is_streaming_request(request_json, request_headers):
            client = httpx.AsyncClient(timeout=None)
            try:
                stream_context = client.stream(**upstream_args)
                upstream = await stream_context.__aenter__()
            except BaseException:
                await client.aclose()
                raise
            chunks: list[bytes] = []
            heartbeat_chunk = _openai_stream_heartbeat_chunk(request_json)

            async def stream_chunks():
                try:
                    async for chunk in _stream_upstream_chunks(
                        upstream,
                        chunks=chunks,
                        heartbeat_interval=heartbeat_interval,
                        heartbeat_chunk=heartbeat_chunk,
                    ):
                        yield chunk
                finally:
                    try:
                        _append_trace(
                            trace_path=trace_path,
                            started=started,
                            request=request,
                            request_headers=request_headers,
                            request_json=request_json,
                            status_code=upstream.status_code,
                            response_headers=dict(upstream.headers),
                            response_body=b"".join(chunks),
                        )
                    finally:
                        await stream_context.__aexit__(None, None, None)
                        await client.aclose()

            return StreamingResponse(
                stream_chunks(),
                status_code=upstream.status_code,
                headers=_response_headers(dict(upstream.headers)),
                media_type=upstream.headers.get("content-type"),
            )

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(**upstream_args) as upstream:
                response_body = b"".join([chunk async for chunk in upstream.aiter_bytes()])

        _append_trace(
            trace_path=trace_path,
            started=started,
            request=request,
            request_headers=request_headers,
            request_json=request_json,
            status_code=upstream.status_code,
            response_headers=dict(upstream.headers),
            response_body=response_body,
        )
        return Response(
            content=response_body,
            status_code=upstream.status_code,
            headers=_response_headers(dict(upstream.headers)),
            media_type=upstream.headers.get("content-type"),
        )

    return app


async def _stream_upstream_chunks(
    upstream: Any,
    *,
    chunks: list[bytes],
    heartbeat_interval: float | None,
    heartbeat_chunk: bytes,
):
    if heartbeat_interval is None:
        async for chunk in upstream.aiter_bytes():
            chunks.append(chunk)
            yield chunk
        return

    upstream_iter = upstream.aiter_bytes().__aiter__()
    pending = asyncio.create_task(upstream_iter.__anext__())
    try:
        while True:
            try:
                chunk = await asyncio.wait_for(asyncio.shield(pending), timeout=heartbeat_interval)
            except asyncio.TimeoutError:
                yield heartbeat_chunk
                continue
            except StopAsyncIteration:
                break

            chunks.append(chunk)
            yield chunk
            pending = asyncio.create_task(upstream_iter.__anext__())
    finally:
        if not pending.done():
            pending.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending


def _positive_float_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if value > 0 else None


def _openai_stream_heartbeat_chunk(request_json: dict[str, Any] | None) -> bytes:
    model = request_json.get("model") if isinstance(request_json, dict) else ""
    payload = {
        "id": STREAM_HEARTBEAT_ID,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model if isinstance(model, str) else "",
        "choices": [{"index": 0, "delta": {}}],
    }
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\n"


def normalize_openai_message_content(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None or not isinstance(payload.get("messages"), list):
        return payload

    normalized = dict(payload)
    normalized_messages = []
    changed = False
    for message in payload["messages"]:
        if not isinstance(message, dict):
            normalized_messages.append(message)
            continue
        content = message.get("content")
        normalized_content = _message_content_to_string(content)
        if normalized_content == content:
            normalized_messages.append(message)
            continue
        updated_message = dict(message)
        updated_message["content"] = normalized_content
        normalized_messages.append(updated_message)
        changed = True

    if not changed:
        return payload
    normalized["messages"] = normalized_messages
    return normalized


def normalize_openai_system_messages(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None or not isinstance(payload.get("messages"), list):
        return payload

    system_messages = [
        message for message in payload["messages"] if isinstance(message, dict) and message.get("role") == "system"
    ]
    if not system_messages:
        return payload

    non_system_messages = [
        message for message in payload["messages"] if not (isinstance(message, dict) and message.get("role") == "system")
    ]
    system_content = "\n\n".join(
        content for message in system_messages if (content := _message_content_to_string(message.get("content")))
    )
    merged_system = dict(system_messages[0])
    merged_system["content"] = system_content
    normalized = dict(payload)
    normalized["messages"] = [merged_system, *non_system_messages]
    return normalized


def _message_content_to_string(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts = [_content_part_to_text(part) for part in content]
        return "\n".join(part for part in parts if part)
    return str(content)


def _content_part_to_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        text = part.get("text")
        if isinstance(text, str):
            return text
        input_text = part.get("input_text")
        if isinstance(input_text, str):
            return input_text
        return json.dumps(part, sort_keys=True)
    return str(part)


def _join_target_url(target_base_url: str, path: str) -> str:
    parsed = urlsplit(target_base_url.rstrip("/"))
    base_path = parsed.path.rstrip("/")
    request_path = f"/{path.lstrip('/')}"
    if base_path and _path_has_prefix(request_path, base_path):
        target_path = request_path
    elif base_path:
        target_path = f"{base_path}/{path.lstrip('/')}"
    else:
        target_path = request_path
    return urlunsplit((parsed.scheme, parsed.netloc, target_path, "", ""))


def _path_has_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}/")


def _decode_json_body(body: bytes) -> dict[str, Any] | None:
    if not body:
        return None
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _forward_headers(headers: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in headers.items() if key.lower() not in HOP_BY_HOP_HEADERS}


def _response_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "content-encoding"
    }


def _is_streaming_request(request_json: dict[str, Any] | None, headers: dict[str, str]) -> bool:
    if request_json and request_json.get("stream") is True:
        return True
    accept = headers.get("accept", "")
    return "text/event-stream" in accept.lower()


def _append_trace(
    *,
    trace_path: Path,
    started: float,
    request: Request,
    request_headers: dict[str, str],
    request_json: dict[str, Any] | None,
    status_code: int,
    response_headers: dict[str, str],
    response_body: bytes,
) -> None:
    response_text = _decode_text(response_body)
    response_json = _decode_json_body(response_body)
    response_metrics = _classify_response_body(response_body, response_headers)
    append_jsonl(
        trace_path,
        {
            "path": request.url.path,
            "method": request.method,
            "status_code": status_code,
            "elapsed_seconds": time.monotonic() - started,
            "request_headers": redact_headers(request_headers),
            "request_metrics": classify_proxy_payload(request_json or {}),
            "response_metrics": response_metrics,
            "request_json": request_json,
            "response_json": response_json,
            "response_text_prefix": response_text[:2000] if response_text and response_json is None else "",
        },
    )


def _classify_response_body(body: bytes, headers: dict[str, str]) -> dict[str, int]:
    content_type = headers.get("content-type", "")
    if "text/event-stream" in content_type.lower():
        return _classify_sse_body(body)
    return classify_proxy_payload(_decode_json_body(body) or {})


def _classify_sse_body(body: bytes) -> dict[str, int]:
    text = _decode_text(body)
    if text is None:
        return {"tool_definitions": 0, "assistant_tool_calls": 0}
    metrics = {"tool_definitions": 0, "assistant_tool_calls": 0}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            continue
        payload = _decode_json_text(data)
        if payload is None:
            continue
        chunk_metrics = classify_proxy_payload(payload)
        metrics["tool_definitions"] += chunk_metrics["tool_definitions"]
        metrics["assistant_tool_calls"] += chunk_metrics["assistant_tool_calls"]
    return metrics


def _decode_json_text(text: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _decode_text(body: bytes) -> str | None:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return None
