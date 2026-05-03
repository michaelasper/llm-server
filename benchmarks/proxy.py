from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response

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
    for choice in choices:
        message = choice.get("message", {})
        calls = message.get("tool_calls")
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


def create_proxy_app(*, target_base_url: str, trace_path: Path) -> FastAPI:
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request) -> Response:
        started = time.monotonic()
        body = await request.body()
        request_json = _decode_json_body(body)
        target_url = f"{target_base_url.rstrip('/')}/{path}"

        async with httpx.AsyncClient(timeout=None) as client:
            upstream = await client.request(
                request.method,
                target_url,
                params=request.query_params,
                content=body,
                headers=_forward_headers(dict(request.headers)),
            )

        response_json = _decode_response_json(upstream)
        append_jsonl(
            trace_path,
            {
                "path": "/" + path,
                "method": request.method,
                "status_code": upstream.status_code,
                "elapsed_seconds": time.monotonic() - started,
                "request_headers": redact_headers(dict(request.headers)),
                "request_metrics": classify_proxy_payload(request_json or {}),
                "response_metrics": classify_proxy_payload(response_json or {}),
                "request_json": request_json,
                "response_json": response_json,
                "response_text_prefix": upstream.text[:2000] if response_json is None else "",
            },
        )
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_response_headers(dict(upstream.headers)),
            media_type=upstream.headers.get("content-type"),
        )

    return app


def _decode_json_body(body: bytes) -> dict[str, Any] | None:
    if not body:
        return None
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _decode_response_json(response: httpx.Response) -> dict[str, Any] | None:
    try:
        payload = response.json()
    except json.JSONDecodeError:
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
