from __future__ import annotations

import json
from typing import Any


def _payload_from_sse_line(line: str) -> dict[str, Any] | None:
    if not line.startswith("data: "):
        return None
    data = line.removeprefix("data: ").strip()
    if data == "[DONE]":
        return None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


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


def parse_sse_chunks(body: str) -> list[str]:
    chunks: list[str] = []
    for line in body.splitlines():
        chunk = _content_from_sse_line(line)
        if chunk is not None:
            chunks.append(chunk)
    return chunks
