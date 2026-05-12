from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx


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
    response_excerpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _AdversarialChatScenario:
    seed: str
    nonce: str
    dog_name: str
    companion: str
    place: str
    object_name: str
    sensory_detail: str
    banned_phrase: str
    ending_word: str


@dataclass(frozen=True)
class _AdversarialTurnFailure:
    shape: str
    error: str


def estimate_tokens(text: str) -> int:
    return len(text.split())


def _body_snippet(body: str, limit: int = 500) -> str:
    text = body.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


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
