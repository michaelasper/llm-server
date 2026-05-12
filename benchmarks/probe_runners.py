from __future__ import annotations

import json
import random
import re
import secrets
import time
from typing import Any

import httpx

from benchmarks.config import RequestDefaults
from benchmarks.probe_classifiers import _is_json_object, classify_stream_tool_response, classify_tool_response
from benchmarks.probe_deepseek import (
    DEEPSEEK_V4_DSML_TEMPERATURE,
    DEEPSEEK_V4_DSML_TOP_P,
    DEEPSEEK_V4_EOS,
    _completions_url,
    _completion_text,
    build_deepseek_legacy_tool_prompt,
    build_deepseek_v4_dsml_tool_prompt,
    classify_deepseek_legacy_tool_response,
    classify_deepseek_v4_dsml_tool_response,
)
from benchmarks.probe_registry import register_probe
from benchmarks.probe_sse import _content_from_sse_line, _delta_from_sse_line
from benchmarks.probe_types import (
    ProbeResult,
    _AdversarialChatScenario,
    _AdversarialTurnFailure,
    _body_snippet,
    _error_result,
    _error_text_from_response,
    _json_payload_or_error,
    _response_error_result,
    estimate_tokens,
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


def tool_response_excerpt(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices", [])
    if not choices:
        return None
    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return _body_snippet(content)
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        return _body_snippet(json.dumps(tool_calls, sort_keys=True))
    return None


def stream_response_excerpt(deltas: list[dict[str, Any]]) -> str | None:
    content = "".join(delta.get("content", "") for delta in deltas if isinstance(delta.get("content"), str))
    if content.strip():
        return _body_snippet(content)
    tool_calls = [delta.get("tool_calls") for delta in deltas if delta.get("tool_calls")]
    if tool_calls:
        return _body_snippet(json.dumps(tool_calls, sort_keys=True))
    return None


@register_probe("deepseek_legacy_tool")
def run_deepseek_legacy_tool_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "deepseek_legacy_tool_required",
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    payload = {
        "model": model,
        "prompt": build_deepseek_legacy_tool_prompt(prompt="Use the lookup_value tool for key alpha."),
        "temperature": DEEPSEEK_V4_DSML_TEMPERATURE,
        "top_p": DEEPSEEK_V4_DSML_TOP_P,
        "max_tokens": defaults.max_tokens,
        "stop": [DEEPSEEK_V4_EOS],
    }
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            response = client.post(_completions_url(base_url), json=payload)
        elapsed = time.monotonic() - started
        if response.status_code >= 400:
            return _response_error_result(name=name, response=response, started=started, shape="http_error")

        response_payload, json_error = _json_payload_or_error(response)
        if json_error is not None:
            return _response_error_result(name=name, response=response, started=started, shape="error", error=json_error)
        content = _completion_text(response_payload)
        output_tokens = estimate_tokens(content)
        shape = classify_deepseek_legacy_tool_response(content)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and shape == "valid_deepseek_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape=shape,
            response_excerpt=_body_snippet(content) if content.strip() else None,
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


@register_probe("deepseek_v4_dsml_tool")
def run_deepseek_v4_dsml_tool_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "deepseek_dsml_tool_required",
    thinking_mode: str = "chat",
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    payload = {
        "model": model,
        "prompt": build_deepseek_v4_dsml_tool_prompt(
            prompt="Use the lookup_value tool for key alpha.",
            system_prompt=(
                "You are a tool-using assistant. When the user asks you to use an available tool, "
                "output the tool call in DeepSeek DSML format."
            ),
            thinking_mode=thinking_mode,
        ),
        "temperature": DEEPSEEK_V4_DSML_TEMPERATURE,
        "top_p": DEEPSEEK_V4_DSML_TOP_P,
        "max_tokens": defaults.max_tokens,
        "stop": [DEEPSEEK_V4_EOS],
    }
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            response = client.post(_completions_url(base_url), json=payload)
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
        content = _completion_text(response_payload)
        output_tokens = estimate_tokens(content)
        shape = classify_deepseek_v4_dsml_tool_response(content)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and shape == "valid_dsml_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape=shape,
            response_excerpt=_body_snippet(content) if content.strip() else None,
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


@register_probe("chat")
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
            response_excerpt=_body_snippet(content) if isinstance(content, str) and content.strip() else None,
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


@register_probe("tool_shape")
def run_tool_shape_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str = "tool_shape",
    required: bool = False,
    tool_name: str = "lookup_value",
    tool_description: str = "Lookup a value by key.",
    tool_parameters: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    prompt: str = "Use the lookup_value tool for key alpha.",
    context_tokens: int | None = None,
    context_marker: str | None = None,
    include_tool_choice: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    tool_choice: str | dict[str, Any]
    if required:
        tool_choice = {"type": "function", "function": {"name": tool_name}}
    else:
        tool_choice = "auto"
    if context_tokens:
        prompt = _context_prefixed_instruction(
            target_tokens=context_tokens,
            marker_name="LONG_CONTEXT_TOOL_MARKER",
            marker_value=context_marker or name,
            instruction=prompt,
        )
    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    payload = {
        "model": model,
        "messages": messages,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_description,
                    "parameters": tool_parameters
                    or {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
    }
    if include_tool_choice:
        payload["tool_choice"] = tool_choice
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
        shape = classify_tool_response(response_payload, expected_tool_name=tool_name)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and shape == "valid_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape=shape,
            response_excerpt=tool_response_excerpt(response_payload),
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


@register_probe("streaming_tool_shape")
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
            response_excerpt=stream_response_excerpt(deltas),
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


@register_probe("multi_turn")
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


@register_probe("adversarial_chat")
def run_adversarial_chat_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    seed: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    scenario = _build_adversarial_chat_scenario(seed=seed)
    messages = [
        {
            "role": "system",
            "content": (
                "You are participating in a benchmark for multi-turn chat state. "
                "Follow the current user request, preserve named facts from earlier turns, "
                "and do not replace specific facts with generic placeholders."
            ),
        }
    ]
    outputs: list[str] = []
    output_tokens = 0
    last_status_code: int | None = None
    try:
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            for turn_index, prompt in enumerate(_adversarial_chat_turns(scenario), start=1):
                messages.append({"role": "user", "content": prompt})
                response = _post_messages_for_content(
                    client=client,
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    defaults=defaults,
                )
                last_status_code = response["status_code"]
                if not response["ok"]:
                    return _adversarial_chat_result(
                        name="adversarial_chat",
                        started=started,
                        status_code=last_status_code,
                        output_tokens=output_tokens,
                        ok=False,
                        response_shape="adversarial_request_failed",
                        error=f"turn {turn_index} request failed: {response['error']}",
                        response_excerpt=_adversarial_chat_excerpt(scenario, outputs),
                    )

                content = response["content"]
                output_tokens += estimate_tokens(content)
                failure = _validate_adversarial_turn(
                    turn_index=turn_index,
                    content=content,
                    prior_outputs=outputs,
                    scenario=scenario,
                )
                outputs.append(content)
                messages.append({"role": "assistant", "content": content})
                if failure:
                    return _adversarial_chat_result(
                        name="adversarial_chat",
                        started=started,
                        status_code=last_status_code,
                        output_tokens=output_tokens,
                        ok=False,
                        response_shape=failure.shape,
                        error=f"turn {turn_index}: {failure.error}",
                        response_excerpt=_adversarial_chat_excerpt(scenario, outputs),
                    )

        return _adversarial_chat_result(
            name="adversarial_chat",
            started=started,
            status_code=last_status_code,
            output_tokens=output_tokens,
            ok=True,
            response_shape="adversarial_chat",
            error=None,
            response_excerpt=_adversarial_chat_excerpt(scenario, outputs),
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name="adversarial_chat", started=started, error=exc)


@register_probe("json_object")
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


@register_probe("long_context_recall")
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


@register_probe("context_recall")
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


@register_probe("context_recall_stream")
def run_context_recall_stream_probe(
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
    return _run_streaming_content_probe(
        base_url=base_url,
        model=model,
        defaults=defaults,
        name=name,
        messages=[{"role": "user", "content": prompt}],
        is_ok=lambda content: head_marker in content and tail_marker in content,
        response_shape_for=lambda content: "stream",
        transport=transport,
    )


@register_probe("context_lifecycle")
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
                response_excerpt=final["content"],
            )
    except (httpx.HTTPError, OSError) as exc:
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


def _build_adversarial_chat_scenario(*, seed: str | None) -> _AdversarialChatScenario:
    scenario_seed = seed or secrets.token_hex(12)
    rng = random.Random(scenario_seed)
    suffixes = [f"{rng.randrange(1000, 9999)}{rng.choice('abcdefghjkmnpqrstuvwxyz')}" for _ in range(8)]
    dog_roots = ("Bram", "Nori", "Tavi", "Miso", "Zadie", "Kip")
    companion_roots = ("Rin", "Jules", "Sima", "Pax", "Lio", "Vera")
    places = ("blue ferry gate", "copper stair landing", "orchard map kiosk", "glass rain shelter")
    objects = ("tin compass", "green ribbon spool", "brass lunch pail", "paper lantern key")
    sensory = ("pepper rain", "warm slate", "cedar static", "mint fog")
    banned = ("velvet thunder", "paper moon", "silver echo", "orange clock")
    endings = ("glimmer", "hush", "homeward", "starlit")
    return _AdversarialChatScenario(
        seed=scenario_seed,
        nonce=f"adv-{suffixes[0]}-{rng.randrange(10000, 99999)}",
        dog_name=f"{rng.choice(dog_roots)}{suffixes[1]}",
        companion=f"{rng.choice(companion_roots)}{suffixes[2]}",
        place=f"{rng.choice(places)} {suffixes[3]}",
        object_name=f"{rng.choice(objects)} {suffixes[4]}",
        sensory_detail=f"{rng.choice(sensory)} {suffixes[5]}",
        banned_phrase=f"{rng.choice(banned)} {suffixes[6]}",
        ending_word=f"{rng.choice(endings)}{suffixes[7]}",
    )


def _adversarial_chat_turns(scenario: _AdversarialChatScenario) -> list[str]:
    facts = (
        "Probe facts for this run:\n"
        f"- nonce: {scenario.nonce}\n"
        f"- dog_name: {scenario.dog_name}\n"
        f"- companion: {scenario.companion}\n"
        f"- place: {scenario.place}\n"
        f"- object: {scenario.object_name}\n"
        f"- sensory_detail: {scenario.sensory_detail}\n"
        f"- banned_phrase: {scenario.banned_phrase}\n"
        f"- ending_word: {scenario.ending_word}\n"
    )
    return [
        (
            f"{facts}\n"
            "Turn 1: Write a compact poem or story fragment about the dog and companion. "
            "Use the dog_name, companion, place, object, and sensory_detail exactly. "
            "Do not use the banned_phrase."
        ),
        (
            "Turn 2: Critique your previous answer in two brief bullets, then provide a revision. "
            "The revision must preserve the dog_name, companion, place, object, and sensory_detail exactly, "
            "and still avoid the banned_phrase."
        ),
        (
            "Turn 3: As a skeptical editor, list exactly three concrete changes you made. "
            f"Start each line with 'change:' and include the exact dog_name {scenario.dog_name} "
            f"and exact companion {scenario.companion} somewhere in the three lines."
        ),
        (
            "Turn 4: Rewrite again as exactly five short sentences for bedtime. "
            f"Keep the dog_name, companion, place, object, and sensory_detail exactly. Include the nonce {scenario.nonce} once. "
            "Do not use the banned_phrase."
        ),
        (
            "Turn 5: Memory audit. In one sentence, state the dog_name, companion, place, object, "
            "sensory_detail, and the banned_phrase we avoided."
        ),
        (
            "Turn 6: Final adaptation. Write exactly two sentences for a child. "
            f"Keep the dog_name, companion, place, object, and sensory_detail exactly. Do not use the banned_phrase. "
            f"End the final sentence with the exact ending_word {scenario.ending_word}; do not add any word after it."
        ),
    ]


def _validate_adversarial_turn(
    *,
    turn_index: int,
    content: str,
    prior_outputs: list[str],
    scenario: _AdversarialChatScenario,
) -> _AdversarialTurnFailure | None:
    normalized = _normalize_adversarial_text(content)
    if _is_canned_adversarial_output(normalized):
        return _AdversarialTurnFailure("adversarial_canned_output", "response matched a known canned fallback")
    if normalized in {_normalize_adversarial_text(output) for output in prior_outputs}:
        return _AdversarialTurnFailure("adversarial_repetition", "response repeated an earlier turn exactly")

    banned_present = scenario.banned_phrase.lower() in normalized
    if turn_index in (1, 2, 4, 6) and banned_present:
        return _AdversarialTurnFailure("adversarial_instruction_miss", "response used the banned phrase")

    if turn_index == 1:
        return _missing_adversarial_facts(
            content,
            (scenario.dog_name, scenario.companion, scenario.place, scenario.object_name, scenario.sensory_detail),
            shape="adversarial_instruction_miss",
        )
    if turn_index == 2:
        return _missing_adversarial_facts(
            content,
            (scenario.dog_name, scenario.companion, scenario.place, scenario.object_name, scenario.sensory_detail),
            shape="adversarial_instruction_miss",
        )
    if turn_index == 3:
        if normalized.count("change:") < 2:
            return _AdversarialTurnFailure("adversarial_instruction_miss", "editor turn did not list change lines")
        return _missing_adversarial_facts(
            content,
            (scenario.dog_name, scenario.companion),
            shape="adversarial_instruction_miss",
        )
    if turn_index == 4:
        return _missing_adversarial_facts(
            content,
            (scenario.nonce, scenario.dog_name, scenario.companion, scenario.place),
            shape="adversarial_memory_miss",
        )
    if turn_index == 5:
        return _missing_adversarial_facts(
            content,
            (
                scenario.dog_name,
                scenario.companion,
                scenario.place,
                scenario.object_name,
                scenario.sensory_detail,
                scenario.banned_phrase,
            ),
            shape="adversarial_memory_miss",
        )
    if turn_index == 6:
        ending = scenario.ending_word.lower()
        if not normalized.rstrip(".!?").endswith(ending):
            return _AdversarialTurnFailure("adversarial_instruction_miss", "final response missed the requested ending word")
        return _missing_adversarial_facts(
            content,
            (scenario.dog_name, scenario.companion, scenario.place, scenario.object_name, scenario.sensory_detail),
            shape="adversarial_memory_miss",
        )
    return None


def _missing_adversarial_facts(
    content: str,
    required: tuple[str, ...],
    *,
    shape: str,
) -> _AdversarialTurnFailure | None:
    lowered = content.lower()
    missing = [value for value in required if value.lower() not in lowered]
    if missing:
        return _AdversarialTurnFailure(shape, f"response missed required facts: {', '.join(missing)}")
    return None


def _is_canned_adversarial_output(normalized: str) -> bool:
    canned_outputs = {
        "local benchmark ready",
        "hello from rust native backend",
        "hello from the rust native backend",
        "deterministic test backend",
    }
    return normalized in canned_outputs


def _normalize_adversarial_text(content: str) -> str:
    return re.sub(r"\s+", " ", content.strip().lower())


def _adversarial_chat_result(
    *,
    name: str,
    started: float,
    status_code: int | None,
    output_tokens: int,
    ok: bool,
    response_shape: str,
    error: str | None,
    response_excerpt: str | None,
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
        response_shape=response_shape,
        error=error,
        response_excerpt=_body_snippet(response_excerpt) if response_excerpt else None,
    )


def _adversarial_chat_excerpt(scenario: _AdversarialChatScenario, outputs: list[str]) -> str:
    lines = [
        (
            f"seed={scenario.seed} nonce={scenario.nonce} dog={scenario.dog_name} "
            f"companion={scenario.companion} place={scenario.place}"
        )
    ]
    lines.extend(f"turn {index}: {output}" for index, output in enumerate(outputs, start=1))
    return "\n".join(lines)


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
            response_excerpt=_body_snippet(content) if isinstance(content, str) and content.strip() else None,
        )
    except (httpx.HTTPError, OSError) as exc:
        return _error_result(name=name, started=started, error=exc)


def _run_streaming_content_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    messages: list[dict[str, str]],
    is_ok,
    response_shape_for,
    transport: httpx.BaseTransport | None = None,
) -> ProbeResult:
    started = time.monotonic()
    try:
        payload = _messages_payload(model, messages, defaults, extra_payload={"stream": True})
        chunks: list[str] = []
        ttft: float | None = None
        with httpx.Client(timeout=defaults.timeout_seconds, transport=transport) as client:
            with client.stream("POST", _chat_completions_url(base_url), json=payload) as response:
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
            ok=status_code < 400 and bool(content) and is_ok(content),
            status_code=status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=ttft,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape=response_shape_for(content),
            response_excerpt=_body_snippet(content) if content.strip() else None,
        )
    except (httpx.HTTPError, OSError) as exc:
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
    response_excerpt: str | None = None,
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
        response_excerpt=_body_snippet(response_excerpt) if response_excerpt else None,
    )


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
        response_excerpt=_body_snippet(content) if content.strip() else None,
    )
