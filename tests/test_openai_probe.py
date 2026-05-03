import json

import httpx

from benchmarks.config import RequestDefaults
from benchmarks.openai_probe import (
    classify_tool_response,
    estimate_tokens,
    parse_sse_chunks,
    run_chat_probe,
    run_tool_shape_probe,
)


DEFAULTS = RequestDefaults(temperature=0.0, top_p=1.0, max_tokens=16, timeout_seconds=5)


def test_estimate_tokens_is_deterministic():
    assert estimate_tokens("one two three four") == 4


def test_parse_sse_chunks_extracts_content():
    body = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            "data: [DONE]",
        ]
    )
    chunks = parse_sse_chunks(body)
    assert chunks == ["hello", " world"]


def test_classify_tool_response_valid_tool_calls():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": json.dumps({"key": "alpha"})},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "valid_tool_calls"


def test_classify_tool_response_text_fallback():
    payload = {"choices": [{"message": {"content": "I would call lookup_value."}}]}
    assert classify_tool_response(payload) == "text_fallback"


def test_classify_tool_response_malformed_tool_calls():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": "{invalid"},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_wrong_tool_name_is_malformed():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "other_tool", "arguments": json.dumps({"key": "alpha"})},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_missing_tool_name_is_malformed():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"arguments": json.dumps({"key": "alpha"})},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_non_string_args_are_malformed():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": {"key": "alpha"}},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_scalar_json_args_are_malformed():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": json.dumps("alpha")},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_array_json_args_are_malformed():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": json.dumps(["alpha"])},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "malformed_tool_calls"


def test_classify_tool_response_empty():
    assert classify_tool_response({"choices": []}) == "empty"


def test_run_chat_probe_stream_records_ttft_from_first_content_chunk():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            content=(
                'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    result = run_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="stream_probe",
        prompt="Say hello",
        stream=True,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.status_code == 200
    assert result.response_shape == "stream"
    assert result.ttft_seconds is not None
    assert result.ttft_seconds <= result.elapsed_seconds
    assert result.output_tokens == 2


def test_run_chat_probe_preserves_non_json_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="backend exploded")

    result = run_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="chat_probe",
        prompt="Say hello",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 500
    assert "backend exploded" in result.error


def test_run_chat_probe_preserves_openai_json_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad"}})

    result = run_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="chat_probe",
        prompt="Say hello",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 400
    assert result.error == "bad"


def test_run_chat_probe_preserves_json_parse_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    result = run_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="chat_probe",
        prompt="Say hello",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 200
    assert "Invalid JSON response" in result.error
    assert "not json" in result.error


def test_run_tool_shape_probe_preserves_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 503
    assert result.error == "unavailable"


def test_run_tool_shape_probe_preserves_non_json_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="tool backend exploded")

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 500
    assert "tool backend exploded" in result.error


def test_run_tool_shape_probe_preserves_json_parse_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.status_code == 200
    assert "Invalid JSON response" in result.error
    assert "not json" in result.error
