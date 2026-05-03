import json

import httpx

from benchmarks.config import RequestDefaults
from benchmarks.openai_probe import (
    classify_tool_response,
    estimate_tokens,
    parse_sse_chunks,
    run_chat_probe,
)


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
        defaults=RequestDefaults(temperature=0.0, top_p=1.0, max_tokens=16, timeout_seconds=5),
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
