from pathlib import Path

import pytest

from benchmarks.proxy import classify_proxy_payload, create_proxy_app, redact_headers


def test_redact_headers_removes_authorization():
    headers = redact_headers({"authorization": "Bearer secret", "content-type": "application/json"})
    assert headers["authorization"] == "[redacted]"
    assert headers["content-type"] == "application/json"


def test_classify_proxy_payload_counts_tool_definitions():
    payload = {"tools": [{"type": "function"}, {"type": "function"}]}
    assert classify_proxy_payload(payload)["tool_definitions"] == 2


def test_classify_proxy_payload_counts_assistant_tool_calls():
    payload = {"choices": [{"message": {"tool_calls": [{"id": "call_1"}]}}]}
    assert classify_proxy_payload(payload)["assistant_tool_calls"] == 1


def test_create_proxy_app_requires_keyword_arguments():
    with pytest.raises(TypeError):
        create_proxy_app("http://127.0.0.1:8000", Path("trace.jsonl"))
