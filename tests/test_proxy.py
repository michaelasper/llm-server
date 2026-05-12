import asyncio
import gzip
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": "bad"},
        {"choices": [None]},
        {"choices": ["bad"]},
        {"choices": [{"message": "bad"}]},
        {"choices": [{"message": {"tool_calls": "bad"}}]},
    ],
)
def test_classify_proxy_payload_ignores_malformed_choices(payload):
    assert classify_proxy_payload(payload)["assistant_tool_calls"] == 0


def test_create_proxy_app_requires_keyword_arguments():
    with pytest.raises(TypeError):
        create_proxy_app("http://127.0.0.1:8000", Path("trace.jsonl"))


def test_proxy_handles_invalid_json_and_utf8_without_crashing(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    app = create_proxy_app(target_base_url="http://upstream.test", trace_path=trace_path)
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: _FakeAsyncClient(_FakeResponse([b"\xff"])))

    response = TestClient(app).post("/v1/chat/completions", content=b"\xff")

    assert response.status_code == 200
    assert response.content == b"\xff"
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["request_json"] is None
    assert trace["response_json"] is None
    assert trace["response_text_prefix"] == ""


def test_proxy_normalizes_openai_message_content_parts_when_enabled(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    fake_client = _FakeAsyncClient(_FakeResponse([b'{"ok":true}']))
    app = create_proxy_app(
        target_base_url="http://upstream.test",
        trace_path=trace_path,
        normalize_message_content=True,
    )
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read the file."},
                        {"type": "text", "text": "Return only the value."},
                    ],
                },
                {"role": "assistant", "content": "ok"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
            ],
        },
    )

    assert response.status_code == 200
    forwarded = json.loads(fake_client.stream_kwargs["content"])
    assert forwarded["messages"][0]["content"] == "Read the file.\nReturn only the value."
    assert forwarded["messages"][1]["content"] == "ok"
    assert forwarded["messages"][2]["content"] == ""
    assert forwarded["messages"][2]["tool_calls"] == [{"id": "call_1"}]
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["request_json"] == forwarded


def test_proxy_merges_system_messages_when_enabled(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    fake_client = _FakeAsyncClient(_FakeResponse([b'{"ok":true}']))
    app = create_proxy_app(
        target_base_url="http://upstream.test",
        trace_path=trace_path,
        normalize_message_content=True,
        normalize_system_messages=True,
    )
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={
            "stream": True,
            "messages": [
                {"role": "system", "content": "Identity block."},
                {"role": "system", "content": [{"type": "text", "text": "Workspace block."}]},
                {"role": "user", "content": [{"type": "text", "text": "Read src/config.py."}]},
            ],
        },
    )

    assert response.status_code == 200
    forwarded = json.loads(fake_client.stream_kwargs["content"])
    assert [message["role"] for message in forwarded["messages"]] == ["system", "user"]
    assert forwarded["messages"][0]["content"] == "Identity block.\n\nWorkspace block."
    assert forwarded["messages"][1]["content"] == "Read src/config.py."
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["request_json"] == forwarded


def test_proxy_leaves_openai_message_content_parts_by_default(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    fake_client = _FakeAsyncClient(_FakeResponse([b'{"ok":true}']))
    app = create_proxy_app(target_base_url="http://upstream.test", trace_path=trace_path)
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)
    payload = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]}

    response = TestClient(app).post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert json.loads(fake_client.stream_kwargs["content"]) == payload


def test_streaming_proxy_passes_chunks_and_writes_trace(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    chunks = [
        b'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1"}]}}]}\n\n',
        b'data: {"choices":[{"message":{"tool_calls":[{"id":"call_2"}]}}]}\n\n',
    ]
    app = create_proxy_app(target_base_url="http://upstream.test", trace_path=trace_path)
    fake_client = _FakeAsyncClient(_FakeResponse(chunks, headers={"content-type": "text/event-stream"}))
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    with TestClient(app).stream(
        "POST",
        "/v1/chat/completions",
        json={"stream": True, "tools": [{"type": "function"}]},
    ) as response:
        body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert body == b"".join(chunks)
    assert fake_client.used_stream
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["response_text_prefix"] == b"".join(chunks).decode()
    assert trace["request_metrics"]["tool_definitions"] == 1
    assert trace["response_metrics"]["assistant_tool_calls"] == 2


def test_streaming_proxy_emits_openai_heartbeat_chunks_without_tracing_them(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    chunks = [b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n']
    app = create_proxy_app(
        target_base_url="http://upstream.test",
        trace_path=trace_path,
        stream_heartbeat_seconds=0.01,
    )
    fake_client = _FakeAsyncClient(
        _FakeResponse(
            chunks,
            headers={"content-type": "text/event-stream"},
            chunk_delay_seconds=0.03,
        )
    )
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    with TestClient(app).stream(
        "POST",
        "/v1/chat/completions",
        json={"stream": True, "model": "test-model"},
    ) as response:
        body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert b": keepalive\n\n" not in body
    assert b'"id":"chatcmpl-proxy-heartbeat"' in body
    assert b'"model":"test-model"' in body
    assert b'"choices":[{"index":0,"delta":{}}]' in body
    assert body.endswith(chunks[0])
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["response_text_prefix"] == chunks[0].decode()


def test_proxy_decodes_encoded_upstream_body_when_stripping_content_encoding(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    decoded_body = b'{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}]}'
    response = _FakeResponse(
        [gzip.compress(decoded_body)],
        decoded_chunks=[decoded_body],
        headers={"content-type": "application/json", "content-encoding": "gzip"},
    )
    app = create_proxy_app(target_base_url="http://upstream.test", trace_path=trace_path)
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: _FakeAsyncClient(response))

    proxied = TestClient(app).post("/v1/chat/completions", json={"messages": []})

    assert proxied.status_code == 200
    assert proxied.content == decoded_body
    assert "content-encoding" not in proxied.headers
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["response_json"] == {"choices": [{"message": {"tool_calls": [{"id": "call_1"}]}}]}
    assert trace["response_metrics"]["assistant_tool_calls"] == 1


def test_proxy_does_not_duplicate_matching_base_path_prefix(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    fake_client = _FakeAsyncClient(_FakeResponse([b'{"data":[]}']))
    app = create_proxy_app(target_base_url="http://upstream.test/v1", trace_path=trace_path)
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    response = TestClient(app).get("/v1/models", params={"limit": "1"})

    assert response.status_code == 200
    assert fake_client.stream_kwargs["url"] == "http://upstream.test/v1/models"
    assert fake_client.stream_kwargs["params"]["limit"] == "1"


def test_proxy_preserves_request_path_when_base_has_no_path(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "proxy.jsonl"
    fake_client = _FakeAsyncClient(_FakeResponse([b'{"data":[]}']))
    app = create_proxy_app(target_base_url="http://upstream.test", trace_path=trace_path)
    monkeypatch.setattr("benchmarks.proxy.httpx.AsyncClient", lambda timeout: fake_client)

    response = TestClient(app).get("/v1/models")

    assert response.status_code == 200
    assert fake_client.stream_kwargs["url"] == "http://upstream.test/v1/models"


class _FakeAsyncClient:
    def __init__(self, response):
        self.response = response
        self.used_stream = False
        self.stream_kwargs = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return None

    async def aclose(self):
        return None

    def stream(self, *args, **kwargs):
        self.used_stream = True
        self.stream_kwargs = kwargs
        return _FakeStreamContext(self.response)


class _FakeStreamContext:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        return self.response

    async def __aexit__(self, exc_type, exc, traceback):
        return None


class _FakeResponse:
    def __init__(self, chunks, status_code=200, headers=None, decoded_chunks=None, chunk_delay_seconds=0):
        self._chunks = chunks
        self._decoded_chunks = decoded_chunks or chunks
        self._chunk_delay_seconds = chunk_delay_seconds
        self.status_code = status_code
        self.headers = headers or {}

    async def aiter_raw(self):
        for chunk in self._chunks:
            if self._chunk_delay_seconds:
                await asyncio.sleep(self._chunk_delay_seconds)
            yield chunk

    async def aiter_bytes(self):
        for chunk in self._decoded_chunks:
            if self._chunk_delay_seconds:
                await asyncio.sleep(self._chunk_delay_seconds)
            yield chunk
