import json

import httpx

from benchmarks.config import RequestDefaults
from benchmarks.openai_probe import (
    DEEPSEEK_V4_EOS,
    build_deepseek_legacy_tool_prompt,
    build_deepseek_v4_dsml_tool_prompt,
    build_context_recall_prompt,
    classify_deepseek_legacy_tool_response,
    classify_deepseek_v4_dsml_tool_response,
    classify_stream_tool_response,
    classify_tool_response,
    estimate_tokens,
    parse_sse_chunks,
    parse_deepseek_legacy_tool_calls,
    parse_deepseek_v4_dsml_tool_calls,
    run_chat_probe,
    run_context_lifecycle_probe,
    run_context_recall_probe,
    run_adversarial_chat_probe,
    run_context_recall_stream_probe,
    run_deepseek_legacy_tool_probe,
    run_deepseek_v4_dsml_tool_probe,
    run_json_object_probe,
    run_long_context_recall_probe,
    run_multi_turn_probe,
    run_streaming_tool_shape_probe,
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


def test_deepseek_v4_dsml_prompt_uses_native_completion_template():
    prompt = build_deepseek_v4_dsml_tool_prompt(prompt="Use the lookup_value tool for key alpha.")

    assert prompt.startswith("<｜begin▁of▁sentence｜>\n\n## Tools")
    assert "<｜DSML｜tool_calls>" in prompt
    assert '"name": "lookup_value"' in prompt
    assert prompt.endswith("<｜User｜>Use the lookup_value tool for key alpha.<｜Assistant｜></think>")


def test_deepseek_v4_dsml_prompt_can_enable_thinking_transition():
    prompt = build_deepseek_v4_dsml_tool_prompt(
        prompt="Use the lookup_value tool for key alpha.",
        system_prompt="You are a tool-using assistant.",
        thinking_mode="thinking",
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>You are a tool-using assistant.\n\n## Tools")
    assert prompt.endswith("<｜User｜>Use the lookup_value tool for key alpha.<｜Assistant｜><think>")


def test_parse_deepseek_v4_dsml_tool_calls():
    text = (
        "\n\n<｜DSML｜tool_calls>\n"
        '<｜DSML｜invoke name="lookup_value">\n'
        '<｜DSML｜parameter name="key" string="true">alpha</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>"
    )

    tool_calls = parse_deepseek_v4_dsml_tool_calls(text)

    assert tool_calls == [
        {
            "type": "function",
            "function": {"name": "lookup_value", "arguments": json.dumps({"key": "alpha"}, ensure_ascii=False)},
        }
    ]
    assert classify_deepseek_v4_dsml_tool_response(text) == "valid_dsml_tool_calls"


def test_classify_deepseek_v4_dsml_tool_response_rejects_text_fallback():
    assert classify_deepseek_v4_dsml_tool_response("I would call lookup_value with key alpha.") == "dsml_text_fallback"


def test_deepseek_legacy_tool_prompt_uses_rapid_parser_format():
    prompt = build_deepseek_legacy_tool_prompt(prompt="Use the lookup_value tool for key alpha.")

    assert prompt.startswith("<｜begin▁of▁sentence｜>You are a tool-using assistant.")
    assert "<｜tool▁calls▁begin｜>" in prompt
    assert "<｜tool▁call▁begin｜>function<｜tool▁sep｜>lookup_value" in prompt
    assert prompt.endswith("<｜User｜>Use the lookup_value tool for key alpha.<｜Assistant｜></think>")


def test_parse_deepseek_legacy_tool_calls():
    text = (
        "<｜tool▁calls▁begin｜>\n"
        "<｜tool▁call▁begin｜>function<｜tool▁sep｜>lookup_value\n"
        "```json\n"
        '{"key": "alpha"}\n'
        "```<｜tool▁call▁end｜>\n"
        "<｜tool▁calls▁end｜>"
    )

    tool_calls = parse_deepseek_legacy_tool_calls(text)

    assert tool_calls == [
        {
            "type": "function",
            "function": {"name": "lookup_value", "arguments": json.dumps({"key": "alpha"}, ensure_ascii=False)},
        }
    ]
    assert classify_deepseek_legacy_tool_response(text) == "valid_deepseek_tool_calls"


def test_classify_stream_tool_response_valid_tool_calls():
    deltas = [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "type": "function",
                    "function": {"name": "lookup_value", "arguments": '{"key"'},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": ': "alpha"}'}}]},
    ]

    assert classify_stream_tool_response(deltas) == "valid_stream_tool_calls"


def test_classify_stream_tool_response_detects_text_fallback():
    deltas = [{"content": '[Calling tool: lookup_value({"key": "alpha"})]'}]

    assert classify_stream_tool_response(deltas) == "stream_text_fallback"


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


def test_run_streaming_tool_shape_probe_requires_structured_streaming_tool_calls():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "lookup_value"}}
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "lookup_value", "arguments": '{"key"'},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ': "alpha"}'}}]}}]},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body)

    result = run_streaming_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.status_code == 200
    assert result.response_shape == "valid_stream_tool_calls"
    assert result.ttft_seconds is not None


def test_run_streaming_tool_shape_probe_rejects_prose_tool_fallback():
    def handler(request: httpx.Request) -> httpx.Response:
        body = 'data: {"choices":[{"delta":{"content":"[Calling tool: lookup_value({})]"}}]}\n\n'
        return httpx.Response(200, content=body)

    result = run_streaming_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "stream_text_fallback"
    assert "[Calling tool: lookup_value" in (result.response_excerpt or "")


def test_run_deepseek_v4_dsml_tool_probe_uses_completions_and_native_sampling():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert str(request.url) == "http://test-server/v1/completions"
        assert payload["temperature"] == 1.0
        assert payload["top_p"] == 1.0
        assert payload["stop"] == [DEEPSEEK_V4_EOS]
        assert "<｜DSML｜tool_calls>" in payload["prompt"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": (
                            "\n\n<｜DSML｜tool_calls>\n"
                            '<｜DSML｜invoke name="lookup_value">\n'
                            '<｜DSML｜parameter name="key" string="true">alpha</｜DSML｜parameter>\n'
                            "</｜DSML｜invoke>\n"
                            "</｜DSML｜tool_calls>"
                        )
                    }
                ]
            },
        )

    result = run_deepseek_v4_dsml_tool_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.response_shape == "valid_dsml_tool_calls"
    assert result.response_excerpt is not None


def test_run_deepseek_v4_dsml_tool_probe_records_text_fallback_excerpt():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"text": "I would call lookup_value with key alpha."}]})

    result = run_deepseek_v4_dsml_tool_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "dsml_text_fallback"
    assert result.response_excerpt == "I would call lookup_value with key alpha."


def test_run_deepseek_legacy_tool_probe_uses_completions():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert str(request.url) == "http://test-server/v1/completions"
        assert payload["temperature"] == 1.0
        assert payload["stop"] == [DEEPSEEK_V4_EOS]
        assert "<｜tool▁calls▁begin｜>" in payload["prompt"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": (
                            "<｜tool▁calls▁begin｜>\n"
                            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>lookup_value\n"
                            "```json\n"
                            '{"key": "alpha"}\n'
                            "```<｜tool▁call▁end｜>\n"
                            "<｜tool▁calls▁end｜>"
                        )
                    }
                ]
            },
        )

    result = run_deepseek_legacy_tool_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.response_shape == "valid_deepseek_tool_calls"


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


def test_run_tool_shape_probe_can_force_required_tool_choice():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "lookup_value"}}
        return httpx.Response(
            200,
            json={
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
            },
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_required",
        required=True,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "tool_required"
    assert result.response_shape == "valid_tool_calls"
    assert "lookup_value" in (result.response_excerpt or "")


def test_run_tool_shape_probe_can_send_system_prompt():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert [message["role"] for message in payload["messages"]] == ["system", "user"]
        assert "OpenAI-compatible tool calling" in payload["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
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
            },
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_required_system",
        required=True,
        system_prompt="OpenAI-compatible tool calling required.",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.response_shape == "valid_tool_calls"


def test_run_tool_shape_probe_can_omit_tool_choice_for_deepseek_compat():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "tool_choice" not in payload
        return httpx.Response(
            200,
            json={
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
            },
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_no_choice",
        include_tool_choice=False,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.response_shape == "valid_tool_calls"


def test_run_tool_shape_probe_can_use_custom_tool_name_and_schema():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        function = payload["tools"][0]["function"]
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "get_current_weather"}}
        assert function["name"] == "get_current_weather"
        assert "location" in function["parameters"]["properties"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "get_current_weather",
                                        "arguments": json.dumps({"location": "San Francisco, CA"}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_required_weather",
        required=True,
        tool_name="get_current_weather",
        tool_description="Get the current weather for a location.",
        tool_parameters={
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
        prompt="Use the get_current_weather tool for San Francisco, CA.",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.response_shape == "valid_tool_calls"


def test_run_tool_shape_probe_preserves_text_fallback_excerpt():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "I would call lookup_value with key alpha."}}]},
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_required",
        required=True,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "text_fallback"
    assert result.response_excerpt == "I would call lookup_value with key alpha."


def test_run_tool_shape_probe_can_prefix_long_context():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = payload["messages"][0]["content"]
        assert "LONG_CONTEXT_TOOL_MARKER=tool-32k" in content
        assert "Use the lookup_value tool for key alpha." in content
        assert len(content.split()) >= 30
        return httpx.Response(
            200,
            json={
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
            },
        )

    result = run_tool_shape_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="tool_required_32k",
        required=True,
        context_tokens=32,
        context_marker="tool-32k",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "tool_required_32k"


def test_run_multi_turn_probe_sends_system_and_user_messages():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert [message["role"] for message in payload["messages"]] == ["system", "user", "assistant", "user"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "memory ok"}}]})

    result = run_multi_turn_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "multi_turn"
    assert result.response_shape == "chat"


def test_run_adversarial_chat_probe_builds_growing_seeded_transcript():
    calls = []
    facts = {}

    def parse_fact(content: str, label: str) -> str:
        prefix = f"- {label}: "
        for line in content.splitlines():
            if line.startswith(prefix):
                return line.removeprefix(prefix)
        raise AssertionError(f"missing {label} in prompt: {content}")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        last_user = payload["messages"][-1]["content"]
        if not facts:
            for label in ("nonce", "dog_name", "companion", "place", "object", "sensory_detail", "banned_phrase", "ending_word"):
                facts[label] = parse_fact(last_user, label)

        dog = facts["dog_name"]
        companion = facts["companion"]
        place = facts["place"]
        object_name = facts["object"]
        sensory = facts["sensory_detail"]
        nonce = facts["nonce"]
        banned = facts["banned_phrase"]
        ending = facts["ending_word"]
        turn = len(calls)
        responses = {
            1: (
                f"{dog} met {companion} at {place} with the {object_name}. "
                f"The moment carried {sensory}."
            ),
            2: (
                f"- The revision keeps {dog} with {companion}.\n"
                f"- It makes {place} and the {object_name} clearer.\n"
                f"Revision: {dog} found {companion} at {place}. The {object_name} gleamed. "
                f"{sensory} moved through the scene. They walked home."
            ),
            3: (
                f"change: kept {dog} and {companion} together.\n"
                f"change: retained {place} and the {object_name}.\n"
                f"change: carried forward {sensory}."
            ),
            4: (
                f"{dog} padded beside {companion}. They reached {place}. "
                f"The {object_name} shone softly. {sensory} drifted around them. "
                f"The nonce was {nonce}."
            ),
            5: (
                f"{dog} met {companion} at {place} with the {object_name} and {sensory}, "
                f"while avoiding {banned}."
            ),
            6: (
                f"{dog} and {companion} carried the {object_name} away from {place}. "
                f"They remembered {sensory} and rested with {ending}."
            ),
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": responses[turn]}}]})

    result = run_adversarial_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        seed="unit-seed",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "adversarial_chat"
    assert result.response_shape == "adversarial_chat"
    assert "seed=unit-seed" in result.response_excerpt
    assert len(calls) == 6
    assert [len(call["messages"]) for call in calls] == [2, 4, 6, 8, 10, 12]
    assert [message["role"] for message in calls[-1]["messages"][:4]] == ["system", "user", "assistant", "user"]
    assert facts["banned_phrase"] not in calls[1]["messages"][2]["content"]
    editor_prompt = calls[2]["messages"][-1]["content"]
    assert f"exact dog_name {facts['dog_name']}" in editor_prompt
    assert f"exact companion {facts['companion']}" in editor_prompt
    final_prompt = calls[5]["messages"][-1]["content"]
    assert f"exact ending_word {facts['ending_word']}; do not add any word after it" in final_prompt


def test_run_adversarial_chat_probe_fails_canned_output():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "local benchmark ready"}}]})

    result = run_adversarial_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        seed="unit-seed",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "adversarial_canned_output"
    assert "turn 1" in result.error


def test_run_adversarial_chat_probe_fails_exact_repeated_output():
    facts = {}

    def parse_fact(content: str, label: str) -> str:
        prefix = f"- {label}: "
        for line in content.splitlines():
            if line.startswith(prefix):
                return line.removeprefix(prefix)
        raise AssertionError(f"missing {label} in prompt: {content}")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        last_user = payload["messages"][-1]["content"]
        if not facts:
            for label in ("dog_name", "companion", "place", "object", "sensory_detail"):
                facts[label] = parse_fact(last_user, label)
        repeated = (
            f"{facts['dog_name']} met {facts['companion']} at {facts['place']} "
            f"with the {facts['object']}. The moment carried {facts['sensory_detail']}."
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": repeated}}]})

    result = run_adversarial_chat_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        seed="unit-seed",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "adversarial_repetition"
    assert "turn 2" in result.error


def test_run_json_object_probe_requires_parseable_json_object():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"ok","value":17}'}}]})

    result = run_json_object_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "json_object"
    assert result.response_shape == "json_object"


def test_run_json_object_probe_can_prefix_long_context():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = payload["messages"][0]["content"]
        assert payload["response_format"] == {"type": "json_object"}
        assert "LONG_CONTEXT_JSON_MARKER=json-32k" in content
        assert 'Return exactly a JSON object with keys "status" and "value".' in content
        assert len(content.split()) >= 30
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"status":"ok","value":17}'}}]})

    result = run_json_object_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="json_object_32k",
        context_tokens=32,
        context_marker="json-32k",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "json_object_32k"


def test_run_json_object_probe_rejects_text_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "status ok"}}]})

    result = run_json_object_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "text_fallback"
    assert result.response_excerpt == "status ok"


def test_run_long_context_recall_probe_checks_marker():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "HEAD_CONTEXT_MARKER=cedar-91" in payload["messages"][0]["content"]
        assert "TAIL_CONTEXT_MARKER=maple-91" in payload["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "cedar-91 maple-91"}}]})

    result = run_long_context_recall_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "long_context_recall"


def test_run_context_recall_probe_uses_requested_probe_size_and_markers():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = payload["messages"][0]["content"]
        assert estimate_tokens(content) >= 96
        assert "HEAD_CONTEXT_MARKER=head-value" in content
        assert "TAIL_CONTEXT_MARKER=tail-value" in content
        return httpx.Response(200, json={"choices": [{"message": {"content": "head-value tail-value"}}]})

    result = run_context_recall_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="context_recall_test",
        target_tokens=96,
        head_marker="head-value",
        tail_marker="tail-value",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "context_recall_test"


def test_run_context_recall_stream_probe_records_ttft_and_checks_markers():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        content = payload["messages"][0]["content"]
        assert estimate_tokens(content) >= 96
        assert "HEAD_CONTEXT_MARKER=head-stream" in content
        assert "TAIL_CONTEXT_MARKER=tail-stream" in content
        return httpx.Response(
            200,
            content=(
                'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"head-stream"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" tail-stream"}}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    result = run_context_recall_stream_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="context_recall_stream_test",
        target_tokens=96,
        head_marker="head-stream",
        tail_marker="tail-stream",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "context_recall_stream_test"
    assert result.status_code == 200
    assert result.response_shape == "stream"
    assert result.ttft_seconds is not None
    assert result.ttft_seconds <= result.elapsed_seconds


def test_run_context_recall_stream_probe_fails_when_marker_is_missing():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=(
                'data: {"choices":[{"delta":{"content":"head-stream only"}}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    result = run_context_recall_stream_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="context_recall_stream_test",
        target_tokens=96,
        head_marker="head-stream",
        tail_marker="tail-stream",
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "stream"
    assert "head-stream only" in (result.response_excerpt or "")


def test_run_context_lifecycle_probe_grows_messages_and_recalls_markers():
    request_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        request_payloads.append(payload)
        messages = payload["messages"]
        last_message = messages[-1]["content"]
        if len(request_payloads) == 1:
            assert "HEAD_CONTEXT_MARKER=life-head" in last_message
            assert "TAIL_CONTEXT_MARKER=life-tail" in last_message
            return httpx.Response(200, json={"choices": [{"message": {"content": "lifecycle-seeded"}}]})
        if "lifecycle-turn-1-ok" in last_message:
            return httpx.Response(200, json={"choices": [{"message": {"content": "lifecycle-turn-1-ok"}}]})
        if "lifecycle-turn-2-ok" in last_message:
            assert any("lifecycle-turn-1-ok" in item.get("content", "") for item in messages)
            return httpx.Response(200, json={"choices": [{"message": {"content": "lifecycle-turn-2-ok"}}]})
        assert "Now recall the original markers" in last_message
        assert any("lifecycle-turn-2-ok" in item.get("content", "") for item in messages)
        return httpx.Response(200, json={"choices": [{"message": {"content": "life-head life-tail"}}]})

    result = run_context_lifecycle_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="context_lifecycle_test",
        target_tokens=96,
        head_marker="life-head",
        tail_marker="life-tail",
        grow_turns=2,
        tool_result_tokens=12,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is True
    assert result.name == "context_lifecycle_test"
    assert result.response_shape == "context_lifecycle"
    assert len(request_payloads) == 4


def test_run_context_lifecycle_probe_fails_when_final_recall_misses_marker():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        last_message = payload["messages"][-1]["content"]
        if "lifecycle-turn-1-ok" in last_message:
            return httpx.Response(200, json={"choices": [{"message": {"content": "lifecycle-turn-1-ok"}}]})
        if "Now recall the original markers" in last_message:
            return httpx.Response(200, json={"choices": [{"message": {"content": "wrong marker"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "lifecycle-seeded"}}]})

    result = run_context_lifecycle_probe(
        base_url="http://test-server/v1",
        model="test-model",
        defaults=DEFAULTS,
        name="context_lifecycle_test",
        target_tokens=32,
        head_marker="life-head",
        tail_marker="life-tail",
        grow_turns=1,
        tool_result_tokens=4,
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.response_shape == "context_lifecycle_failed"
    assert result.error == "final recall missed original lifecycle markers"


def test_build_context_recall_prompt_requires_both_head_and_tail_markers():
    prompt = build_context_recall_prompt(target_tokens=12, head_marker="alpha-head", tail_marker="omega-tail")

    assert "HEAD_CONTEXT_MARKER=alpha-head" in prompt
    assert "TAIL_CONTEXT_MARKER=omega-tail" in prompt
    assert prompt.endswith("Reply with only: alpha-head omega-tail")
    assert "head-0" not in prompt
    assert "middle-0" not in prompt
    assert "tail-0" not in prompt
