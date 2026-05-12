from __future__ import annotations

from dataclasses import replace
from typing import Any

from benchmarks.config import BenchmarkConfig, EngineModelPair

CONTEXT_RECALL_TOKEN_BUDGETS = {
    "context_recall_32k": 30_720,
    "context_recall_135k": 126_976,
    "context_recall_200k": 188_416,
}

DIRECT_API_PROBE_NAMES = ("chat_short", "chat_stream", "throughput_short", "tool_shape")


def run_direct_api_probes(
    config: BenchmarkConfig,
    pair: EngineModelPair,
    base_url: str,
    *,
    served_model: str | None = None,
    probe_names: tuple[str, ...] = DIRECT_API_PROBE_NAMES,
    fail_fast_probe_names: tuple[str, ...] = (),
    request_timeout_seconds: int | None = None,
) -> list[dict[str, Any]]:
    import benchmarks.run_bench as _rb

    defaults = (
        replace(config.request_defaults, timeout_seconds=request_timeout_seconds)
        if request_timeout_seconds
        else config.request_defaults
    )
    model_name = served_model or pair.served_model
    probes = {
        "chat_short": lambda: _rb.run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="chat_short",
            prompt="Answer with exactly: local benchmark ready",
        ).to_dict(),
        "chat_stream": lambda: _rb.run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="chat_stream",
            prompt="Count from one to ten.",
            stream=True,
        ).to_dict(),
        "throughput_short": lambda: _rb.run_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="throughput_short",
            prompt="Write a concise paragraph about local inference benchmarking.",
        ).to_dict(),
        "tool_shape": lambda: _rb.run_tool_shape_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "tool_required": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required",
            required=True,
        ).to_dict(),
        "tool_no_choice": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_no_choice",
            required=False,
            include_tool_choice=False,
            system_prompt=(
                "You are validating tool calling for providers that reject the tool_choice parameter. "
                "When a tool is provided and requested, return a function tool call only."
            ),
        ).to_dict(),
        "tool_required_system": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_system",
            required=True,
            system_prompt=(
                "You are validating OpenAI-compatible tool calling. When a tool is provided and requested, "
                "return a function tool call only."
            ),
        ).to_dict(),
        "tool_required_weather": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_weather",
            required=True,
            tool_name="get_current_weather",
            tool_description="Get the current weather for a location.",
            tool_parameters={
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
            prompt="Use the get_current_weather tool for San Francisco, CA.",
        ).to_dict(),
        "tool_required_stream": lambda: _rb.run_streaming_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "deepseek_dsml_tool_required": lambda: _rb.run_deepseek_v4_dsml_tool_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "deepseek_dsml_thinking_tool_required": lambda: _rb.run_deepseek_v4_dsml_tool_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="deepseek_dsml_thinking_tool_required",
            thinking_mode="thinking",
        ).to_dict(),
        "deepseek_legacy_tool_required": lambda: _rb.run_deepseek_legacy_tool_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "tool_required_32k": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_32k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            context_marker="tool-32k",
        ).to_dict(),
        "tool_required_135k": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_135k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            context_marker="tool-135k",
        ).to_dict(),
        "tool_required_200k": lambda: _rb.run_tool_shape_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="tool_required_200k",
            required=True,
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            context_marker="tool-200k",
        ).to_dict(),
        "multi_turn": lambda: _rb.run_multi_turn_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "adversarial_chat": lambda: _rb.run_adversarial_chat_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "json_object": lambda: _rb.run_json_object_probe(base_url=base_url, model=model_name, defaults=defaults).to_dict(),
        "json_object_32k": lambda: _rb.run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_32k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            context_marker="json-32k",
        ).to_dict(),
        "json_object_135k": lambda: _rb.run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_135k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            context_marker="json-135k",
        ).to_dict(),
        "json_object_200k": lambda: _rb.run_json_object_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="json_object_200k",
            context_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            context_marker="json-200k",
        ).to_dict(),
        "long_context_recall": lambda: _rb.run_long_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
        ).to_dict(),
        "context_recall_32k": lambda: _rb.run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_32k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            head_marker="cedar-32k",
            tail_marker="maple-32k",
        ).to_dict(),
        "context_recall_135k": lambda: _rb.run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_135k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            head_marker="cedar-135k",
            tail_marker="maple-135k",
        ).to_dict(),
        "context_recall_200k": lambda: _rb.run_context_recall_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_200k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            head_marker="cedar-200k",
            tail_marker="maple-200k",
        ).to_dict(),
        "context_recall_stream_32k": lambda: _rb.run_context_recall_stream_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_stream_32k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_32k"],
            head_marker="cedar-32k",
            tail_marker="maple-32k",
        ).to_dict(),
        "context_recall_stream_135k": lambda: _rb.run_context_recall_stream_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_stream_135k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_135k"],
            head_marker="cedar-135k",
            tail_marker="maple-135k",
        ).to_dict(),
        "context_recall_stream_200k": lambda: _rb.run_context_recall_stream_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_recall_stream_200k",
            target_tokens=CONTEXT_RECALL_TOKEN_BUDGETS["context_recall_200k"],
            head_marker="cedar-200k",
            tail_marker="maple-200k",
        ).to_dict(),
        "context_lifecycle_200k": lambda: _rb.run_context_lifecycle_probe(
            base_url=base_url,
            model=model_name,
            defaults=defaults,
            name="context_lifecycle_200k",
            target_tokens=170_000,
            head_marker="lifecycle-cedar-200k",
            tail_marker="lifecycle-maple-200k",
        ).to_dict(),
    }
    results: list[dict[str, Any]] = []
    fail_fast = set(fail_fast_probe_names)
    for name in probe_names:
        result = probes[name]()
        results.append(result)
        if name in fail_fast and not result.get("ok"):
            break
    return results
