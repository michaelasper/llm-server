from __future__ import annotations

import json
import re
from typing import Any


DEEPSEEK_V4_BOS = "<｜begin▁of▁sentence｜>"
DEEPSEEK_V4_EOS = "<｜end▁of▁sentence｜>"
DEEPSEEK_V4_USER = "<｜User｜>"
DEEPSEEK_V4_ASSISTANT = "<｜Assistant｜>"
DEEPSEEK_V4_THINK_END = "</think" + ">"
DEEPSEEK_V4_DSML = "｜DSML｜"
DEEPSEEK_V4_TOOL_BLOCK = "tool_calls"
DEEPSEEK_V4_DSML_TEMPERATURE = 1.0
DEEPSEEK_V4_DSML_TOP_P = 1.0
DEEPSEEK_LEGACY_TOOL_CALLS_START = "<｜tool▁calls▁begin｜>"
DEEPSEEK_LEGACY_TOOL_CALLS_END = "<｜tool▁calls▁end｜>"
DEEPSEEK_LEGACY_TOOL_CALL_START = "<｜tool▁call▁begin｜>"
DEEPSEEK_LEGACY_TOOL_CALL_END = "<｜tool▁call▁end｜>"
DEEPSEEK_LEGACY_TOOL_SEP = "<｜tool▁sep｜>"


def build_deepseek_v4_dsml_tool_prompt(
    *,
    prompt: str,
    tool_name: str = "lookup_value",
    tool_description: str = "Lookup a value by key.",
    tool_parameters: dict[str, Any] | None = None,
    system_prompt: str = "",
    thinking_mode: str = "chat",
) -> str:
    if thinking_mode not in {"chat", "thinking"}:
        raise ValueError(f"Unsupported DeepSeek-V4 thinking mode: {thinking_mode}")
    schema = {
        "name": tool_name,
        "description": tool_description,
        "parameters": tool_parameters
        or {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    }
    tools_section = _render_deepseek_v4_tools([schema])
    system_section = f"{system_prompt}\n\n{tools_section}" if system_prompt else f"\n\n{tools_section}"
    assistant_transition = "<think" + ">" if thinking_mode == "thinking" else DEEPSEEK_V4_THINK_END
    return (
        f"{DEEPSEEK_V4_BOS}"
        f"{system_section}"
        f"{DEEPSEEK_V4_USER}{prompt}"
        f"{DEEPSEEK_V4_ASSISTANT}{assistant_transition}"
    )


def parse_deepseek_v4_dsml_tool_calls(text: str) -> list[dict[str, Any]]:
    token = re.escape(DEEPSEEK_V4_DSML)
    block_pattern = re.compile(
        rf"<{token}{DEEPSEEK_V4_TOOL_BLOCK}>\s*(.*?)\s*</{token}{DEEPSEEK_V4_TOOL_BLOCK}>",
        re.DOTALL,
    )
    invoke_pattern = re.compile(rf"<{token}invoke\s+name=\"([^\"]+)\">\s*(.*?)\s*</{token}invoke>", re.DOTALL)
    parameter_pattern = re.compile(
        rf"<{token}parameter\s+name=\"([^\"]+)\"\s+string=\"(true|false)\">(.*?)</{token}parameter>",
        re.DOTALL,
    )

    block_match = block_pattern.search(text)
    if not block_match:
        return []

    tool_calls: list[dict[str, Any]] = []
    for invoke_match in invoke_pattern.finditer(block_match.group(1)):
        function_name = invoke_match.group(1)
        arguments: dict[str, Any] = {}
        for parameter_match in parameter_pattern.finditer(invoke_match.group(2)):
            name, is_string, raw_value = parameter_match.groups()
            value = raw_value if is_string == "true" else json.loads(raw_value)
            arguments[name] = value
        tool_calls.append(
            {
                "type": "function",
                "function": {
                    "name": function_name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return tool_calls


def classify_deepseek_v4_dsml_tool_response(text: str, expected_tool_name: str = "lookup_value") -> str:
    try:
        tool_calls = parse_deepseek_v4_dsml_tool_calls(text)
    except Exception:
        return "malformed_dsml_tool_calls"
    if not tool_calls:
        return "dsml_text_fallback" if text.strip() else "empty"
    for call in tool_calls:
        if call.get("type") != "function":
            return "malformed_dsml_tool_calls"
        function = call.get("function", {})
        if not isinstance(function, dict) or function.get("name") != expected_tool_name:
            return "malformed_dsml_tool_calls"
        try:
            arguments = json.loads(function.get("arguments", ""))
        except Exception:
            return "malformed_dsml_tool_calls"
        if not isinstance(arguments, dict):
            return "malformed_dsml_tool_calls"
    return "valid_dsml_tool_calls"


def build_deepseek_legacy_tool_prompt(
    *,
    prompt: str,
    tool_name: str = "lookup_value",
    tool_description: str = "Lookup a value by key.",
    tool_parameters: dict[str, Any] | None = None,
) -> str:
    schema = {
        "name": tool_name,
        "description": tool_description,
        "parameters": tool_parameters
        or {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    }
    example_arguments = json.dumps({"key": "alpha"}, ensure_ascii=False)
    return (
        f"{DEEPSEEK_V4_BOS}"
        "You are a tool-using assistant. When the user asks you to use an available tool, "
        "output one DeepSeek special-token tool call and no prose.\n\n"
        f"Available tool schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Tool call format:\n"
        f"{DEEPSEEK_LEGACY_TOOL_CALLS_START}\n"
        f"{DEEPSEEK_LEGACY_TOOL_CALL_START}function{DEEPSEEK_LEGACY_TOOL_SEP}{tool_name}\n"
        "```json\n"
        f"{example_arguments}\n"
        f"```{DEEPSEEK_LEGACY_TOOL_CALL_END}\n"
        f"{DEEPSEEK_LEGACY_TOOL_CALLS_END}\n"
        f"{DEEPSEEK_V4_USER}{prompt}"
        f"{DEEPSEEK_V4_ASSISTANT}{DEEPSEEK_V4_THINK_END}"
    )


def parse_deepseek_legacy_tool_calls(text: str) -> list[dict[str, Any]]:
    fenced_pattern = re.compile(
        rf"{re.escape(DEEPSEEK_LEGACY_TOOL_CALL_START)}"
        rf"(?:function{re.escape(DEEPSEEK_LEGACY_TOOL_SEP)})?"
        rf"(?P<name>.*?)\n```json\n(?P<args>.*?)\n```{re.escape(DEEPSEEK_LEGACY_TOOL_CALL_END)}",
        re.DOTALL,
    )
    simple_pattern = re.compile(
        rf"{re.escape(DEEPSEEK_LEGACY_TOOL_CALL_START)}"
        rf"(?P<name>.*?){re.escape(DEEPSEEK_LEGACY_TOOL_SEP)}"
        rf"(?P<args>.*?){re.escape(DEEPSEEK_LEGACY_TOOL_CALL_END)}",
        re.DOTALL,
    )
    matches = list(fenced_pattern.finditer(text)) or list(simple_pattern.finditer(text))
    tool_calls: list[dict[str, Any]] = []
    for match in matches:
        name = match.group("name").strip()
        raw_args = match.group("args").strip()
        parsed_args = json.loads(raw_args)
        if not isinstance(parsed_args, dict):
            raise ValueError("DeepSeek legacy tool arguments must be a JSON object")
        tool_calls.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(parsed_args, ensure_ascii=False),
                },
            }
        )
    return tool_calls


def classify_deepseek_legacy_tool_response(text: str, expected_tool_name: str = "lookup_value") -> str:
    try:
        tool_calls = parse_deepseek_legacy_tool_calls(text)
    except Exception:
        return "malformed_deepseek_tool_calls"
    if not tool_calls:
        return "deepseek_text_fallback" if text.strip() else "empty"
    for call in tool_calls:
        function = call.get("function", {})
        if call.get("type") != "function" or not isinstance(function, dict):
            return "malformed_deepseek_tool_calls"
        if function.get("name") != expected_tool_name:
            return "malformed_deepseek_tool_calls"
    return "valid_deepseek_tool_calls"


def _render_deepseek_v4_tools(tools: list[dict[str, Any]]) -> str:
    tool_schemas = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    return f"""## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{DEEPSEEK_V4_DSML}tool_calls>" block like the following:

<{DEEPSEEK_V4_DSML}tool_calls>
<{DEEPSEEK_V4_DSML}invoke name="$TOOL_NAME">
<{DEEPSEEK_V4_DSML}parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{DEEPSEEK_V4_DSML}parameter>
...
</{DEEPSEEK_V4_DSML}invoke>
<{DEEPSEEK_V4_DSML}invoke name="$TOOL_NAME2">
...
</{DEEPSEEK_V4_DSML}invoke>
</{DEEPSEEK_V4_DSML}tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by 
), you MUST output your complete reasoning inside 

...

 BEFORE any tool calls or final response.

Otherwise, output directly after 

 with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


def _completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices or not isinstance(choices[0], dict):
        return ""
    text = choices[0].get("text", "")
    return text if isinstance(text, str) else ""


def _completions_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/completions"
