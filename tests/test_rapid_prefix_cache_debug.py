from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from benchmarks import rapid_prefix_cache_debug as debug


def test_build_rapid_command_uses_debug_repro_server_shape():
    command = debug.build_rapid_command(
        executable=".venvs/rapid-mlx/bin/rapid-mlx",
        model="mlx-community/Qwen3.6-35B-A3B-4bit",
        host="127.0.0.1",
        port=8123,
        served_model="rapid-debug",
        extra_server_args=["--kv-cache-turboquant", "--use-paged-cache"],
    )

    assert command[:3] == [".venvs/rapid-mlx/bin/rapid-mlx", "serve", "mlx-community/Qwen3.6-35B-A3B-4bit"]
    assert command[command.index("--port") + 1] == "8123"
    assert command[command.index("--served-model-name") + 1] == "rapid-debug"
    assert "--stream-interval" in command
    assert "--no-thinking" in command
    assert command[-2:] == ["--kv-cache-turboquant", "--use-paged-cache"]


def test_build_growing_messages_appends_fixed_assistant_reply():
    first = debug.build_turn_user_content(turn_index=1, target_tokens=12)
    history = debug.append_fixed_assistant_reply([], first)
    second = debug.build_turn_user_content(turn_index=2, target_tokens=8)
    request_messages = debug.build_request_messages(history, second)

    assert history == [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "OK"},
    ]
    assert request_messages[-1] == {"role": "user", "content": second}
    assert debug.estimate_messages_tokens(request_messages) >= 20


def test_context_block_reaches_requested_whitespace_token_budget():
    block = debug.make_context_block("ctx", 33)

    assert len(block.split()) == 33
    assert block.startswith("ctx_00000 alpha bravo")


def test_stream_payload_helpers_extract_content_and_ignore_done():
    line = 'data: {"choices":[{"delta":{"content":"OK"}}]}'
    payload = debug.payload_from_sse_line(line)

    assert payload == {"choices": [{"delta": {"content": "OK"}}]}
    assert debug.content_from_stream_payload(payload) == "OK"
    assert debug.payload_from_sse_line("data: [DONE]") is None
    assert debug.payload_from_sse_line("event: ping") is None


def test_filter_cache_debug_lines_matches_upstream_requested_terms():
    log_text = "\n".join(
        [
            "INFO server ready",
            "DEBUG cache_fetch key=abc stored=false",
            "DEBUG prompt_cache_save stored=123",
            "DEBUG unrelated",
            "DEBUG mid_prefill_cache cache_store key=def",
        ]
    )

    assert debug.filter_cache_debug_lines(log_text) == [
        "DEBUG cache_fetch key=abc stored=false",
        "DEBUG prompt_cache_save stored=123",
        "DEBUG mid_prefill_cache cache_store key=def",
    ]


def test_build_summary_marks_ready_only_when_turns_and_cache_lines_succeed(tmp_path: Path):
    args = Namespace(
        model="model",
        served_model="served",
        host="127.0.0.1",
        rapid_executable="rapid-mlx",
        turns=2,
        initial_token_target=30_000,
        append_token_target=4_000,
        max_tokens=32,
    )

    summary = debug.build_summary(
        args=args,
        run_dir=tmp_path / "rapid-prefix-cache-debug-run",
        cache_namespace="rapid-prefix-cache-debug-run",
        command=["rapid-mlx", "serve", "model"],
        port=8123,
        health={"ok": True},
        startup_error=None,
        turns=[{"ok": True}, {"ok": True}],
        resource_metrics=[],
        cleanup={"forced": False},
        server_log_path=tmp_path / "server.log",
        cache_log_path=tmp_path / "cache-debug.log",
        summary_json_path=tmp_path / "summary.json",
        summary_md_path=tmp_path / "summary.md",
        cache_line_count=3,
    )

    assert summary["ok"] is True
    assert summary["ready_for_issue_comment"] is True
    assert summary["cache_namespace"] == "rapid-prefix-cache-debug-run"
    assert summary["cache_debug_line_count"] == 3
