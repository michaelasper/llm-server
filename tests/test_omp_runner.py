import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_config import OmpProviderEntry, build_provider_config, capture_omp_config, patch_omp_config, restore_omp_config
from benchmarks.omp_runner import (
    _OmpSubprocessResult,
    _run_omp_subprocess,
    parse_omp_json_output,
    run_omp_task,
    run_omp_task_with_retries,
)


def _omp_result(stdout: str, *, stderr: str = "", returncode: int = 0) -> _OmpSubprocessResult:
    return _OmpSubprocessResult(returncode=returncode, stdout=stdout, stderr=stderr)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_build_provider_config_contains_openai_completion_provider():
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    provider = build_provider_config(engine, model, "http://127.0.0.1:8211/v1")

    assert provider["baseUrl"] == "http://127.0.0.1:8211/v1"
    assert provider["api"] == "openai-completions"
    assert provider["models"][0]["id"] == "bench-engine-qwen3.5-4b"


def test_build_provider_config_accepts_profile_served_model():
    engine = EngineConfig("rapid-mlx", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    provider = build_provider_config(
        engine,
        model,
        "http://127.0.0.1:8211/v1",
        served_model="rapid-mlx-qwen3.5-4b-baseline-hermes",
    )

    assert provider["models"][0]["id"] == "rapid-mlx-qwen3.5-4b-baseline-hermes"


def test_build_provider_config_accepts_omp_model_overrides():
    engine = EngineConfig("vllm-mlx", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.6-35b-a3b", "mlx-ref", 200000)

    provider = build_provider_config(
        engine,
        model,
        "http://127.0.0.1:8211/v1",
        context_window=135168,
        max_tokens=2048,
        compat_overrides={"supportsDeveloperRole": True, "supportsReasoningEffort": True},
    )

    assert provider["compat"]["supportsDeveloperRole"] is True
    assert provider["compat"]["supportsReasoningEffort"] is True
    assert provider["compat"]["maxTokensField"] == "max_tokens"
    assert provider["models"][0]["contextWindow"] == 135168
    assert provider["models"][0]["maxTokens"] == 2048


def test_parse_omp_json_output_counts_tool_events():
    output = json.dumps(
        {
            "messages": [
                {"type": "tool_use", "name": "read"},
                {"type": "tool_use", "name": "bash"},
                {"type": "final", "content": "done"},
            ]
        }
    )

    parsed = parse_omp_json_output(output)

    assert parsed["tool_execution_count"] == 2
    assert parsed["tool_names"] == ["read", "bash"]
    assert parsed["final_text"] == "done"


def test_parse_omp_json_output_reads_jsonl_tool_events_and_final_message_text():
    output = "\n".join(
        [
            json.dumps({"type": "session_start"}),
            json.dumps({"type": "tool_execution_start", "toolName": "read"}),
            json.dumps({"type": "tool_execution_end", "name": "bash"}),
            json.dumps(
                {
                    "type": "message_update",
                    "message": {"content": [{"type": "text", "text": "partial"}]},
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {"content": [{"type": "text", "text": "done"}]},
                }
            ),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["json_ok"] is True
    assert parsed["tool_execution_count"] == 2
    assert parsed["tool_names"] == ["read", "bash"]
    assert parsed["final_text"] == "done"


def test_parse_omp_json_output_does_not_use_user_prompt_as_final_text():
    output = "\n".join(
        [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {"role": "user", "content": [{"type": "text", "text": "huge prompt"}]},
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {"role": "assistant", "content": []},
                }
            ),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["json_ok"] is True
    assert parsed["tool_execution_count"] == 0
    assert parsed["final_text"] == ""


def test_parse_omp_json_output_extracts_provider_error_message():
    output = "\n".join(
        [
            json.dumps({"type": "session"}),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [],
                        "errorMessage": "400 Prompt too long: 22003 tokens exceeds max context window of 8192 tokens",
                    },
                }
            ),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["json_ok"] is True
    assert parsed["tool_execution_count"] == 0
    assert parsed["error_message"] == "400 Prompt too long: 22003 tokens exceeds max context window of 8192 tokens"


def test_parse_omp_json_output_summarizes_assistant_turn_metrics():
    output = "\n".join(
        [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "first"}],
                        "usage": {
                            "input": 22000,
                            "output": 24,
                            "cacheRead": 0,
                            "cacheWrite": 20480,
                            "totalTokens": 42504,
                        },
                        "duration": 9458,
                        "ttft": 1200,
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {
                            "input": 546,
                            "output": 33,
                            "cacheRead": 22528,
                            "cacheWrite": 0,
                            "totalTokens": 23107,
                        },
                        "duration": 959,
                        "ttft": 501,
                    },
                }
            ),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["assistant_turn_count"] == 2
    assert parsed["assistant_total_input_tokens"] == 22546
    assert parsed["assistant_total_output_tokens"] == 57
    assert parsed["assistant_cache_read_tokens"] == 22528
    assert parsed["assistant_cache_write_tokens"] == 20480
    assert parsed["assistant_turn_durations_ms"] == [9458, 959]
    assert parsed["assistant_ttft_ms"] == [1200, 501]
    assert parsed["final_text"] == "done"


def test_parse_omp_json_output_dedupes_paired_tool_lifecycle_events():
    output = "\n".join(
        [
            json.dumps({"type": "tool_execution_start", "toolCallId": "1", "toolName": "read"}),
            json.dumps({"type": "tool_execution_end", "toolCallId": "1", "toolName": "read"}),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["tool_execution_count"] == 1
    assert parsed["tool_names"] == ["read"]


def test_parse_omp_json_output_reads_omp_message_tool_calls():
    output = "\n".join(
        [
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "toolCall", "id": "call_1", "name": "read", "arguments": {"path": "app.py"}},
                            {
                                "type": "toolCall",
                                "id": "call_2",
                                "name": "bash",
                                "arguments": {"command": "python -m pytest"},
                            },
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": "call_2",
                        "toolName": "bash",
                        "content": [{"type": "text", "text": "1 passed"}],
                        "isError": False,
                    },
                }
            ),
        ]
    )

    parsed = parse_omp_json_output(output)

    assert parsed["tool_execution_count"] == 2
    assert parsed["tool_names"] == ["read", "bash"]


def test_parse_omp_json_output_detects_repeated_failed_tool_call_loop():
    events = []
    for index in range(3):
        call_id = f"call_{index}"
        events.extend(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "toolCall",
                                "id": call_id,
                                "name": "bash",
                                "arguments": {"command": "sed -i '' 's/RETRY_LIMIT = 1/RETRY_LIMIT = 5/' app/settings.py"},
                            }
                        ],
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": call_id,
                        "toolName": "bash",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Blocked: Use the `edit` tool instead of sed -i.\n\n"
                                    "Original command: sed -i '' 's/RETRY_LIMIT = 1/RETRY_LIMIT = 5/' app/settings.py"
                                ),
                            }
                        ],
                        "isError": True,
                    },
                },
            ]
        )
    output = "\n".join(json.dumps(event) for event in events)

    parsed = parse_omp_json_output(output, tool_loop_threshold=3)

    assert parsed["tool_execution_count"] == 3
    assert parsed["tool_names"] == ["bash", "bash", "bash"]
    assert parsed["tool_loop"] == {
        "detected": True,
        "repeat_count": 3,
        "threshold": 3,
        "tool_name": "bash",
        "arguments_excerpt": "{\"command\":\"sed -i '' 's/RETRY_LIMIT = 1/RETRY_LIMIT = 5/' app/settings.py\"}",
        "error_excerpt": (
            "Blocked: Use the `edit` tool instead of sed -i. Original command: sed -i '' "
            "'s/RETRY_LIMIT = 1/RETRY_LIMIT = 5/' app/settings.py"
        ),
    }


def test_parse_omp_json_output_dedupes_agent_end_tool_results_before_loop_detection():
    failed_messages = []
    for index in range(3):
        call_id = f"call_{index}"
        failed_messages.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": call_id,
                            "name": "edit",
                            "arguments": {
                                "input": "@3\nRETRY_LIMIT = 1\n3bp\nRETRY_LIMIT = 5\n3bp",
                                "processPrompt": "edit",
                            },
                        }
                    ],
                },
                {
                    "role": "toolResult",
                    "toolCallId": call_id,
                    "toolName": "edit",
                    "content": [{"type": "text", "text": "line 1: unrecognized op. Got \"RETRY_LIMIT = 1\"."}],
                    "isError": True,
                },
            ]
        )
    final_message = {
        "role": "assistant",
        "content": [{"type": "text", "text": "**Result:** 1 passed, 0 failed."}],
        "stopReason": "stop",
    }
    events = [{"type": "message", "message": message} for message in failed_messages]
    events.append({"type": "message_end", "message": final_message})
    events.append({"type": "agent_end", "messages": [*failed_messages, final_message]})
    output = "\n".join(json.dumps(event) for event in events)

    parsed = parse_omp_json_output(output)

    assert "tool_loop" not in parsed
    assert parsed["final_text"] == "**Result:** 1 passed, 0 failed."


def test_parse_omp_json_output_classifies_similar_failed_tool_calls_without_progress():
    edit_inputs = [
        "@calculator.py\n- return a - b\n+ return a + b",
        "@calculator.py\nreturn a - b\n=>\nreturn a + b",
        "@calculator.py\n@@\n- return a - b\n+ return a + b",
    ]
    events = []
    for index, edit_input in enumerate(edit_inputs):
        call_id = f"call_{index}"
        events.extend(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "toolCall",
                                "id": call_id,
                                "name": "edit",
                                "arguments": {"input": edit_input},
                            }
                        ],
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": call_id,
                        "toolName": "edit",
                        "content": [{"type": "text", "text": "Error: unrecognized edit operation"}],
                        "isError": True,
                    },
                },
            ]
        )
    output = "\n".join(json.dumps(event) for event in events)

    parsed = parse_omp_json_output(output)

    assert "tool_loop" not in parsed
    assert parsed["tool_loop_classifier"]["detected"] is True
    assert parsed["tool_loop_classifier"]["classifier"] == "similar_failed_tool_args"
    assert parsed["tool_loop_classifier"]["tool_name"] == "edit"
    assert parsed["tool_loop_classifier"]["repeat_count"] == 3
    assert parsed["tool_loop_classifier"]["successful_tool_results_in_window"] == 0
    assert parsed["tool_loop_classifier"]["average_similarity"] >= 0.75


def test_parse_omp_json_output_does_not_classify_recovered_tool_failures():
    events = []
    edit_inputs = [
        "@calculator.py\n- return a - b\n+ return a + b",
        "@calculator.py\nreturn a - b\n=>\nreturn a + b",
        "@calculator.py\n@@\n- return a - b\n+ return a + b",
    ]
    for index, edit_input in enumerate(edit_inputs):
        call_id = f"call_{index}"
        events.extend(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "toolCall",
                                "id": call_id,
                                "name": "edit",
                                "arguments": {"input": edit_input},
                            }
                        ],
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": call_id,
                        "toolName": "edit",
                        "content": [{"type": "text", "text": "Error: unrecognized edit operation"}],
                        "isError": True,
                    },
                },
            ]
        )
    events.extend(
        [
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "call_success",
                            "name": "edit",
                            "arguments": {"input": "@calculator.py\n= 2ab..2ab\n~ return a + b"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "call_success",
                    "toolName": "edit",
                    "content": [{"type": "text", "text": "Edited calculator.py"}],
                    "isError": False,
                },
            },
        ]
    )
    output = "\n".join(json.dumps(event) for event in events)

    parsed = parse_omp_json_output(output)

    assert "tool_loop_classifier" not in parsed


def test_run_omp_subprocess_kills_process_group_on_timeout(tmp_path: Path):
    child_pid_path = tmp_path / "child.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', sys.argv[2]]); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "time.sleep(60)"
    )

    result = _run_omp_subprocess(
        [sys.executable, "-c", parent_code, str(child_pid_path), child_code],
        cwd=tmp_path,
        timeout_seconds=0.2,
    )

    assert result.error is not None
    assert type(result.error).__name__ == "TimeoutExpired"
    assert child_pid_path.exists()
    child_pid = int(child_pid_path.read_text())
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _pid_exists(child_pid):
        time.sleep(0.05)
    assert not _pid_exists(child_pid)


def test_patch_omp_config_preserves_existing_settings_and_writes_backup_and_diff(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    config_path.write_text(
        yaml.safe_dump(
            {
                "theme": "existing",
                "providers": {
                    "openaiWebsockets": "on",
                    "bench-bench-engine": {"baseUrl": "http://stale.local/v1"},
                },
                "enabledModels": ["openai/gpt-4.1", "bench-bench-engine/qwen3.5-4b"],
                "modelProviderOrder": ["openai"],
            },
            sort_keys=False,
        )
    )
    models_path.write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "openai": {"api": "openai-chat", "baseUrl": "https://api.openai.com/v1"},
                    "bench-bench-engine": {
                        "baseUrl": "http://stale.local/v1",
                        "api": "openai-completions",
                        "auth": "none",
                        "models": [{"id": "qwen3.5-4b"}],
                    },
                },
            },
            sort_keys=False,
        )
    )
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    result = patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    patched = yaml.safe_load(config_path.read_text())
    patched_models = yaml.safe_load(models_path.read_text())
    assert patched["theme"] == "existing"
    assert patched["providers"] == {"openaiWebsockets": "on"}
    assert patched_models["providers"]["openai"]["api"] == "openai-chat"
    assert patched_models["providers"]["bench-bench-engine"]["baseUrl"] == "http://127.0.0.1:8211/v1"
    assert [model["id"] for model in patched_models["providers"]["bench-bench-engine"]["models"]] == [
        "bench-engine-qwen3.5-4b"
    ]
    assert "openai/gpt-4.1" in patched["enabledModels"]
    assert "bench-bench-engine/bench-engine-qwen3.5-4b" in patched["enabledModels"]
    assert "bench-bench-engine/qwen3.5-4b" not in patched["enabledModels"]
    assert patched["modelProviderOrder"] == ["openai", "bench-bench-engine"]
    assert Path(result["config_backup_path"]).read_text() == yaml.safe_dump(
        {
            "theme": "existing",
            "providers": {
                "openaiWebsockets": "on",
                "bench-bench-engine": {"baseUrl": "http://stale.local/v1"},
            },
            "enabledModels": ["openai/gpt-4.1", "bench-bench-engine/qwen3.5-4b"],
            "modelProviderOrder": ["openai"],
        },
        sort_keys=False,
    )
    assert Path(result["models_backup_path"]).read_text() == yaml.safe_dump(
        {
            "providers": {
                "openai": {"api": "openai-chat", "baseUrl": "https://api.openai.com/v1"},
                "bench-bench-engine": {
                    "baseUrl": "http://stale.local/v1",
                    "api": "openai-completions",
                    "auth": "none",
                    "models": [{"id": "qwen3.5-4b"}],
                },
            },
        },
        sort_keys=False,
    )
    models_diff = Path(result["models_diff_path"]).read_text()
    assert "-    - id: qwen3.5-4b" in models_diff
    assert "+    - id: bench-engine-qwen3.5-4b" in models_diff
    assert "+- bench-bench-engine/bench-engine-qwen3.5-4b" in Path(result["config_diff_path"]).read_text()


def test_patch_omp_config_disables_omp_147_read_summaries_by_default(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    config_path.write_text(
        yaml.safe_dump(
            {
                "read": {
                    "defaultLimit": 700,
                    "summarize": {
                        "minBodyLines": 8,
                    },
                },
            },
            sort_keys=False,
        )
    )
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    patched = yaml.safe_load(config_path.read_text())
    assert patched["read"]["defaultLimit"] == 700
    assert patched["read"]["summarize"]["enabled"] is False
    assert patched["read"]["summarize"]["minBodyLines"] == 8


def test_patch_omp_config_accepts_explicit_omp_settings_overrides(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
        settings_overrides={
            "read.summarize.enabled": True,
            "read.defaultLimit": 900,
        },
    )

    patched = yaml.safe_load(config_path.read_text())
    assert patched["read"]["summarize"]["enabled"] is True
    assert patched["read"]["defaultLimit"] == 900


def test_patch_omp_config_upserts_models_for_existing_bench_provider(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    small = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)
    large = ModelConfig("qwen3.5-9b", "mlx-ref-9b", 16384)

    patch_omp_config(
        entries=[(engine, small, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )
    patch_omp_config(
        entries=[(engine, large, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    patched = yaml.safe_load(config_path.read_text())
    patched_models = yaml.safe_load(models_path.read_text())
    provider = patched_models["providers"]["bench-bench-engine"]
    assert [model["id"] for model in provider["models"]] == [
        "bench-engine-qwen3.5-4b",
        "bench-engine-qwen3.5-9b",
    ]
    assert patched["enabledModels"].count("bench-bench-engine/bench-engine-qwen3.5-4b") == 1
    assert patched["enabledModels"].count("bench-bench-engine/bench-engine-qwen3.5-9b") == 1
    assert patched["modelProviderOrder"].count("bench-bench-engine") == 1


def test_patch_omp_config_applies_provider_entry_overrides(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    engine = EngineConfig("vllm-mlx", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.6-35b-a3b", "mlx-ref", 200000)

    patch_omp_config(
        entries=[
            OmpProviderEntry(
                engine=engine,
                model=model,
                base_url="http://127.0.0.1:8211/v1",
                served_model="served-a3b",
                provider_name="bench-vllm-mlx-omp-profile",
                context_window=135168,
                max_tokens=2048,
                compat_overrides={"supportsDeveloperRole": True},
            )
        ],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    patched = yaml.safe_load(config_path.read_text())
    patched_models = yaml.safe_load(models_path.read_text())
    provider = patched_models["providers"]["bench-vllm-mlx-omp-profile"]
    assert provider["compat"]["supportsDeveloperRole"] is True
    assert provider["compat"]["supportsReasoningEffort"] is False
    assert provider["models"][0]["id"] == "served-a3b"
    assert provider["models"][0]["contextWindow"] == 135168
    assert provider["models"][0]["maxTokens"] == 2048
    assert "bench-vllm-mlx-omp-profile/served-a3b" in patched["enabledModels"]


def test_patch_omp_config_can_prioritize_provider_and_set_model_roles(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    config_path.write_text(
        yaml.safe_dump(
            {
                "enabledModels": ["openai/gpt-4.1"],
                "modelProviderOrder": ["openai", "anthropic"],
                "modelRoles": {"title": "openai/gpt-4.1:low"},
            },
            sort_keys=False,
        )
    )
    engine = EngineConfig("vllm-mlx", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.6-35b-a3b", "mlx-ref", 200000)

    patch_omp_config(
        entries=[
            OmpProviderEntry(
                engine=engine,
                model=model,
                base_url="http://127.0.0.1:8211/v1",
                served_model="local-qwen35-vllm-200k",
                provider_name="local-qwen35-vllm",
                context_window=135168,
                max_tokens=4096,
            )
        ],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
        model_roles={"default": "local-qwen35-vllm/local-qwen35-vllm-200k:low"},
        prepend_provider_order=True,
    )

    patched = yaml.safe_load(config_path.read_text())
    assert patched["modelProviderOrder"] == ["local-qwen35-vllm", "openai", "anthropic"]
    assert patched["modelRoles"]["default"] == "local-qwen35-vllm/local-qwen35-vllm-200k:low"
    assert patched["modelRoles"]["title"] == "openai/gpt-4.1:low"


def test_patch_omp_config_uses_unique_backup_and_diff_paths_for_rapid_calls(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    first = patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )
    second = patch_omp_config(
        entries=[(engine, model, "http://127.0.0.1:8211/v1")],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )

    assert first["config_backup_path"] != second["config_backup_path"]
    assert first["models_backup_path"] != second["models_backup_path"]
    assert first["config_diff_path"] != second["config_diff_path"]
    assert first["models_diff_path"] != second["models_diff_path"]
    assert Path(first["config_backup_path"]).exists()
    assert Path(second["config_backup_path"]).exists()
    assert Path(first["models_backup_path"]).exists()
    assert Path(second["models_backup_path"]).exists()
    assert Path(first["config_diff_path"]).exists()
    assert Path(second["config_diff_path"]).exists()
    assert Path(first["models_diff_path"]).exists()
    assert Path(second["models_diff_path"]).exists()


def test_restore_omp_config_returns_files_to_snapshot(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    backup_root = tmp_path / "backups"
    diff_root = tmp_path / "diffs"
    config_path.write_text("enabledModels:\n- openai/gpt-4.1\n")
    models_path.write_text("providers:\n  openai:\n    api: openai-chat\n")
    engine = EngineConfig("rapid-mlx", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    snapshot = capture_omp_config(config_path=config_path, models_path=models_path)
    patch_omp_config(
        entries=[
            OmpProviderEntry(
                engine=engine,
                model=model,
                base_url="http://127.0.0.1:8211/v1",
                served_model="rapid-mlx-qwen3.5-4b-baseline-hermes",
            )
        ],
        config_path=config_path,
        models_path=models_path,
        backup_root=backup_root,
        diff_root=diff_root,
    )
    restore_omp_config(snapshot)

    assert config_path.read_text() == "enabledModels:\n- openai/gpt-4.1\n"
    assert models_path.read_text() == "providers:\n  openai:\n    api: openai-chat\n"


def test_restore_omp_config_removes_files_that_did_not_exist(tmp_path: Path):
    config_path = tmp_path / "config.yml"
    models_path = tmp_path / "models.yml"
    snapshot = capture_omp_config(config_path=config_path, models_path=models_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("enabledModels: []\n")
    models_path.write_text("providers: {}\n")

    restore_omp_config(snapshot)

    assert not config_path.exists()
    assert not models_path.exists()


def test_parse_omp_json_output_handles_plain_text():
    parsed = parse_omp_json_output("plain answer")

    assert parsed["json_ok"] is False
    assert parsed["tool_execution_count"] == 0
    assert parsed["tool_names"] == []
    assert parsed["final_text"] == "plain answer"


def test_run_omp_task_uses_isolated_subprocess_arguments(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _omp_result(json.dumps({"messages": [{"type": "final", "content": "delta-42"}]}))

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
    )

    command, kwargs = calls[0]
    assert command[:3] == ["omp", "-p", "--mode=json"]
    assert "--session-dir" in command
    session_dir = Path(command[command.index("--session-dir") + 1])
    assert session_dir.is_absolute()
    assert "--thinking=low" in command
    assert Path(result["session_dir"]).is_absolute()
    assert "bench-bench-engine/bench-engine-qwen3.5-4b" in command
    assert kwargs["cwd"] == (tmp_path / "workspaces" / "bench-engine-qwen3.5-4b" / "read_value").resolve()
    assert kwargs["timeout_seconds"] == 30
    assert result["ok"] is True


def test_run_omp_task_applies_omp_cli_overrides(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return _omp_result(json.dumps({"messages": [{"type": "final", "content": "delta-42"}]}))

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
        provider_name="bench-profile",
        thinking="minimal",
        tools=("read", "bash", "edit", "grep", "find"),
        disable_skills=True,
        disable_rules=True,
        disable_extensions=True,
        disable_title=True,
    )

    command = calls[0]
    assert result["ok"] is True
    assert "bench-profile/bench-engine-qwen3.5-4b" in command
    assert "--thinking=minimal" in command
    assert "--tools=read,bash,edit,grep,find" in command
    assert "--no-skills" in command
    assert "--no-rules" in command
    assert "--no-extensions" in command
    assert "--no-title" in command


def test_run_omp_task_can_omit_thinking_flag(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return _omp_result(json.dumps({"messages": [{"type": "final", "content": "delta-42"}]}))

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_run)

    run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
        thinking=None,
    )

    assert not any(item.startswith("--thinking=") for item in calls[0])


def test_run_omp_task_validates_workspace_fixtures_before_launch(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    def broken_workspace(task_name, root):
        workspace = root / task_name
        workspace.mkdir(parents=True)
        return workspace

    monkeypatch.setattr("benchmarks.omp_runner.create_task_workspace", broken_workspace)
    monkeypatch.setattr(
        "benchmarks.omp_runner._run_omp_subprocess",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("omp should not launch")),
    )

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "WorkspaceFixtureError"
    assert result["validation"]["missing_files"] == ["secret.txt"]


def test_run_omp_task_returns_structured_result_on_timeout(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    def fake_subprocess_run(command, **kwargs):
        error = subprocess.TimeoutExpired(
            command, kwargs["timeout_seconds"], output="partial stdout", stderr="partial stderr"
        )
        return _OmpSubprocessResult(returncode=None, stdout="partial stdout", stderr="partial stderr", error=error)

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_subprocess_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=1,
    )

    assert result["ok"] is False
    assert result["exit_code"] is None
    assert result["error"]["type"] == "TimeoutExpired"
    assert result["stdout"] == "partial stdout"
    assert result["stderr"] == "partial stderr"
    assert result["validation"]["ok"] is False
    assert result["validation"]["skipped"] is True


def test_run_omp_task_returns_structured_result_when_omp_missing(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    def fake_subprocess_run(command, **kwargs):
        error = FileNotFoundError("omp")
        return _OmpSubprocessResult(returncode=None, stdout="", stderr=str(error), error=error)

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_subprocess_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=1,
    )

    assert result["ok"] is False
    assert result["exit_code"] is None
    assert result["error"]["type"] == "FileNotFoundError"
    assert result["validation"]["ok"] is False
    assert result["validation"]["skipped"] is True


def test_run_omp_task_accepts_bash_fact_without_bash_tool(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    def fake_subprocess_run(command, **kwargs):
        output = json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "18"}],
                },
            }
        )
        return _omp_result(output)

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_subprocess_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="bash_fact",
        run_root=tmp_path,
        timeout_seconds=30,
    )

    assert result["ok"] is True
    assert result["validation"]["ok"] is True
    assert "missing_required_tools" not in result["validation"]


def test_run_omp_task_accepts_bash_sum_required_without_bash_tool(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)

    def fake_subprocess_run(command, **kwargs):
        output = json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "18"}],
                },
            }
        )
        return _omp_result(output)

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_subprocess_run)

    result = run_omp_task(
        engine=engine,
        model=model,
        task_name="bash_sum_required",
        run_root=tmp_path,
        timeout_seconds=30,
    )

    assert result["ok"] is True
    assert result["validation"]["ok"] is True
    assert "missing_required_tools" not in result["validation"]


def test_run_omp_task_with_retries_uses_clean_attempt_workspaces(monkeypatch, tmp_path: Path):
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", 8192)
    outputs = ["wrong value", "delta-42"]
    calls = []

    def fake_subprocess_run(command, **kwargs):
        calls.append((command, kwargs))
        final_text = outputs.pop(0)
        output = json.dumps({"messages": [{"type": "final", "content": final_text}]})
        return _omp_result(output)

    monkeypatch.setattr("benchmarks.omp_runner._run_omp_subprocess", fake_subprocess_run)

    result = run_omp_task_with_retries(
        engine=engine,
        model=model,
        task_name="read_value",
        run_root=tmp_path,
        timeout_seconds=30,
        retry_attempts=3,
    )

    assert result["ok"] is True
    assert result["retry"]["attempts_requested"] == 3
    assert result["retry"]["attempts_used"] == 2
    assert result["retry"]["first_success_attempt"] == 2
    assert result["retry"]["failed_attempts"] == 1
    assert [attempt["ok"] for attempt in result["attempts"]] == [False, True]
    assert [Path(call[1]["cwd"]).name for call in calls] == ["read_value-attempt-1", "read_value-attempt-2"]
    assert Path(result["workspace"]).name == "read_value-attempt-2"
