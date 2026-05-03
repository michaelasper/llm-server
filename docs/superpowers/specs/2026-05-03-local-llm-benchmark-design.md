# Local LLM Engine And OMP Benchmark Design

## Goal

Build a clean benchmark harness in `/Users/michaelasper/source/llm-server` that compares `vllm-mlx`, `rapid-mlx`, and `llama.cpp` as local backends for OMP before selecting the production stack for Qwen3.6-27B.

## Context

The existing machine already has unrelated local model infrastructure and global Pi/OMP configuration. This benchmark treats those as background context only. New benchmark environments, model cache paths, generated configs, logs, scratch workspaces, and reports live under this repo unless the OMP global config must be updated for an actual OMP run.

The machine target is an Apple Silicon M3 Ultra with 256 GB unified memory. The benchmark starts with 4B and 9B models so failures are cheap and repeatable before attempting the larger Qwen3.6-27B target.

## Engines

The benchmark matrix has three engines:

1. `vllm-mlx`
   - Install into `.venvs/vllm-mlx`.
   - Serve through an OpenAI-compatible `/v1` API.
   - Primary question: does the upstream MLX-native vLLM-style stack behave well enough for OMP agent loops?

2. `rapid-mlx`
   - Install into `.venvs/rapid-mlx`.
   - Serve through its OpenAI-compatible `/v1` API.
   - Primary question: does the more complete Rapid-MLX server layer improve OMP tool use, streaming behavior, and agent success enough to justify using it?

3. `llama.cpp`
   - Use `llama-server` with Metal support.
   - Keep GGUF weights inside this repo under `models/gguf`.
   - Primary question: how does the article-style GGUF path compare against MLX-native serving for OMP reliability, not just raw tokens/sec?

## Models

MLX engines use:

- `mlx-community/Qwen3.5-4B-MLX-4bit`
- `mlx-community/Qwen3.5-9B-4bit`

`llama.cpp` uses comparable GGUF weights:

- `unsloth/Qwen3.5-4B-GGUF`, file `Qwen3.5-4B-Q4_1.gguf`
- `unsloth/Qwen3.5-9B-GGUF`, file `Qwen3.5-9B-Q4_0.gguf`

Model downloads are scoped to repo-local cache paths:

- Hugging Face cache: `.cache/huggingface`
- MLX model refs: resolved by the engine using `HF_HOME` and `HF_HUB_CACHE`
- GGUF files: `models/gguf/<repo>/<file>`

## Benchmark Architecture

The implementation contains these units:

- `configs/engines.yml`
  - Declares engines, commands, ports, model IDs, GGUF files, environment variables, and request settings.

- `benchmarks/run_bench.py`
  - Orchestrates environment setup checks, engine startup, health waits, direct API tests, OMP tests, teardown, and report writing.

- `benchmarks/openai_probe.py`
  - Sends deterministic OpenAI-compatible requests and calculates API metrics.

- `benchmarks/proxy.py`
  - Runs a local OpenAI-compatible pass-through proxy in front of each engine during OMP tests.
  - Records request bodies, response bodies, streaming chunks, status codes, latency, tool definitions sent by OMP, assistant `tool_calls`, malformed tool payloads, and API errors.

- `benchmarks/omp_runner.py`
  - Creates fresh OMP scratch workspaces and session directories per run.
  - Runs OMP in non-interactive mode with JSON output.
  - Parses OMP JSON/session logs for tool execution events, failed tools, retries, final answers, and wall time.

- `benchmarks/report.py`
  - Writes raw JSONL traces, summarized JSON, and Markdown comparison tables.

- `fixtures/omp_tasks/`
  - Contains deterministic task templates and validators for OMP harness tests.

## Server Data Flow

For direct API tests:

1. Start one engine/model pair on a fixed localhost port.
2. Wait for `/health` or `/v1/models`.
3. Run API probes directly against the engine.
4. Stop the engine before starting the next pair.

For OMP harness tests:

1. Start one engine/model pair.
2. Start `benchmarks/proxy.py` on a separate localhost port.
3. Configure OMP to use the proxy base URL for that engine/model.
4. Run OMP against a fresh scratch workspace and fresh session directory.
5. Parse proxy traces and OMP session traces.
6. Run task validators on the scratch workspace.
7. Stop proxy and engine before the next pair.

Sequential execution avoids memory contamination between engines. Every result stores the engine command, version output, model ID, port, environment overrides, timestamps, and process exit details.

## Direct API Tests

Each engine/model pair runs these probes:

- `models`: `GET /v1/models` returns at least one usable model ID.
- `chat_short`: non-streaming chat returns a concise answer.
- `chat_stream`: streaming chat returns first token timing and completes.
- `throughput_short`: fixed 256-token target prompt measures generated tokens/sec.
- `throughput_medium`: fixed 1024-token target prompt measures generated tokens/sec.
- `parallel_2`: two concurrent requests complete without server corruption.
- `tool_shape`: OpenAI tools request asks the model to call a provided function and records whether the response has valid `tool_calls`, text-only fallback, malformed JSON, or an error.

Direct API metrics include startup time, health time, TTFT, total latency, output token count, tokens/sec, status code, error text, and response shape.

## OMP Harness Tests

OMP tests run with isolated scratch workspaces and isolated session directories under `reports/benchmarks/omp-sessions`. The benchmark updates global OMP config only by creating a timestamped backup first, then adding benchmark providers and models with explicit names:

- `bench-vllm-mlx/qwen3.5-4b`
- `bench-vllm-mlx/qwen3.5-9b`
- `bench-rapid-mlx/qwen3.5-4b`
- `bench-rapid-mlx/qwen3.5-9b`
- `bench-llama-cpp/qwen3.5-4b`
- `bench-llama-cpp/qwen3.5-9b`

OMP command shape:

```bash
omp -p --mode=json \
  --session-dir reports/benchmarks/omp-sessions/<run-id> \
  --model <provider>/<model> \
  --thinking=low \
  "<task prompt>"
```

The benchmark includes these OMP tasks:

- `read_value`
  - Seed a text file containing a known value.
  - Ask OMP to read the file and answer the value.
  - Expected tool behavior: `read`.

- `grep_symbol`
  - Seed a small source tree with one known symbol.
  - Ask OMP to locate the symbol and name the file.
  - Expected tool behavior: `grep` or `find` plus `read`.

- `bash_fact`
  - Ask OMP to run a simple local command and report its output.
  - Expected tool behavior: `bash`.

- `edit_file`
  - Seed a small file with a known typo.
  - Ask OMP to fix exactly that typo.
  - Expected tool behavior: `read` plus `edit` or `write`.

- `fix_test`
  - Seed a tiny Python project with one failing test.
  - Ask OMP to run the test, fix the implementation, and rerun the test.
  - Expected tool behavior: `bash`, `read`, `edit` or `write`, then `bash`.

- `snake_game`
  - Seed an empty web project with a specification and a validator.
  - Ask OMP to create a playable Snake game using `index.html`, `style.css`, and `game.js`.
  - Required game behavior: grid board, snake movement, keyboard controls, food spawning, score display, collision game-over, restart control, and no external network assets.
  - Validator checks required files, JavaScript syntax, expected DOM IDs, expected functions/state, CSS layout presence, and basic static game-loop features.
  - Expected tool behavior: repeated `write` or `edit`, `bash` to run the validator, and possible readbacks.

OMP harness metrics include wall time, exit code, JSON parse status, task success, validator success, final answer correctness, tool execution count, tool names, failed tool executions, retries if visible, API request count, model tool-call count, malformed tool-call count, and raw session/proxy log paths.

## Error Handling

Benchmark runs do not abort the whole matrix on a single engine/model/task failure. A failed step records:

- phase
- command
- exit code
- stderr tail
- stdout tail
- HTTP status
- exception type
- elapsed time
- cleanup result

Every engine process is stopped after its run. If graceful termination fails, the process is killed and the report marks cleanup as forced.

OMP global config writes use this policy:

1. Read current config.
2. Write backup to `backups/omp/config.yml.<timestamp>.bak`.
3. Apply only benchmark provider/model entries and leave unrelated settings unchanged.
4. Record the before/after diff in `reports/benchmarks/omp-config-diff.<timestamp>.patch`.

Model cleanup is not part of the first benchmark run. The benchmark may produce a separate inventory of model caches outside this repo. Deletion happens only in a later explicit cleanup step after benchmark data is preserved.

## Reports

The benchmark writes:

- `reports/benchmarks/raw/<run-id>/*.jsonl`
- `reports/benchmarks/summary/<run-id>.json`
- `reports/benchmarks/summary/<run-id>.md`
- `reports/benchmarks/omp-sessions/<run-id>/`
- `reports/benchmarks/proxy-traces/<run-id>/`

The Markdown report includes:

- environment versions
- model download sizes and local paths
- engine startup/load comparison
- direct API latency and throughput tables
- direct tool-call response-shape table
- OMP task success matrix
- OMP tool-call and tool-execution counts
- Snake game validator comparison
- recommendation for the next Qwen3.6-27B benchmark

## Success Criteria

The benchmark is successful when:

- all three engines can be installed or a clear install failure is recorded;
- at least one 4B run completes for every installable engine;
- direct API probes produce raw and summarized results;
- OMP runs against each installable engine through the proxy;
- tool-call and tool-execution metrics are included in the report;
- the Snake game task produces a validator result for each installable engine/model pair;
- global OMP config changes are backed up and documented;
- the final report gives a concrete recommendation for the Qwen3.6-27B trial.

## Implementation Boundary

This spec covers the benchmark harness and benchmark execution for 4B/9B models only. It does not choose the final Qwen3.6-27B production server, install launchd services, or delete old model caches. Those decisions use the benchmark report as input.

## References

- Neural Noise article: `https://neuralnoise.com/2026/harness-bench-wip/`
- `vllm-mlx`: `https://github.com/waybarrios/vllm-mlx`
- `rapid-mlx`: `https://github.com/raullenchai/Rapid-MLX`
- `llama.cpp`: `https://github.com/ggml-org/llama.cpp`
- `mlx-community/Qwen3.5-4B-MLX-4bit`: `https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit`
- `mlx-community/Qwen3.5-9B-4bit`: `https://huggingface.co/mlx-community/Qwen3.5-9B-4bit`
- `unsloth/Qwen3.5-4B-GGUF`: `https://huggingface.co/unsloth/Qwen3.5-4B-GGUF`
- `unsloth/Qwen3.5-9B-GGUF`: `https://huggingface.co/unsloth/Qwen3.5-9B-GGUF`
