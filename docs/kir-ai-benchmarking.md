# kir-ai Benchmark Bring-Up

The `kir-ai` benchmark lane targets `michaelasper/kir-ai` as an external engine.
It does not modify the working checkout at `~/source/kir-ai`. The launcher
exports `origin/main` into `.cache/kir-ai/origin-main`, records the resolved
commit in `.kir-ai-origin.json`, and runs `llm-engine serve` from that exported
tree. The deterministic protocol lane passes `--deterministic-test-backend`
explicitly so current `kir-ai` releases do not require a model snapshot.

## Stage 1: Direct API Smoke

Run the smallest benchmark first:

```bash
mise run bench-kir-ai-smoke
```

This starts the deterministic `kir-ai` protocol server and runs only direct
OpenAI-compatible probes:

- `chat_short`
- `chat_stream`
- `throughput_short`

The run intentionally has `tasks: []`, so the benchmark harness does not start
the proxy or patch OMP config for this stage.

## Stage 2: Adversarial Chat Probe

After the basic direct API surface is healthy, run:

```bash
mise run bench-kir-ai-adversarial-chat
```

This stays on the direct OpenAI-compatible API, but it is no longer a
deterministic protocol-backend lane. The launcher resolves cached
`mlx-community/Qwen3.6-27B-4bit` weights from `HF_HUB_CACHE`, starts a local
`mlx_lm.server` sidecar with Qwen thinking disabled, and starts Kir with
`--loader mlx --family qwen` against that sidecar. It then runs `chat_short`
followed by `adversarial_chat`. The adversarial probe creates a fresh
six-request transcript for each run with unique fact markers, asks for critique
and rewrites, performs a memory audit, and fails on canned output, exact
repetition, missed facts, or ignored constraints. The generated seed is recorded
in the probe excerpt so a specific failure can be reproduced from the raw
report.

## Stage 3: First OMP Smoke

After the direct smoke is healthy, run:

```bash
mise run bench-kir-ai-omp-smoke
```

This keeps the same `origin/main` export path, starts the proxy, installs a
temporary OMP provider named `bench-kir-ai-origin-main`, and runs the single
`read_value` task. The deterministic backend may fail tool workflow checks; that
failure is useful compatibility evidence rather than a reason to edit `kir-ai`.

## Ramp

Use the stages in order:

1. Direct API smoke: server startup, `/v1/models`, non-stream chat, streaming chat.
2. Adversarial chat probe: unpredictable six-turn direct-chat state and adaptation.
3. First OMP smoke: one read-only tool workflow through the proxy.
4. Tool/JSON probe gate: add `tool_required`, `tool_required_stream`, and
   `json_object` as pass/fail gates when the server supports those outputs.
5. Minimal edit workflow: add `edit_file`, `edit_json`, and `run_passing_test`.
6. Full OMP workflow: add the broader OMP task set only after the smaller gates
   produce stable traces.

## Current Baseline

Latest checked `origin/main` commit:
`b80df1bf385f972e441565a81b647abff9a2addb`.

Direct smoke run:
`local-llm-experiment-kir-ai-origin-main-smoke-20260508-092123`.

- `chat_short`: pass
- `chat_stream`: pass
- `throughput_short`: pass
- OMP/proxy: intentionally skipped

OMP smoke run:
`local-llm-experiment-kir-ai-origin-main-omp-smoke-20260508-092204`.

- `chat_short`: pass
- `tool_required`: fail with `malformed_tool_calls`; the server emits
  `lookup_value` with empty `{}` arguments instead of the required keyed payload
- `json_object`: pass with a parseable JSON object
- `read_value`: fail; OMP receives deterministic fallback text, executes no
  tools, and does not read `secret.txt`

The next benchmark step should stay outside `kir-ai` implementation work unless
the goal is to fix the server itself: tighten the tool-call compatibility lane
around required tool arguments, then expand to streaming tool calls and edit/test
OMP tasks after required tool execution passes.
