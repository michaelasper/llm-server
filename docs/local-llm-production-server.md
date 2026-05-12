# Local LLM Production Server

This repo promotes benchmark winners into a local server surface through `configs/production.yml` and `benchmarks.local_server`.

## Default

The current default preset is `qwen35-vllm-200k`.

- Engine: `vllm-mlx`
- Model: `mlx-community/Qwen3.6-35B-A3B-4bit`
- Benchmark profile source: `vllm-qwen35-frontier-200k-4096-control`
- Server context: 200K tokens
- OMP advertised context: 135168 tokens
- OMP model role: `local-qwen35-vllm/local-qwen35-vllm-200k:low`
- Chat template override: `{"enable_thinking": false}`
- OMP code-edit posture: AST grep/edit enabled for full OMP sessions, `edit.mode=replace` for plain text changes

The 200K server window keeps the proven long-recall capacity available. The smaller OMP advertised window avoids pushing routine agentic tool prompts into the slowest cold-prefill path.

AST edits require OMP's preview resolution path. Full OMP sessions expose that path; restricted benchmark runs keep the smaller `read,bash,edit,grep,find` list so text-edit tasks remain deterministic.

## Commands

```bash
mise run prod-render
mise run prod-start
mise run prod-status
mise run prod-smoke
mise run prod-stop
```

`prod-start` starts the engine, starts the repo proxy, patches OMP, and writes `reports/local-server/state.json`. The proxy keeps streaming requests alive during long prefill with OpenAI-compatible heartbeat chunks.

## Switching

Use the Python CLI when selecting a non-default preset:

```bash
${BENCH_VENV}/bin/python -m benchmarks.local_server start --preset qwen35-vllm-135k
${BENCH_VENV}/bin/python -m benchmarks.local_server start --preset qwen35-rapid-32k
${BENCH_VENV}/bin/python -m benchmarks.local_server start --preset qwen35-omlx-200k
```

Stop the active server before switching presets:

```bash
mise run prod-stop
```

## Cache Policy

Model weights are shared in `.cache/huggingface/` through `HF_HOME` and `HF_HUB_CACHE`. Engine runtime state is isolated under `.cache/engines/<cache_namespace>/` through `HOME` and `XDG_CACHE_HOME`.

That split avoids duplicate model downloads while keeping vllm-mlx, Rapid-MLX, and oMLX runtime caches independent.
