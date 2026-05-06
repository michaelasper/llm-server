# Local LLM Benchmark Harness

Benchmark local OpenAI-compatible inference servers for OMP-style coding work on Apple Silicon.

The harness starts an engine, runs direct API probes, routes OMP tasks through a local proxy, records normalized JSON/JSONL analytics, and writes Markdown summaries for comparing inference tuning profiles.

## Supported Engines

- `vllm-mlx`
- `oMLX`
- `rapid-mlx`
- `SwiftLM`
- `llama.cpp` comparison experiments

The main benchmark path stays separate from experiment modes. Baseline benchmarks use `configs/engines.yml`; inference tuning sweeps use `configs/experiments.yml`.

The current performance readout and promotion rationale are recorded in [docs/performance-understanding.md](docs/performance-understanding.md).

## Requirements

- macOS on Apple Silicon
- Python 3.12
- `mise`
- `uv`
- OMP available on `PATH` for tool/task probes
- Enough local disk space for Hugging Face model caches

All local environments, downloaded models, reports, traces, and backups are written under ignored repo-local paths.

Benchmark startup clears generated engine runtime caches under `.cache/engines/` before launching a new run. This prevents long-context KV/prefix caches from accumulating across runs while preserving model weights under `.cache/huggingface/`. For oMLX runs, generated cache payloads are removed but `model_settings.json` files prepared by `benchmarks.omlx_setup` are preserved.

Experiment analytics record the active OMP version. The harness pins OMP 14.7's new default `read.summarize.enabled` behavior off for historical comparability unless a profile explicitly opts into it.

## Setup

```bash
mise run sync
mise run install-vllm-mlx
mise run install-omlx
mise run install-rapid-mlx
mise run install-swiftlm
mise run install-llama-cpp
```

Install all configured engines with:

```bash
mise run install-engines
```

Check installed server versions:

```bash
mise run server-versions
```

## Running Benchmarks

Run the baseline matrix:

```bash
mise run bench
```

Run the 4B baseline smoke:

```bash
mise run bench-4b
```

Run inference tuning experiments:

```bash
mise run bench-vllm-mlx-tool-compliance-gate
mise run bench-vllm-mlx-qwen35-repair-loop-gate
mise run bench-omlx-large-gate
mise run bench-omlx-cache-lifecycle-gate
mise run bench-mlx-long-agentic-gate
mise run bench-omp147-read-summary-gate
mise run bench-mlx-overnight-production-stack
mise run bench-rapid-0615-cache-compat-gate
mise run bench-rapid-0615-context-gate
mise run bench-rapid-prefix-cache-debug
```

Detached variants are available for long-running experiments:

```bash
mise run bench-vllm-mlx-tool-compliance-gate-bg
mise run bench-vllm-mlx-qwen35-repair-loop-gate-bg
mise run bench-omlx-large-gate-bg
mise run bench-omlx-cache-lifecycle-gate-bg
mise run bench-mlx-long-agentic-gate-bg
mise run bench-omp147-read-summary-gate-bg
mise run bench-mlx-overnight-production-stack-bg
mise run bench-rapid-0615-cache-compat-gate-bg
mise run bench-rapid-0615-context-gate-bg
mise run bench-rapid-prefix-cache-debug-bg
```

`bench-mlx-overnight-production-stack-bg` runs the current 15-profile Qwen production-candidate stack: vllm-mlx Qwen35 135K/200K controls, one explicit OMP 14.7 read-summary-off 200K lane, llama.cpp Qwen35 135K/200K, oMLX Qwen35 135K/200K cold/warm SSD-cache repeats, SwiftLM Qwen35 b644 controls, and one vllm-mlx Qwen27 reference. It intentionally keeps Rapid out of the overnight production stack until the Rapid 0.6.15 135K KV4 result is followed by a clean 200K gate, and it excludes Gemma from the long-context production lane.

`bench-rapid-prefix-cache-debug-bg` is a standalone Rapid-MLX issue repro, not a scored benchmark. It upgrades Rapid, starts Qwen 35B A3B with `RAPID_MLX_LOG_LEVEL=DEBUG`, runs two growing-prefix streaming turns, and writes `summary.md`, `summary.json`, `server.log`, and a filtered `cache-debug.log` under `reports/benchmarks/debug/`.

`bench-rapid-0615-cache-compat-gate-bg` upgrades Rapid-MLX, then runs a Qwen 35B A3B 32K cache/tool canary for the 0.6.15 cache-index and stream fixes: TurboQuant+paged control, KV4 shared-cache seed, TurboQuant+paged reload against that shared namespace, and a stream-interval-8 profile.

`bench-rapid-0615-context-gate-bg` upgrades Rapid-MLX, then runs a Qwen 35B A3B 135K context gate comparing the promoted KV4 cache profile against TurboQuant paged-cache and pin-system controls.

`bench-vllm-mlx-qwen35-repair-loop-gate-bg` upgrades vllm-mlx first, then runs a narrow Qwen 35B A3B repo-repair gate: 135K control, exact 200K frontier control, repo-first isolation, 200K server with 135K OMP advertisement, and a qwen3_coder parser risk profile.

`bench-omp147-read-summary-gate-bg` compares OMP 14.7 `read.summarize.enabled` off vs on across vllm-mlx 135K/200K, llama.cpp 135K, and oMLX 135K Qwen 35B A3B profiles. It uses exact code-read and code-edit tasks to catch summary-related regressions before the overnight stack.

`bench-omlx-large-gate-bg` runs the reusable oMLX Qwen 35B A3B cache gate. Use it when validating oMLX cache behavior without running the larger production stack.

`bench-omlx-cache-lifecycle-gate-bg` runs a 200K oMLX SSD-cache stress pass: pre-task long-context recall, OMP tool/edit tasks, then a post-task growing-agent direct probe that appends simulated tool-result turns and recalls the original markers.

`bench-mlx-long-agentic-gate-bg` runs exact-200K Qwen 35B A3B long agentic workloads across vllm-mlx, oMLX, and llama.cpp. It uses code-read/edit probes, repo repair, deep 96K/160K repair tasks, a post-task 200K lifecycle probe, and only triggers Snake as a bonus when the profile is already promotable.

## Inspecting Results

Show the compact status for the latest experiment:

```bash
mise run bench-status
```

Build an LLM-ready analysis bundle for the latest experiment:

```bash
mise run analyze-latest
```

Generated reports and traces live under `reports/benchmarks/`, which is intentionally ignored.

Index benchmark analytics into SQLite for longer-term comparisons:

```bash
mise run bench-db-refresh
```

Serve the SQLite dashboard:

```bash
mise run bench-web
mise run bench-web-bg
mise run bench-web-tailnet-bg
```

Preview report cleanup before removing old raw runs and generated analysis files:

```bash
mise run bench-prune-dry-run
```

Apply the cleanup with the default latest-six-run retention:

```bash
mise run bench-prune
```

## Cleaning Up Lingering Servers

If an interrupted benchmark leaves a server listening on a configured benchmark port, preview the cleanup first:

```bash
mise run bench-kill-dry-run
```

Then stop matching benchmark listeners:

```bash
mise run bench-kill
```

This command only targets engine and proxy ports declared in `configs/engines.yml`.

## Repository Hygiene

Ignored paths include local virtual environments, engine caches, Hugging Face/model artefacts, benchmark reports, OMP backups, logs, and dotenv-style secrets. Publishable source files are the Python benchmark package, tests, `mise.toml`, and configuration manifests.

Run tests with:

```bash
mise run test
```
