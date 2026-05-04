# Local LLM Benchmark Harness

Benchmark local OpenAI-compatible inference servers for OMP-style coding work on Apple Silicon.

The harness starts an engine, runs direct API probes, routes OMP tasks through a local proxy, records normalized JSON/JSONL analytics, and writes Markdown summaries for comparing inference tuning profiles.

## Supported Engines

- `vllm-mlx`
- `rapid-mlx`
- `SwiftLM`
- `PMetal` smoke experiments

The main benchmark path stays separate from experiment modes. Baseline benchmarks use `configs/engines.yml`; inference tuning sweeps use `configs/experiments.yml`.

## Requirements

- macOS on Apple Silicon
- Python 3.12
- `mise`
- `uv`
- OMP available on `PATH` for tool/task probes
- Enough local disk space for Hugging Face model caches

All local environments, downloaded models, reports, traces, and backups are written under ignored repo-local paths.

## Setup

```bash
mise run sync
mise run install-vllm-mlx
mise run install-rapid-mlx
mise run install-swiftlm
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
mise run bench-vllm-mlx-smoke
mise run bench-vllm-mlx-combo-smoke
mise run bench-swiftlm-smoke
mise run bench-rapid-smoke
```

Longer modes are available for overnight runs:

```bash
mise run bench-vllm-mlx-overnight
mise run bench-swiftlm-overnight
mise run bench-large-full
```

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
