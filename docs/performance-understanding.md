# Current Performance Understanding

This document records the current working model for Apple Silicon local-inference engines as OMP backends. It is an explanation, not a benchmark report: the raw reports are generated artefacts under `reports/benchmarks/`, while this page captures the durable conclusions we are using to choose the next experiments.

## Goal

The target backend is an OpenAI-compatible local server that can run OMP-style coding sessions against at least one Q4-class large model. The practical bar is:

- reliable required tool calls, JSON mode, streaming tool calls, and multi-turn behaviour;
- useful coding-tool performance across read, grep, bash, edit, and small repair tasks;
- acceptable speed on 35B-class Qwen models;
- long-context operation at about 200K tokens, with 135K acceptable if it is much faster or more reliable;
- cache reuse that survives growing agent conversations, not only one-shot recall prompts.

The strongest current model family is `mlx-community/Qwen3.6-35B-A3B-4bit`. Gemma 4 remains interesting for speed, but its tool behaviour has not yet been competitive enough to displace Qwen for the production lane.

## Current Ranking

### 1. vllm-mlx: production baseline

`vllm-mlx` is still the production baseline because it has the broadest positive evidence across full OMP workloads. The overnight production stack produced passing Qwen35 candidates at both 135K and 200K:

- `vllm-qwen35-overnight-135k-4096-control`: score `0.9411`, full task suite passed, post-task 135K recall around `130.8s`.
- `vllm-qwen35-frontier-200k-4096-control`: score `0.9360`, full task suite passed, post-task 200K recall around `263.9s`.

The main trade-off is speed at long context. Exact 200K recall is stable but expensive at roughly four and a half minutes per recall probe. Attempts to "overclock" with larger prefill/cache/gpu settings did not improve the strategic outcome: several profiles kept direct recall working but damaged required-tool or edit behaviour. The simple control remains the best vllm-mlx shape.

### 2. oMLX: strongest cache challenger

Recent oMLX `main` builds deserve serious attention. The Qwen35 large gate after the update passed both 135K and 200K profiles:

- `omlx-qwen-a3b-ssd-cache-ctx-135k`: score `0.8847`, 135K recall around `123.5s`.
- `omlx-qwen-a3b-ssd-cache-ctx-200k`: score `0.8739`, 200K recall around `240.6s`.

The 200K profile also passed read, bash, edit, and minimal repair tasks. That makes oMLX a real 200K contender, not just a cache experiment.

The caveat is memory and lifecycle evidence. RSS reached roughly `29-31.5GB`, higher than Rapid's KV4 lane and usually higher than our vllm-mlx observations. The earlier cache lifecycle gate passed a 200K post-task lifecycle probe, but that run should be repeated on the latest oMLX `main` before promoting oMLX over vllm-mlx. If the new cache format preserves post-task 200K reuse, oMLX becomes the most interesting challenger.

### 3. Rapid-MLX 0.6.15: newly viable at 135K

Rapid-MLX improved materially in the 0.6.15 tests. The important profile is:

- `rapid-0615-qwen35-kv4-135k`: score `0.8727`, all 135K direct probes passed, OMP read/bash tasks passed.

The key finding is cache reuse. With KV4, post-task 135K recall dropped from a cold `126.8s` to about `0.5s`. The TurboQuant paged control passed the same direct probes but did not show the same reuse: post-task 135K recall stayed around `134.5s`. KV4 also stayed near `19.2GB` RSS, much lower than the oMLX SSD-cache lane.

Rapid is not yet promoted for 200K production work. It has proven the 32K compatibility lane and the trimmed 135K context lane. The next fair test is a narrow 200K Rapid KV4 gate with the same read/read-body/bash task set and post-task recall.

### 4. llama.cpp: useful comparator, not the current default

`llama.cpp` is valuable because it gives us a non-MLX comparison point and has strong low-level Metal/flash-attention work. It has passed 135K and 200K recall paths in separate runs. In the long-agentic gate it passed post-task 200K lifecycle recall, but it was slower than the MLX candidates: about `413s` cold 200K recall and `378s` post-task lifecycle recall in that run.

The current role for llama.cpp is a regression/comparison lane. It should stay in head-to-head tests where we need to know whether MLX engines are leaving obvious speed or reliability on the table.

### 5. SwiftLM: keep watching, but not leading

SwiftLM produced promising 4B and 9B results earlier, and its release notes remain worth watching for TurboKV, stream-expert, and MoE work. It has not yet beaten the current vllm-mlx/oMLX/Rapid Qwen35 evidence for the long-context production goal. The practical use is selective retesting when SwiftLM changes touch KV cache, TurboKV, or Qwen MoE handling.

## Why The Engines Behave Differently

The benchmark results suggest three mostly independent bottlenecks.

### Tool behaviour is not the same as direct API compatibility

An engine can pass `tool_required`, `json_object`, and context recall while still failing an OMP task. The failures usually come from one of these layers:

- model/tool parser compatibility;
- OMP prompt and tool-surface shape;
- edit-tool grammar compliance;
- long multi-turn cache behaviour after tool results are appended.

This is why we keep direct probes and OMP tasks separate. Direct probes catch server/API regressions quickly. OMP tasks reveal whether the model-server combination behaves like a useful coding agent.

### Long context is mostly prefill economics unless cache reuse works

Cold long-context recall scales with prompt length. The approximate pattern:

- 32K recall is measured in seconds to tens of seconds;
- 135K recall is around two minutes for the leading MLX engines;
- 200K recall is around four minutes for vllm-mlx/oMLX and longer for llama.cpp in the runs we have.

The strategic win is not simply shaving a few seconds from cold prefill. The larger win is reliable prefix/KV reuse after agent turns. Rapid KV4's 135K post-task recall dropping to about `0.5s` is the clearest example. oMLX's SSD-cache design is attractive for the same reason, but it needs latest-main lifecycle confirmation.

### Bigger or more aggressive settings can hurt tools

The vllm-mlx overclock gate showed that more aggressive prefill, cache, or GPU settings can preserve direct recall while damaging tool compliance. That means the optimisation target is not raw throughput alone. A production profile needs a balanced pass:

- direct long-context recall;
- required tool calls and JSON;
- post-task recall;
- OMP read/bash/edit/repair tasks;
- bounded memory growth.

Profiles that improve one metric while reducing tool behaviour should remain risk profiles, not promotion candidates.

## Current Promotion Set

Use these as the known-good anchors:

- `vllm-qwen35-overnight-135k-4096-control`
- `vllm-qwen35-frontier-200k-4096-control`
- `omlx-qwen-a3b-ssd-cache-ctx-200k`
- `rapid-0615-qwen35-kv4-135k`
- `llama-qwen35-long-agentic-200k-q8kv` as a comparator, not a default

## Next Experiments

The next runs should be narrow and hypothesis-driven:

1. Re-run `bench-omlx-cache-lifecycle-gate-bg` on latest oMLX `main`.
   This validates whether the new N-tuple/paged SSD cache changes preserve post-task 200K cache reuse.

2. Add and run a Rapid 0.6.15 KV4 200K gate.
   Keep it trimmed to direct 200K probes plus read/read-body/bash tasks. Do not mix in edit-compliance until 200K cache behaviour is known.

3. Run a three-engine Qwen35 head-to-head after those two gates:
   vllm-mlx 200K control, oMLX 200K SSD cache, and Rapid KV4 200K if it passes.

4. Retest SwiftLM only when release notes touch Qwen MoE, TurboKV, stream experts, or cache lifecycle behaviour.

5. Keep Gemma experiments separate from the production Qwen lane.
   Gemma may still be valuable if speed enables fast retries, but it should not pollute Qwen production comparisons.

## Decision Rule

Promote a profile only when it passes all of these:

- direct API canaries at the target context;
- OMP read/bash/edit or the intentionally trimmed equivalent for context gates;
- post-task recall or lifecycle recall at the target context;
- no tool loops or tool overuse patterns;
- no unexplained memory growth;
- a repeat or a comparable run showing the result is not a one-off.

This keeps the tuning process aligned with the real goal: a fast enough local OMP backend that stays reliable over long, growing coding sessions.
