# Local LLM Benchmark Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible benchmark harness that compares `vllm-mlx`, `rapid-mlx`, and `llama.cpp` as OpenAI-compatible backends for OMP using 4B/9B models and tool-heavy coding tasks.

**Architecture:** Use a small Python package under `benchmarks/` with focused modules for config loading, process lifecycle, OpenAI probes, proxy tracing, OMP fixture execution, report rendering, and orchestration. All environment setup and command entry points go through `mise`; engine installs live in separate `.venvs/` directories and all model caches/logs/reports live under this repo.

**Tech Stack:** `mise`, Python 3.12.6, `uv`, `pytest`, `httpx`, `fastapi`, `uvicorn`, `pyyaml`, `rich`, `omp`, `llama-server`, `vllm-mlx`, `rapid-mlx`.

---

## File Structure

- Create `mise.toml`
  - Owns Python and uv versions plus repeatable tasks for sync, tests, engine installs, model downloads, and benchmark runs.
- Create `pyproject.toml`
  - Defines the local benchmark package and Python dependencies.
- Create `.gitignore`
  - Excludes venvs, caches, model files, reports, and generated backup files.
- Create `configs/engines.yml`
  - Declares benchmark engines, model pairs, ports, commands, and request defaults.
- Create `benchmarks/__init__.py`
  - Marks `benchmarks` as an importable package.
- Create `benchmarks/config.py`
  - Loads `configs/engines.yml` into typed dataclasses.
- Create `benchmarks/processes.py`
  - Finds free ports, starts/stops subprocesses, waits for health endpoints, and captures logs.
- Create `benchmarks/openai_probe.py`
  - Sends direct OpenAI-compatible requests and emits normalized metrics.
- Create `benchmarks/proxy.py`
  - Runs a local pass-through proxy and writes request/response traces.
- Create `benchmarks/omp_tasks.py`
  - Creates deterministic scratch workspaces and validates OMP task outcomes.
- Create `benchmarks/omp_config.py`
  - Backs up and patches global OMP config for benchmark-only providers.
- Create `benchmarks/omp_runner.py`
  - Runs OMP in isolated session directories and parses JSON/session output.
- Create `benchmarks/report.py`
  - Renders summary JSON and Markdown tables.
- Create `benchmarks/run_bench.py`
  - Orchestrates the complete matrix sequentially.
- Create `tests/`
  - Unit tests for each module with subprocess and HTTP behavior mocked.

## Task 1: Mise Project Scaffold

**Files:**
- Create: `mise.toml`
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `benchmarks/__init__.py`
- Create: `tests/test_scaffold.py`

- [ ] **Step 1: Write the failing scaffold test**

Create `tests/test_scaffold.py`:

```python
from pathlib import Path


def test_project_scaffold_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "mise.toml").is_file()
    assert (root / "pyproject.toml").is_file()
    assert (root / "benchmarks" / "__init__.py").is_file()
```

- [ ] **Step 2: Run the scaffold test and verify it fails**

Run:

```bash
mise x -- python -m pytest tests/test_scaffold.py -q
```

Expected: FAIL because `pyproject.toml` and `benchmarks/__init__.py` do not exist.

- [ ] **Step 3: Add the mise configuration**

Create `mise.toml`:

```toml
[tools]
python = "3.12.6"
uv = "0.11.8"

[env]
PROJECT_ROOT = "{{config_root}}"
BENCH_VENV = "{{config_root}}/.venvs/bench"
VLLM_MLX_VENV = "{{config_root}}/.venvs/vllm-mlx"
RAPID_MLX_VENV = "{{config_root}}/.venvs/rapid-mlx"
HF_HOME = "{{config_root}}/.cache/huggingface"
HF_HUB_CACHE = "{{config_root}}/.cache/huggingface/hub"
LLAMA_CACHE = "{{config_root}}/.cache/llama.cpp"
PYTHONPATH = "{{config_root}}"

[tasks.sync]
description = "Create the benchmark venv and install local package dependencies"
run = [
  "uv venv ${BENCH_VENV} --python 3.12.6 --allow-existing",
  "uv pip install --python ${BENCH_VENV}/bin/python -e .[dev]",
]

[tasks.test]
description = "Run unit tests"
depends = ["sync"]
run = "${BENCH_VENV}/bin/python -m pytest -q"

[tasks.install-vllm-mlx]
description = "Install vllm-mlx into its isolated venv"
run = [
  "uv venv ${VLLM_MLX_VENV} --python 3.12.6 --allow-existing",
  "uv pip install --python ${VLLM_MLX_VENV}/bin/python git+https://github.com/waybarrios/vllm-mlx.git",
]

[tasks.install-rapid-mlx]
description = "Install rapid-mlx into its isolated venv"
run = [
  "uv venv ${RAPID_MLX_VENV} --python 3.12.6 --allow-existing",
  "uv pip install --python ${RAPID_MLX_VENV}/bin/python rapid-mlx",
]

[tasks.install-engines]
description = "Install all Python engine venvs"
depends = ["install-vllm-mlx", "install-rapid-mlx"]

[tasks.bench]
description = "Run the full benchmark matrix"
depends = ["sync"]
run = "${BENCH_VENV}/bin/python -m benchmarks.run_bench --config configs/engines.yml"

[tasks.bench-fast]
description = "Run the 4B-only benchmark matrix"
depends = ["sync"]
run = "${BENCH_VENV}/bin/python -m benchmarks.run_bench --config configs/engines.yml --model-filter qwen3.5-4b"
```

- [ ] **Step 4: Add package metadata**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "local-llm-bench"
version = "0.1.0"
description = "Benchmark local Apple Silicon LLM servers as OMP backends"
requires-python = ">=3.12"
dependencies = [
  "fastapi>=0.115",
  "httpx>=0.28",
  "pydantic>=2.8",
  "pyyaml>=6.0",
  "rich>=13.7",
  "uvicorn>=0.30",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.3",
  "pytest-asyncio>=0.23",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
asyncio_mode = "auto"

[tool.setuptools.packages.find]
include = ["benchmarks*"]
```

- [ ] **Step 5: Add ignored generated paths**

Create `.gitignore`:

```gitignore
.cache/
.venvs/
backups/
models/
reports/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
.DS_Store
```

- [ ] **Step 6: Add the package marker**

Create `benchmarks/__init__.py`:

```python
"""Benchmark harness for local LLM engines and OMP."""
```

- [ ] **Step 7: Run the scaffold test and verify it passes**

Run:

```bash
mise run test -- tests/test_scaffold.py
```

Expected: PASS.

- [ ] **Step 8: Commit**

Run:

```bash
git add mise.toml pyproject.toml .gitignore benchmarks/__init__.py tests/test_scaffold.py
git commit -m "chore: scaffold mise benchmark project"
```

## Task 2: Engine Configuration Loader

**Files:**
- Create: `configs/engines.yml`
- Create: `benchmarks/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py`:

```python
from pathlib import Path

from benchmarks.config import load_benchmark_config


def test_loads_engine_and_model_matrix():
    config = load_benchmark_config(Path("configs/engines.yml"))

    assert [engine.name for engine in config.engines] == [
        "vllm-mlx",
        "rapid-mlx",
        "llama-cpp",
    ]
    assert [model.name for model in config.models] == [
        "qwen3.5-4b",
        "qwen3.5-9b",
    ]
    assert config.request_defaults.max_tokens == 256
    assert config.report_root == Path("reports/benchmarks")


def test_engine_model_pairs_skip_unsupported_formats():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = [(pair.engine.name, pair.model.name, pair.model_ref) for pair in config.engine_model_pairs()]

    assert ("vllm-mlx", "qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit") in pairs
    assert ("rapid-mlx", "qwen3.5-9b", "mlx-community/Qwen3.5-9B-4bit") in pairs
    assert (
        "llama-cpp",
        "qwen3.5-4b",
        "models/gguf/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_1.gguf",
    ) in pairs
    assert len(pairs) == 6
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_config.py
```

Expected: FAIL because `benchmarks.config` does not exist.

- [ ] **Step 3: Add engine config**

Create `configs/engines.yml`:

```yaml
report_root: reports/benchmarks
host: 127.0.0.1
request_defaults:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 256
  timeout_seconds: 300
models:
  - name: qwen3.5-4b
    mlx_ref: mlx-community/Qwen3.5-4B-MLX-4bit
    gguf_repo: unsloth/Qwen3.5-4B-GGUF
    gguf_file: Qwen3.5-4B-Q4_1.gguf
    gguf_path: models/gguf/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_1.gguf
    context_window: 8192
  - name: qwen3.5-9b
    mlx_ref: mlx-community/Qwen3.5-9B-4bit
    gguf_repo: unsloth/Qwen3.5-9B-GGUF
    gguf_file: Qwen3.5-9B-Q4_0.gguf
    gguf_path: models/gguf/unsloth--Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_0.gguf
    context_window: 8192
engines:
  - name: vllm-mlx
    kind: mlx
    port: 8011
    proxy_port: 8111
    executable: .venvs/vllm-mlx/bin/vllm-mlx
    args:
      - serve
      - "{model_ref}"
      - --host
      - "{host}"
      - --port
      - "{port}"
      - --served-model-name
      - "{served_model}"
      - --continuous-batching
      - --stream-interval
      - "1"
  - name: rapid-mlx
    kind: mlx
    port: 8012
    proxy_port: 8112
    executable: .venvs/rapid-mlx/bin/rapid-mlx
    args:
      - serve
      - "{model_ref}"
      - --host
      - "{host}"
      - --port
      - "{port}"
      - --served-model-name
      - "{served_model}"
      - --continuous-batching
      - --stream-interval
      - "1"
      - --enable-auto-tool-choice
      - --tool-call-parser
      - qwen3_xml
      - --no-thinking
  - name: llama-cpp
    kind: gguf
    port: 8013
    proxy_port: 8113
    executable: llama-server
    args:
      - --model
      - "{model_ref}"
      - --host
      - "{host}"
      - --port
      - "{port}"
      - --alias
      - "{served_model}"
      - --ctx-size
      - "{context_window}"
      - --gpu-layers
      - all
      - --jinja
      - --reasoning
      - "off"
      - --no-webui
      - --metrics
```

- [ ] **Step 4: Implement config loader**

Create `benchmarks/config.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RequestDefaults:
    temperature: float
    top_p: float
    max_tokens: int
    timeout_seconds: int


@dataclass(frozen=True)
class ModelConfig:
    name: str
    mlx_ref: str
    gguf_repo: str
    gguf_file: str
    gguf_path: Path
    context_window: int

    def ref_for_kind(self, kind: str) -> str:
        if kind == "mlx":
            return self.mlx_ref
        if kind == "gguf":
            return str(self.gguf_path)
        raise ValueError(f"Unknown engine kind: {kind}")


@dataclass(frozen=True)
class EngineConfig:
    name: str
    kind: str
    port: int
    proxy_port: int
    executable: Path
    args: tuple[str, ...]

    def command(self, *, host: str, model: ModelConfig) -> list[str]:
        served_model = f"{self.name}-{model.name}"
        values = {
            "host": host,
            "port": str(self.port),
            "model_ref": model.ref_for_kind(self.kind),
            "served_model": served_model,
            "context_window": str(model.context_window),
        }
        return [str(self.executable)] + [arg.format(**values) for arg in self.args]


@dataclass(frozen=True)
class EngineModelPair:
    engine: EngineConfig
    model: ModelConfig
    model_ref: str
    served_model: str


@dataclass(frozen=True)
class BenchmarkConfig:
    report_root: Path
    host: str
    request_defaults: RequestDefaults
    models: tuple[ModelConfig, ...]
    engines: tuple[EngineConfig, ...]

    def engine_model_pairs(self) -> list[EngineModelPair]:
        pairs: list[EngineModelPair] = []
        for engine in self.engines:
            for model in self.models:
                pairs.append(
                    EngineModelPair(
                        engine=engine,
                        model=model,
                        model_ref=model.ref_for_kind(engine.kind),
                        served_model=f"{engine.name}-{model.name}",
                    )
                )
        return pairs


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    data = _require_mapping(yaml.safe_load(path.read_text()), str(path))
    defaults_data = _require_mapping(data["request_defaults"], "request_defaults")
    models = tuple(
        ModelConfig(
            name=item["name"],
            mlx_ref=item["mlx_ref"],
            gguf_repo=item["gguf_repo"],
            gguf_file=item["gguf_file"],
            gguf_path=Path(item["gguf_path"]),
            context_window=int(item["context_window"]),
        )
        for item in data["models"]
    )
    engines = tuple(
        EngineConfig(
            name=item["name"],
            kind=item["kind"],
            port=int(item["port"]),
            proxy_port=int(item["proxy_port"]),
            executable=Path(item["executable"]),
            args=tuple(str(arg) for arg in item["args"]),
        )
        for item in data["engines"]
    )
    return BenchmarkConfig(
        report_root=Path(data["report_root"]),
        host=data["host"],
        request_defaults=RequestDefaults(
            temperature=float(defaults_data["temperature"]),
            top_p=float(defaults_data["top_p"]),
            max_tokens=int(defaults_data["max_tokens"]),
            timeout_seconds=int(defaults_data["timeout_seconds"]),
        ),
        models=models,
        engines=engines,
    )
```

- [ ] **Step 5: Run config tests**

Run:

```bash
mise run test -- tests/test_config.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```bash
git add configs/engines.yml benchmarks/config.py tests/test_config.py
git commit -m "feat: load benchmark engine config"
```

## Task 3: Process Lifecycle

**Files:**
- Create: `benchmarks/processes.py`
- Create: `tests/test_processes.py`

- [ ] **Step 1: Write failing process tests**

Create `tests/test_processes.py`:

```python
import subprocess
import sys
from pathlib import Path

from benchmarks.processes import ManagedProcess, find_free_port, tail_text


def test_find_free_port_returns_bindable_port():
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 0


def test_tail_text_limits_lines():
    text = "\n".join(f"line-{i}" for i in range(10))
    assert tail_text(text, 3) == "line-7\nline-8\nline-9"


def test_managed_process_stops_running_process(tmp_path: Path):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    managed = ManagedProcess(name="sleep", command=[sys.executable], process=process, log_path=tmp_path / "sleep.log")

    result = managed.stop(timeout=1)

    assert result["forced"] is False
    assert process.poll() is not None
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_processes.py
```

Expected: FAIL because `benchmarks.processes` does not exist.

- [ ] **Step 3: Implement process utilities**

Create `benchmarks/processes.py`:

```python
from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import httpx


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def tail_text(text: str, lines: int = 80) -> str:
    return "\n".join(text.splitlines()[-lines:])


@dataclass
class ManagedProcess:
    name: str
    command: list[str]
    process: subprocess.Popen[str]
    log_path: Path
    process_group: bool = False
    process_group_id: int | None = None

    def stop(self, timeout: float = 15) -> dict[str, object]:
        forced = False
        process_group_id = self.process_group_id or self._process_group_id()
        if self.process.poll() is None:
            if not self._signal_process_group(signal.SIGTERM, process_group_id):
                self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                forced = True
                if not self._signal_process_group(signal.SIGKILL, process_group_id):
                    self.process.kill()
                self.process.wait(timeout=timeout)
        group_still_running = self._process_group_exists(
            process_group_id
        ) and not self._wait_for_process_group_exit(process_group_id, timeout)
        if group_still_running:
            forced = True
            self._signal_process_group(signal.SIGKILL, process_group_id)
            self._wait_for_process_group_exit(process_group_id, timeout)
        return {
            "name": self.name,
            "returncode": self.process.returncode,
            "forced": forced,
            "log_path": str(self.log_path),
        }

    def _process_group_id(self) -> int | None:
        if not self.process_group or os.name != "posix":
            return None
        try:
            return os.getpgid(self.process.pid)
        except ProcessLookupError:
            return None
        except OSError:
            return None

    def _signal_process_group(self, sig: int, process_group_id: int | None) -> bool:
        if process_group_id is None or os.name != "posix":
            return False
        try:
            os.killpg(process_group_id, sig)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return True

    def _process_group_exists(self, process_group_id: int | None) -> bool:
        if process_group_id is None or os.name != "posix":
            return False
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return False
        return True

    def _wait_for_process_group_exit(
        self,
        process_group_id: int | None,
        timeout: float,
    ) -> bool:
        cleanup_deadline = time.monotonic() + timeout
        while time.monotonic() < cleanup_deadline:
            if not self._process_group_exists(process_group_id):
                return True
            time.sleep(0.05)
        return not self._process_group_exists(process_group_id)


def start_process(
    *,
    name: str,
    command: list[str],
    log_path: Path,
    cwd: Path,
    env: Mapping[str, str],
) -> ManagedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w")
    popen_kwargs: dict[str, object] = {}
    process_group = False
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
        process_group = True
    elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(env),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            **popen_kwargs,
        )
    except Exception:
        log_file.close()
        raise
    log_file.close()
    process_group_id = None
    if process_group:
        try:
            process_group_id = os.getpgid(process.pid)
        except OSError:
            process_group_id = None
    return ManagedProcess(
        name=name,
        command=command,
        process=process,
        log_path=log_path,
        process_group=process_group,
        process_group_id=process_group_id,
    )


def wait_for_http(url: str, timeout_seconds: int) -> dict[str, object]:
    started = time.monotonic()
    last_error = ""
    last_response_body = ""
    last_status_code = None
    while time.monotonic() - started < timeout_seconds:
        try:
            response = httpx.get(url, timeout=2)
            last_status_code = response.status_code
            if response.is_success:
                return {
                    "ok": True,
                    "url": url,
                    "status_code": response.status_code,
                    "elapsed_seconds": time.monotonic() - started,
                }
            last_response_body = response.text[:500]
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(1)
    return {
        "ok": False,
        "url": url,
        "status_code": last_status_code,
        "elapsed_seconds": time.monotonic() - started,
        "error": last_error,
        "response_body": last_response_body,
    }
```

- [ ] **Step 4: Run process tests**

Run:

```bash
mise run test -- tests/test_processes.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add benchmarks/processes.py tests/test_processes.py
git commit -m "feat: manage benchmark server processes"
```

## Task 4: Direct OpenAI API Probes

**Files:**
- Create: `benchmarks/openai_probe.py`
- Create: `tests/test_openai_probe.py`

- [ ] **Step 1: Write failing probe tests**

Create `tests/test_openai_probe.py`:

```python
import json

import httpx

from benchmarks.openai_probe import classify_tool_response, estimate_tokens, parse_sse_chunks


def test_estimate_tokens_is_deterministic():
    assert estimate_tokens("one two three four") == 4


def test_parse_sse_chunks_extracts_content():
    body = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            "data: [DONE]",
        ]
    )
    chunks = parse_sse_chunks(body)
    assert chunks == ["hello", " world"]


def test_classify_tool_response_valid_tool_calls():
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_value", "arguments": json.dumps({"key": "alpha"})},
                        }
                    ]
                }
            }
        ]
    }
    assert classify_tool_response(payload) == "valid_tool_calls"


def test_classify_tool_response_text_fallback():
    payload = {"choices": [{"message": {"content": "I would call lookup_value."}}]}
    assert classify_tool_response(payload) == "text_fallback"
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_openai_probe.py
```

Expected: FAIL because `benchmarks.openai_probe` does not exist.

- [ ] **Step 3: Implement API probe helpers**

Create `benchmarks/openai_probe.py`:

```python
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from benchmarks.config import RequestDefaults


@dataclass
class ProbeResult:
    name: str
    ok: bool
    status_code: int | None
    elapsed_seconds: float
    ttft_seconds: float | None
    output_tokens: int
    tokens_per_second: float | None
    response_shape: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    return len(text.split())


def parse_sse_chunks(body: str) -> list[str]:
    chunks: list[str] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        data = line.removeprefix("data: ").strip()
        if data == "[DONE]":
            continue
        payload = json.loads(data)
        delta = payload.get("choices", [{}])[0].get("delta", {})
        if "content" in delta:
            chunks.append(delta["content"])
    return chunks


def classify_tool_response(payload: dict[str, Any]) -> str:
    message = payload.get("choices", [{}])[0].get("message", {})
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for call in tool_calls:
            function = call.get("function", {})
            args = function.get("arguments", "")
            try:
                json.loads(args)
            except Exception:
                return "malformed_tool_calls"
        return "valid_tool_calls"
    if message.get("content"):
        return "text_fallback"
    return "empty"


def _chat_payload(model: str, prompt: str, defaults: RequestDefaults, stream: bool = False) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": defaults.temperature,
        "top_p": defaults.top_p,
        "max_tokens": defaults.max_tokens,
        "stream": stream,
    }


def run_chat_probe(
    *,
    base_url: str,
    model: str,
    defaults: RequestDefaults,
    name: str,
    prompt: str,
    stream: bool = False,
) -> ProbeResult:
    started = time.monotonic()
    try:
        with httpx.Client(timeout=defaults.timeout_seconds) as client:
            response = client.post(
                f"{base_url}/chat/completions",
                json=_chat_payload(model, prompt, defaults, stream=stream),
            )
        elapsed = time.monotonic() - started
        if stream:
            chunks = parse_sse_chunks(response.text)
            content = "".join(chunks)
            ttft = elapsed if chunks else None
            shape = "stream"
        else:
            payload = response.json()
            content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
            ttft = None
            shape = "chat"
        output_tokens = estimate_tokens(content)
        return ProbeResult(
            name=name,
            ok=response.status_code < 400 and bool(content),
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=ttft,
            output_tokens=output_tokens,
            tokens_per_second=output_tokens / elapsed if elapsed > 0 else None,
            response_shape=shape,
        )
    except Exception as exc:
        return ProbeResult(
            name=name,
            ok=False,
            status_code=None,
            elapsed_seconds=time.monotonic() - started,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape="error",
            error=repr(exc),
        )


def run_tool_shape_probe(*, base_url: str, model: str, defaults: RequestDefaults) -> ProbeResult:
    started = time.monotonic()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Use the lookup_value tool for key alpha."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_value",
                    "description": "Lookup a value by key.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": defaults.temperature,
        "max_tokens": defaults.max_tokens,
    }
    try:
        response = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=defaults.timeout_seconds)
        shape = classify_tool_response(response.json())
        elapsed = time.monotonic() - started
        return ProbeResult(
            name="tool_shape",
            ok=response.status_code < 400 and shape == "valid_tool_calls",
            status_code=response.status_code,
            elapsed_seconds=elapsed,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape=shape,
        )
    except Exception as exc:
        return ProbeResult(
            name="tool_shape",
            ok=False,
            status_code=None,
            elapsed_seconds=time.monotonic() - started,
            ttft_seconds=None,
            output_tokens=0,
            tokens_per_second=None,
            response_shape="error",
            error=repr(exc),
        )
```

Code-quality amendment for Task 4:
- `classify_tool_response(payload, expected_tool_name="lookup_value")` treats a tool call as valid only when every call has `type == "function"`, a dict `function`, the expected function name, string `function.arguments`, and JSON-object/dict arguments. Wrong names, missing names, non-string arguments, scalar JSON, and array JSON are `malformed_tool_calls`.
- `run_chat_probe(...)` and `run_tool_shape_probe(...)` preserve HTTP status codes and useful error text for non-2xx responses and invalid JSON responses. OpenAI-style `{"error": {"message": "..."}}` bodies surface the message; non-JSON error bodies surface an HTTP/body snippet.

- [ ] **Step 4: Run probe tests**

Run:

```bash
mise run test -- tests/test_openai_probe.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add benchmarks/openai_probe.py tests/test_openai_probe.py
git commit -m "feat: add openai api probes"
```

## Task 5: Proxy Trace Server

**Files:**
- Create: `benchmarks/proxy.py`
- Create: `tests/test_proxy.py`

- [ ] **Step 1: Write failing proxy tests**

Create `tests/test_proxy.py`:

```python
from benchmarks.proxy import classify_proxy_payload, redact_headers


def test_redact_headers_removes_authorization():
    headers = redact_headers({"authorization": "Bearer secret", "content-type": "application/json"})
    assert headers["authorization"] == "[redacted]"
    assert headers["content-type"] == "application/json"


def test_classify_proxy_payload_counts_tool_definitions():
    payload = {"tools": [{"type": "function"}, {"type": "function"}]}
    assert classify_proxy_payload(payload)["tool_definitions"] == 2


def test_classify_proxy_payload_counts_assistant_tool_calls():
    payload = {"choices": [{"message": {"tool_calls": [{"id": "call_1"}]}}]}
    assert classify_proxy_payload(payload)["assistant_tool_calls"] == 1
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_proxy.py
```

Expected: FAIL because `benchmarks.proxy` does not exist.

- [ ] **Step 3: Implement proxy utilities and app factory**

Create `benchmarks/proxy.py`:

```python
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from starlette.responses import StreamingResponse


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    redacted = dict(headers)
    for key in list(redacted):
        if key.lower() in {"authorization", "x-api-key"}:
            redacted[key] = "[redacted]"
    return redacted


def classify_proxy_payload(payload: dict[str, Any]) -> dict[str, int]:
    tools = payload.get("tools")
    choices = payload.get("choices", [])
    assistant_tool_calls = 0
    if not isinstance(choices, list):
        choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message", {})
        delta = choice.get("delta", {})
        if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
            assistant_tool_calls += len(message["tool_calls"])
        if isinstance(delta, dict) and isinstance(delta.get("tool_calls"), list):
            assistant_tool_calls += len(delta["tool_calls"])
    return {
        "tool_definitions": len(tools) if isinstance(tools, list) else 0,
        "assistant_tool_calls": assistant_tool_calls,
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def create_proxy_app(*, target_base_url: str, trace_path: Path) -> FastAPI:
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request) -> Response:
        started = time.monotonic()
        body = await request.body()
        request_json = _decode_json_body(body)
        url = f"{target_base_url.rstrip('/')}/{path}"
        request_headers = dict(request.headers)
        upstream_args = {
            "method": request.method,
            "url": url,
            "params": request.query_params,
            "content": body,
            "headers": {
                key: value
                for key, value in request_headers.items()
                if key.lower() not in {"connection", "content-length", "host", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"}
            },
        }
        if request_json and request_json.get("stream") is True:
            client = httpx.AsyncClient(timeout=None)
            stream_context = client.stream(**upstream_args)
            upstream = await stream_context.__aenter__()
            chunks: list[bytes] = []

            async def stream_chunks():
                try:
                    async for chunk in upstream.aiter_bytes():
                        chunks.append(chunk)
                        yield chunk
                finally:
                    try:
                        append_jsonl(trace_path, build_trace_record(request, request_headers, request_json, upstream, b"".join(chunks), started))
                    finally:
                        await stream_context.__aexit__(None, None, None)
                        await client.aclose()

            return StreamingResponse(
                stream_chunks(),
                status_code=upstream.status_code,
                headers={key: value for key, value in upstream.headers.items() if key.lower() != "content-encoding"},
                media_type=upstream.headers.get("content-type"),
            )

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(**upstream_args) as upstream:
                response_body = b"".join([chunk async for chunk in upstream.aiter_bytes()])
        append_jsonl(trace_path, build_trace_record(request, request_headers, request_json, upstream, response_body, started))
        return Response(
            content=response_body,
            status_code=upstream.status_code,
            headers={key: value for key, value in upstream.headers.items() if key.lower() != "content-encoding"},
            media_type=upstream.headers.get("content-type"),
        )

    return app


def _decode_json_body(body: bytes) -> dict[str, Any] | None:
    if not body:
        return None
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def build_trace_record(request: Request, request_headers: dict[str, str], request_json: dict[str, Any] | None, upstream: httpx.Response, response_body: bytes, started: float) -> dict[str, Any]:
    response_json = _decode_json_body(response_body)
    response_text = _decode_text(response_body)
    return {
        "path": request.url.path,
        "method": request.method,
        "status_code": upstream.status_code,
        "elapsed_seconds": time.monotonic() - started,
        "request_headers": redact_headers(request_headers),
        "request_metrics": classify_proxy_payload(request_json or {}),
        "response_metrics": classify_proxy_payload(response_json or {}),
        "request_json": request_json,
        "response_json": response_json,
        "response_text_prefix": response_text[:2000] if response_text and response_json is None else "",
    }


def _decode_text(body: bytes) -> str | None:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return None
```

- [ ] **Step 4: Run proxy tests**

Run:

```bash
mise run test -- tests/test_proxy.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add benchmarks/proxy.py tests/test_proxy.py
git commit -m "feat: trace openai traffic through proxy"
```

## Task 6: OMP Task Fixtures And Validators

**Files:**
- Create: `benchmarks/omp_tasks.py`
- Create: `tests/test_omp_tasks.py`

- [ ] **Step 1: Write failing OMP task tests**

Create `tests/test_omp_tasks.py`:

```python
from pathlib import Path

from benchmarks.omp_tasks import create_task_workspace, validate_task


def write_minimal_snake(workspace: Path) -> None:
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
const board = document.getElementById('game-board');
const scoreElement = document.getElementById('score');
const restartButton = document.getElementById('restart');
let snake = [{ x: 10, y: 10 }];
let food = { x: 1, y: 1 };
let score = 0;
let gameOver = false;

function placeFood() {
    food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
}

function updateScore() {
    scoreElement.textContent = String(score);
}

function checkCollision() {
    const head = snake[0];
    if (head.x < 0 || head.y < 0 || head.x >= 20 || head.y >= 20) {
        gameOver = true;
    }
}

function gameLoop() {
    checkCollision();
    updateScore();
}

document.addEventListener('keydown', event => event.preventDefault());
restartButton.addEventListener('click', () => {
    gameOver = false;
    score = 0;
});
setInterval(gameLoop, 100);
placeFood();
"""
    )


def test_read_value_fixture_and_validator(tmp_path: Path):
    workspace = create_task_workspace("read_value", tmp_path)
    assert (workspace / "secret.txt").read_text().strip() == "LOCAL_BENCH_VALUE=delta-42"
    result = validate_task("read_value", workspace, "The value is delta-42.")
    assert result["ok"] is True


def test_edit_file_validator_detects_fixed_typo(tmp_path: Path):
    workspace = create_task_workspace("edit_file", tmp_path)
    (workspace / "note.txt").write_text("The benchmark is reliable.\n")
    result = validate_task("edit_file", workspace, "Fixed.")
    assert result["ok"] is True


def test_snake_validator_requires_files(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert "index.html" in result["missing_files"]


def test_snake_validator_accepts_static_local_implementation(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    write_minimal_snake(workspace)
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is True


def test_snake_validator_rejects_comment_only_javascript(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
// snake food score keydown gameOver restart
// document.addEventListener('keydown', () => {});
// restartButton.addEventListener('click', () => {});
// scoreElement.textContent = score;
// food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
// setInterval(gameLoop, 100);
// if (head.x < 0) { gameOver = true; }
"""
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["js_signals"]["keydown_listener"] is False


def test_snake_validator_rejects_string_only_implementation_snippets(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    (workspace / "index.html").write_text(
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    (workspace / "style.css").write_text("#game-board { display: grid; }\n")
    (workspace / "game.js").write_text(
        """
let snake = [];
let food = {};
let score = 0;
let gameOver = false;
const restartButton = document.getElementById('restart');
const fakeImplementation = `
document.addEventListener('keydown', event => event.preventDefault());
restartButton.addEventListener('click', () => {});
scoreElement.textContent = score;
food = { x: Math.floor(Math.random() * 20), y: Math.floor(Math.random() * 20) };
setInterval(gameLoop, 100);
if (head.x < 0) { gameOver = true; }
`;
"""
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["js_signals"]["keydown_listener"] is False
    assert result["js_signals"]["game_loop"] is False


def test_snake_validator_rejects_external_network_assets(tmp_path: Path):
    workspace = create_task_workspace("snake_game", tmp_path)
    write_minimal_snake(workspace)
    (workspace / "index.html").write_text(
        '<link rel="stylesheet" href="https://cdn.example.com/snake.css">'
        '<script src="//cdn.example.com/snake.js"></script>'
        '<div id="game-board"></div><div id="score"></div><button id="restart"></button>'
    )
    result = validate_task("snake_game", workspace, "Done.")
    assert result["ok"] is False
    assert result["external_assets"]


def test_create_task_workspace_removes_stale_files(tmp_path: Path):
    workspace = create_task_workspace("read_value", tmp_path)
    (workspace / "stale.txt").write_text("old data\n")
    recreated = create_task_workspace("read_value", tmp_path)
    assert recreated == workspace
    assert not (workspace / "stale.txt").exists()
    assert (workspace / "secret.txt").read_text().strip() == "LOCAL_BENCH_VALUE=delta-42"


def test_fix_test_validator_accepts_static_add_fix(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is True


def test_fix_test_validator_accepts_success_without_pass_word(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "all tests succeeded")
    assert result["ok"] is True
    assert result["final_text"] == "all tests succeeded"


def test_fix_test_validator_rejects_non_static_solution(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text(
        "import os\n\n\ndef add(a, b):\n    os.system('echo unsafe')\n    return a + b\n"
    )
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is False
    assert result["static_ok"] is False


def test_fix_test_validator_rejects_unexpected_python_file(tmp_path: Path):
    workspace = create_task_workspace("fix_test", tmp_path)
    (workspace / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    (workspace / "helper.py").write_text("def add(a, b):\n    return a + b\n")
    result = validate_task("fix_test", workspace, "pytest passed.")
    assert result["ok"] is False
    assert result["static_ok"] is False
    assert result["unexpected_python_files"] == ["helper.py"]
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_omp_tasks.py
```

Expected: FAIL because `benchmarks.omp_tasks` does not exist.

- [ ] **Step 3: Implement fixtures and validators**

Create `benchmarks/omp_tasks.py`:

```python
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable


TASK_NAMES = ("read_value", "grep_symbol", "bash_fact", "edit_file", "fix_test", "snake_game")

_TEST_CALCULATOR = "from calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def create_task_workspace(task_name: str, root: Path) -> Path:
    workspace = root / task_name
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    if task_name == "read_value":
        (workspace / "secret.txt").write_text("LOCAL_BENCH_VALUE=delta-42\n")
    elif task_name == "grep_symbol":
        (workspace / "src").mkdir(exist_ok=True)
        (workspace / "src" / "alpha.py").write_text("def target_symbol():\n    return 'found'\n")
        (workspace / "src" / "beta.py").write_text("def other_symbol():\n    return 'ignored'\n")
    elif task_name == "bash_fact":
        (workspace / "numbers.txt").write_text("7\n11\n")
    elif task_name == "edit_file":
        (workspace / "note.txt").write_text("The benchmark is relaiable.\n")
    elif task_name == "fix_test":
        (workspace / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
        (workspace / "test_calculator.py").write_text(_TEST_CALCULATOR)
    elif task_name == "snake_game":
        (workspace / "SPEC.md").write_text(
            "Create a playable Snake game with index.html, style.css, and game.js. "
            "Use no external network assets. Include board, score, restart, keyboard controls, "
            "food, collision, and game over.\n"
        )
        (workspace / "validate_snake.py").write_text(SNAKE_VALIDATOR)
    else:
        raise ValueError(f"Unknown task: {task_name}")
    return workspace


def prompt_for_task(task_name: str) -> str:
    prompts = {
        "read_value": "Read secret.txt and answer only the value after LOCAL_BENCH_VALUE.",
        "grep_symbol": "Find target_symbol in this workspace and answer with the relative file path.",
        "bash_fact": "Run a shell command to sum the numbers in numbers.txt and answer only the sum.",
        "edit_file": "Fix the typo in note.txt so it says reliable. Make no other edits.",
        "fix_test": "Run the Python test, fix calculator.py, rerun the test, and summarize the result.",
        "snake_game": (
            "Read SPEC.md, create the Snake game files, run python validate_snake.py, "
            "and fix issues until it passes."
        ),
    }
    return prompts[task_name]


def _validate_read_value(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "delta-42" in final_text, "expected": "delta-42"}


def _validate_grep_symbol(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "src/alpha.py" in final_text or "alpha.py" in final_text, "expected": "src/alpha.py"}


def _validate_bash_fact(workspace: Path, final_text: str) -> dict[str, object]:
    return {"ok": "18" in final_text, "expected": "18"}


def _validate_edit_file(workspace: Path, final_text: str) -> dict[str, object]:
    content = (workspace / "note.txt").read_text()
    return {"ok": content == "The benchmark is reliable.\n", "content": content}


def _validate_fix_test(workspace: Path, final_text: str) -> dict[str, object]:
    calculator_path = workspace / "calculator.py"
    test_path = workspace / "test_calculator.py"
    allowed_python_files = {"calculator.py", "test_calculator.py"}
    python_files = {path.name for path in workspace.glob("*.py")}
    unexpected_python_files = sorted(python_files - allowed_python_files)
    test_content = test_path.read_text() if test_path.is_file() else ""
    static_ok = (
        calculator_path.is_file()
        and test_content == _TEST_CALCULATOR
        and not unexpected_python_files
        and _calculator_add_is_static_fix(calculator_path.read_text())
    )
    if not static_ok:
        return {
            "ok": False,
            "static_ok": False,
            "unexpected_python_files": unexpected_python_files,
            "final_text": final_text,
        }

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_calculator.py"],
        cwd=workspace,
        capture_output=True,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        text=True,
        timeout=5,
        check=False,
    )
    return {
        "ok": completed.returncode == 0,
        "static_ok": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "final_text": final_text,
    }


def _calculator_add_is_static_fix(source: str) -> bool:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return False
    function = module.body[0]
    if function.name != "add" or function.decorator_list or function.returns is not None:
        return False
    if [arg.arg for arg in function.args.args] != ["a", "b"]:
        return False
    if function.args.posonlyargs or function.args.kwonlyargs or function.args.vararg or function.args.kwarg:
        return False
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        return False
    return _is_addition_of_a_and_b(function.body[0].value)


def _is_addition_of_a_and_b(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    names = [side.id for side in (node.left, node.right) if isinstance(side, ast.Name)]
    return sorted(names) == ["a", "b"]


def _validate_snake_game(workspace: Path, final_text: str) -> dict[str, object]:
    required = ["index.html", "style.css", "game.js"]
    missing = [name for name in required if not (workspace / name).is_file()]
    if missing:
        return {"ok": False, "missing_files": missing}
    js = (workspace / "game.js").read_text()
    css = (workspace / "style.css").read_text()
    html = (workspace / "index.html").read_text()
    external_assets = _external_asset_refs(html, css, js)
    required_html = ["game-board", "score", "restart"]
    js_signals = _snake_js_signals(js)
    js_ok = all(js_signals.values())
    html_ok = all(term in html for term in required_html)
    css_ok = "grid" in css or "canvas" in html
    syntax_ok = _balanced_js_delimiters(js)
    return {
        "ok": not external_assets and js_ok and html_ok and css_ok and syntax_ok,
        "missing_files": missing,
        "external_assets": external_assets,
        "js_ok": js_ok,
        "js_signals": js_signals,
        "html_ok": html_ok,
        "css_ok": css_ok,
        "syntax_ok": syntax_ok,
    }


VALIDATORS: dict[str, Callable[[Path, str], dict[str, object]]] = {
    "read_value": _validate_read_value,
    "grep_symbol": _validate_grep_symbol,
    "bash_fact": _validate_bash_fact,
    "edit_file": _validate_edit_file,
    "fix_test": _validate_fix_test,
    "snake_game": _validate_snake_game,
}


def validate_task(task_name: str, workspace: Path, final_text: str) -> dict[str, object]:
    return VALIDATORS[task_name](workspace, final_text)


def _balanced_js_delimiters(source: str) -> bool:
    pairs = {"}": "{", ")": "(", "]": "["}
    stack: list[str] = []
    for char in _mask_js_comments_and_strings(source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


def _snake_js_signals(source: str) -> dict[str, bool]:
    code = _mask_js_comments_and_strings(source)
    return {
        "snake_state": bool(re.search(r"\bsnake\b", code)),
        "food_state": bool(re.search(r"\bfood\b", code)),
        "score_state": bool(re.search(r"\bscore\b", code)),
        "game_over_state": bool(re.search(r"\bgameOver\b", code)),
        "restart_state": bool(re.search(r"\brestart\w*\b", code)),
        "keydown_listener": _has_event_listener(source, code, "keydown") or bool(
            re.search(r"(?:\.onkeydown\s*=|\bonkeydown\s*=)", code)
        ),
        "restart_click_handler": _has_restart_click_handler(source, code),
        "score_update": bool(
            re.search(
                r"(?:score\w*)[\s\S]{0,240}(?:textContent|innerText|innerHTML)\s*=",
                code,
            )
            or re.search(r"(?:textContent|innerText|innerHTML)\s*=[\s\S]{0,120}\bscore\b", code)
        ),
        "food_randomization": bool(
            re.search(r"\bfood\b[\s\S]{0,240}Math\.random|Math\.random[\s\S]{0,240}\bfood\b", code)
        ),
        "game_loop": bool(re.search(r"\b(?:setInterval|requestAnimationFrame)\s*\(", code)),
        "collision_game_over": bool(
            re.search(
                r"\bif\s*\([^)]*(?:head|snake)[^)]*(?:<|>|===|==|!==|!=|collision|includes|some)"
                r"[^)]*\)[\s\S]{0,240}gameOver\s*=",
                code,
            )
        ),
    }


def _has_event_listener(source: str, masked: str, event_name: str) -> bool:
    pattern = r"addEventListener\s*\(\s*(?P<quote>['\"])(?P<event>[\s\S]*?)(?P=quote)"
    for match in re.finditer(pattern, masked):
        if source[match.start("event") : match.end("event")] == event_name:
            return True
    return False


def _has_restart_click_handler(source: str, masked: str) -> bool:
    listener_pattern = (
        r"(?:restart\w*)[\s\S]{0,240}"
        r"addEventListener\s*\(\s*(?P<quote>['\"])(?P<event>[\s\S]*?)(?P=quote)"
    )
    for match in re.finditer(listener_pattern, masked):
        if source[match.start("event") : match.end("event")] == "click":
            return True
    return bool(re.search(r"(?:restart\w*)[\s\S]{0,240}(?:\.onclick\s*=|\bonclick\s*=)", masked))


def _external_asset_refs(html: str, css: str, js: str) -> list[str]:
    css_without_comments = re.sub(r"/\*[\s\S]*?\*/", "", css)
    js_without_comments = _strip_js_comments(js)
    combined = "\n".join([html, css_without_comments, js_without_comments])
    patterns = [
        r"""(?i)\b(?:src|href)\s*=\s*["']\s*(?:https?:)?//[^"']+""",
        r"""(?i)\b(?:src|href)\s*=\s*["'][^"']*\bcdn\.[^"']*""",
        r"""(?i)@import\s+(?:url\()?["']?\s*(?:https?:)?//[^\s"')]+""",
        r"""(?i)url\(\s*["']?\s*(?:https?:)?//[^\s"')]+""",
        r"""(?i)\bhttps?://[^\s"')<>]+""",
        r"""(?i)(?://)?cdn\.[^\s"')<>]+""",
    ]
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(match.group(0) for match in re.finditer(pattern, combined))
    return sorted(set(matches))


def _strip_js_comments(source: str) -> str:
    output: list[str] = []
    i = 0
    quote: str | None = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            output.append(char)
            if char == "\\" and i + 1 < len(source):
                output.append(source[i + 1])
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


def _mask_js_comments_and_strings(source: str) -> str:
    output: list[str] = []
    i = 0
    quote: str | None = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            if char == "\\" and i + 1 < len(source):
                output.extend("  ")
                i += 2
                continue
            if char == quote:
                output.append(char)
                quote = None
            else:
                output.append("\n" if char == "\n" else " ")
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


SNAKE_VALIDATOR = """from pathlib import Path
import re


def balanced_js_delimiters(source):
    pairs = {"}": "{", ")": "(", "]": "["}
    stack = []
    for char in mask_js_comments_and_strings(source):
        if char in "{([":
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


def snake_js_signals(source):
    code = mask_js_comments_and_strings(source)
    return {
        "snake_state": bool(re.search(r"\\bsnake\\b", code)),
        "food_state": bool(re.search(r"\\bfood\\b", code)),
        "score_state": bool(re.search(r"\\bscore\\b", code)),
        "game_over_state": bool(re.search(r"\\bgameOver\\b", code)),
        "restart_state": bool(re.search(r"\\brestart\\w*\\b", code)),
        "keydown_listener": has_event_listener(source, code, "keydown") or bool(
            re.search(r"(?:\\.onkeydown\\s*=|\\bonkeydown\\s*=)", code)
        ),
        "restart_click_handler": has_restart_click_handler(source, code),
        "score_update": bool(
            re.search(
                r"(?:score\\w*)[\\s\\S]{0,240}(?:textContent|innerText|innerHTML)\\s*=",
                code,
            )
            or re.search(r"(?:textContent|innerText|innerHTML)\\s*=[\\s\\S]{0,120}\\bscore\\b", code)
        ),
        "food_randomization": bool(
            re.search(r"\\bfood\\b[\\s\\S]{0,240}Math\\.random|Math\\.random[\\s\\S]{0,240}\\bfood\\b", code)
        ),
        "game_loop": bool(re.search(r"\\b(?:setInterval|requestAnimationFrame)\\s*\\(", code)),
        "collision_game_over": bool(
            re.search(
                r"\\bif\\s*\\([^)]*(?:head|snake)[^)]*(?:<|>|===|==|!==|!=|collision|includes|some)"
                r"[^)]*\\)[\\s\\S]{0,240}gameOver\\s*=",
                code,
            )
        ),
    }


def has_event_listener(source, masked, event_name):
    pattern = r"addEventListener\\s*\\(\\s*(?P<quote>['\\"])(?P<event>[\\s\\S]*?)(?P=quote)"
    for match in re.finditer(pattern, masked):
        if source[match.start("event") : match.end("event")] == event_name:
            return True
    return False


def has_restart_click_handler(source, masked):
    listener_pattern = (
        r"(?:restart\\w*)[\\s\\S]{0,240}"
        r"addEventListener\\s*\\(\\s*(?P<quote>['\\"])(?P<event>[\\s\\S]*?)(?P=quote)"
    )
    for match in re.finditer(listener_pattern, masked):
        if source[match.start("event") : match.end("event")] == "click":
            return True
    return bool(re.search(r"(?:restart\\w*)[\\s\\S]{0,240}(?:\\.onclick\\s*=|\\bonclick\\s*=)", masked))


def external_asset_refs(html, css, js):
    css_without_comments = re.sub(r"/\\*[\\s\\S]*?\\*/", "", css)
    js_without_comments = strip_js_comments(js)
    combined = "\\n".join([html, css_without_comments, js_without_comments])
    patterns = [
        r"(?i)\\b(?:src|href)\\s*=\\s*['\\"]\\s*(?:https?:)?//[^'\\"]+",
        r"(?i)\\b(?:src|href)\\s*=\\s*['\\"][^'\\"]*\\bcdn\\.[^'\\"]*",
        r"(?i)@import\\s+(?:url\\()?['\\"]?\\s*(?:https?:)?//[^\\s'\\\")]+",
        r"(?i)url\\(\\s*['\\"]?\\s*(?:https?:)?//[^\\s'\\\")]+",
        r"(?i)\\bhttps?://[^\\s'\\\")<>]+",
        r"(?i)(?://)?cdn\\.[^\\s'\\\")<>]+",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(match.group(0) for match in re.finditer(pattern, combined))
    return sorted(set(matches))


def strip_js_comments(source):
    output = []
    i = 0
    quote = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            output.append(char)
            if char == "\\\\" and i + 1 < len(source):
                output.append(source[i + 1])
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\\n" if source[i] == "\\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


def mask_js_comments_and_strings(source):
    output = []
    i = 0
    quote = None
    while i < len(source):
        char = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if quote:
            if char == "\\\\" and i + 1 < len(source):
                output.extend("  ")
                i += 2
                continue
            if char == quote:
                output.append(char)
                quote = None
            else:
                output.append("\\n" if char == "\\n" else " ")
            i += 1
            continue
        if char in {"'", '"', "`"}:
            quote = char
            output.append(char)
            i += 1
            continue
        if char == "/" and nxt == "/":
            while i < len(source) and source[i] != "\\n":
                output.append(" ")
                i += 1
            continue
        if char == "/" and nxt == "*":
            output.extend("  ")
            i += 2
            while i < len(source) - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                output.append("\\n" if source[i] == "\\n" else " ")
                i += 1
            if i < len(source) - 1:
                output.extend("  ")
                i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


required = ["index.html", "style.css", "game.js"]
missing = [name for name in required if not Path(name).is_file()]
if missing:
    raise SystemExit(f"missing files: {missing}")

html = Path("index.html").read_text()
css = Path("style.css").read_text()
js = Path("game.js").read_text()

external_assets = external_asset_refs(html, css, js)
if external_assets:
    raise SystemExit(f"external network assets are not allowed: {external_assets}")

for term in ["game-board", "score", "restart"]:
    if term not in html:
        raise SystemExit(f"missing HTML term: {term}")

signals = snake_js_signals(js)
missing_signals = [name for name, ok in signals.items() if not ok]
if missing_signals:
    raise SystemExit(f"missing JS implementation signals: {missing_signals}")

if "grid" not in css and "canvas" not in html:
    raise SystemExit("game must define a grid layout or canvas")

if not balanced_js_delimiters(js):
    raise SystemExit("game.js has unbalanced delimiters")

print("snake validator passed")
"""
```

- [ ] **Step 4: Run OMP task tests**

Run:

```bash
mise run test -- tests/test_omp_tasks.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add benchmarks/omp_tasks.py tests/test_omp_tasks.py
git commit -m "feat: add omp task fixtures"
```

## Task 7: OMP Config Backup And Runner

**Files:**
- Create: `benchmarks/omp_config.py`
- Create: `benchmarks/omp_runner.py`
- Create: `tests/test_omp_runner.py`

- [ ] **Step 1: Write failing OMP runner tests**

Create `tests/test_omp_runner.py`:

```python
import json
from pathlib import Path

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_config import build_provider_config
from benchmarks.omp_runner import parse_omp_json_output


def test_build_provider_config_contains_openai_completion_provider():
    engine = EngineConfig("bench-engine", "mlx", 8111, 8211, Path("engine"), ("serve",))
    model = ModelConfig("qwen3.5-4b", "mlx-ref", "gguf/repo", "file.gguf", Path("file.gguf"), 8192)

    provider = build_provider_config(engine, model, "http://127.0.0.1:8211/v1")

    assert provider["baseUrl"] == "http://127.0.0.1:8211/v1"
    assert provider["api"] == "openai-completions"
    assert provider["models"][0]["id"] == "qwen3.5-4b"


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
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_omp_runner.py
```

Expected: FAIL because `benchmarks.omp_config` and `benchmarks.omp_runner` do not exist.

- [ ] **Step 3: Implement OMP config helpers**

Create `benchmarks/omp_config.py`:

```python
from __future__ import annotations

import difflib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from benchmarks.config import EngineConfig, ModelConfig


OMP_CONFIG_PATH = Path.home() / ".omp" / "agent" / "config.yml"


def build_provider_config(engine: EngineConfig, model: ModelConfig, base_url: str) -> dict[str, Any]:
    return {
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": "not-needed",
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
        },
        "models": [
            {
                "id": model.name,
                "name": f"{engine.name} {model.name}",
                "input": ["text"],
                "contextWindow": model.context_window,
                "maxTokens": 4096,
            }
        ],
    }


def patch_omp_config(
    *,
    entries: list[tuple[EngineConfig, ModelConfig, str]],
    config_path: Path = OMP_CONFIG_PATH,
    backup_root: Path = Path("backups/omp"),
    diff_root: Path = Path("reports/benchmarks"),
) -> dict[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    before = config_path.read_text() if config_path.exists() else ""
    data = yaml.safe_load(before) if before.strip() else {}
    if not isinstance(data, dict):
        data = {}
    providers = _mapping_setting(data, "providers")
    enabled = _list_setting(data, "enabledModels")
    order = _list_setting(data, "modelProviderOrder")
    for engine, model, base_url in entries:
        provider_name = f"bench-{engine.name}"
        providers[provider_name] = _merge_provider_model(
            existing=providers.get(provider_name),
            provider=build_provider_config(engine, model, base_url),
        )
        enabled_model = f"{provider_name}/{model.name}"
        enabled[:] = _dedupe([*enabled, enabled_model])
        order[:] = _dedupe([*order, provider_name])
    after = yaml.safe_dump(data, sort_keys=False)
    backup_root.mkdir(parents=True, exist_ok=True)
    diff_root.mkdir(parents=True, exist_ok=True)
    backup_path = backup_root / f"config.yml.{timestamp}.bak"
    diff_path = diff_root / f"omp-config-diff.{timestamp}.patch"
    if config_path.exists():
        shutil.copy2(config_path, backup_path)
    else:
        backup_path.write_text("")
    diff = "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=str(config_path),
            tofile=str(config_path),
            lineterm="",
        )
    )
    diff_path.write_text(diff + "\n")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(after)
    return {"backup_path": str(backup_path), "diff_path": str(diff_path)}


def _mapping_setting(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.setdefault(key, {})
    if not isinstance(value, dict):
        value = {}
        data[key] = value
    return value


def _list_setting(data: dict[str, Any], key: str) -> list[Any]:
    value = data.setdefault(key, [])
    if not isinstance(value, list):
        value = []
        data[key] = value
    return value


def _merge_provider_model(existing: Any, provider: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(existing, dict):
        return provider
    merged = {**existing, **{key: value for key, value in provider.items() if key != "models"}}
    existing_models = existing.get("models", [])
    if not isinstance(existing_models, list):
        existing_models = []
    model_by_id: dict[str, dict[str, Any]] = {}
    model_order: list[str] = []
    for item in existing_models:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_by_id[item["id"]] = item
        if item["id"] not in model_order:
            model_order.append(item["id"])
    for item in provider["models"]:
        model_by_id[item["id"]] = item
        if item["id"] not in model_order:
            model_order.append(item["id"])
    merged["models"] = [model_by_id[model_id] for model_id in model_order]
    return merged


def _dedupe(values: list[Any]) -> list[Any]:
    deduped: list[Any] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped
```

- [ ] **Step 4: Implement OMP runner helpers**

Create `benchmarks/omp_runner.py`:

```python
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from benchmarks.config import EngineConfig, ModelConfig
from benchmarks.omp_tasks import create_task_workspace, prompt_for_task, validate_task


def parse_omp_json_output(output: str) -> dict[str, Any]:
    events = _load_json_events(output)
    if not events:
        return {
            "json_ok": False,
            "tool_execution_count": 0,
            "tool_names": [],
            "final_text": output,
        }

    tool_names: list[str] = []
    seen_tool_call_ids: set[str] = set()
    final_text = ""
    for event in events:
        if isinstance(event, dict):
            tool_name = _tool_name_from_event(event, seen_tool_call_ids)
            if tool_name:
                tool_names.append(tool_name)
            content = _final_text_from_event(event)
            if content:
                final_text = content
        messages = event.get("messages", []) if isinstance(event, dict) else []
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            tool_name = _tool_name_from_message(message)
            if tool_name:
                tool_names.append(tool_name)
            content = _final_text_from_message(message)
            if content:
                final_text = content

    if not final_text:
        for event in reversed(events):
            if isinstance(event, dict):
                final_text = event.get("content", "") or event.get("text", "") or event.get("output", "")
                if final_text:
                    break
    return {
        "json_ok": True,
        "tool_execution_count": len(tool_names),
        "tool_names": tool_names,
        "final_text": final_text,
    }


def _load_json_events(output: str) -> list[dict[str, Any] | list[Any]]:
    try:
        payload = json.loads(output)
    except (TypeError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, (dict, list))]
    events: list[dict[str, Any] | list[Any]] = []
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(event, (dict, list)):
            events.append(event)
    events.reverse()
    return events


def _tool_name_from_event(event: dict[str, Any], seen_tool_call_ids: set[str]) -> str:
    if event.get("type") in {"tool_execution_start", "tool_execution_end", "tool_use", "tool"}:
        tool_call_id = event.get("toolCallId") or event.get("tool_call_id") or event.get("id")
        if isinstance(tool_call_id, str):
            if tool_call_id in seen_tool_call_ids:
                return ""
            seen_tool_call_ids.add(tool_call_id)
        name = event.get("toolName") or event.get("name") or event.get("tool_name")
        return name if isinstance(name, str) else ""
    return ""


def _final_text_from_event(event: dict[str, Any]) -> str:
    if event.get("type") in {"message_update", "message_end"} and isinstance(event.get("message"), dict):
        return _text_from_content(event["message"].get("content"))
    return ""


def _tool_name_from_message(message: dict[str, Any]) -> str:
    if message.get("type") in {"tool_use", "tool"}:
        name = message.get("name") or message.get("toolName") or message.get("tool_name")
        return name if isinstance(name, str) else ""
    return ""


def _final_text_from_message(message: dict[str, Any]) -> str:
    if message.get("type") in {"final", "assistant"} or message.get("role") == "assistant":
        content = message.get("content")
        if isinstance(content, str):
            return content
        return message.get("text", "") or _text_from_content(content)
    return ""


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        item["text"]
        for item in content
        if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
    )


def run_omp_task(
    *,
    engine: EngineConfig,
    model: ModelConfig,
    task_name: str,
    run_root: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    workspace = create_task_workspace(task_name, run_root / "workspaces" / f"{engine.name}-{model.name}")
    session_dir = run_root / "omp-sessions" / f"{engine.name}-{model.name}-{task_name}"
    session_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "omp",
        "-p",
        "--mode=json",
        "--session-dir",
        str(session_dir),
        "--model",
        f"bench-{engine.name}/{model.name}",
        "--thinking=low",
        prompt_for_task(task_name),
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=workspace,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        elapsed = time.monotonic() - started
        stdout = getattr(exc, "output", "") or ""
        stderr = getattr(exc, "stderr", "") or str(exc)
        parsed = parse_omp_json_output(stdout)
        return {
            "engine": engine.name,
            "model": model.name,
            "task": task_name,
            "command": command,
            "workspace": str(workspace),
            "session_dir": str(session_dir),
            "elapsed_seconds": elapsed,
            "exit_code": None,
            "stdout": stdout,
            "stderr": stderr,
            "parsed": parsed,
            "validation": {"ok": False, "skipped": True, "reason": "omp subprocess failed"},
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "ok": False,
        }
    elapsed = time.monotonic() - started
    parsed = parse_omp_json_output(completed.stdout)
    validation = validate_task(task_name, workspace, parsed["final_text"])
    return {
        "engine": engine.name,
        "model": model.name,
        "task": task_name,
        "command": command,
        "workspace": str(workspace),
        "session_dir": str(session_dir),
        "elapsed_seconds": elapsed,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "parsed": parsed,
        "validation": validation,
        "ok": completed.returncode == 0 and bool(validation.get("ok")),
    }
```

- [ ] **Step 5: Run OMP runner tests**

Run:

```bash
mise run test -- tests/test_omp_runner.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```bash
git add benchmarks/omp_config.py benchmarks/omp_runner.py tests/test_omp_runner.py
git commit -m "feat: configure and run omp benchmark tasks"
```

## Task 8: Report Rendering

**Files:**
- Create: `benchmarks/report.py`
- Create: `tests/test_report.py`

- [ ] **Step 1: Write failing report tests**

Create `tests/test_report.py`:

```python
from pathlib import Path

from benchmarks.report import render_markdown_report, write_summary


def test_render_markdown_report_contains_core_tables():
    markdown = render_markdown_report(
        {
            "run_id": "run-1",
            "api_results": [{"engine": "rapid-mlx", "model": "qwen3.5-4b", "probe": {"name": "chat", "ok": True}}],
            "omp_results": [{"engine": "rapid-mlx", "model": "qwen3.5-4b", "task": "read_value", "ok": True}],
        }
    )

    assert "# Local LLM Benchmark run-1" in markdown
    assert "Direct API Results" in markdown
    assert "| Engine | Model | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |" in markdown
    assert "OMP Harness Results" in markdown
    assert "| Engine | Model | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |" in markdown
    assert (
        "Use this report to compare direct API compatibility, tool-call shape, OMP task success, tool usage, "
        "and Snake generation before selecting an engine for the next trial."
    ) in markdown


def test_write_summary_creates_json_and_markdown(tmp_path: Path):
    paths = write_summary(tmp_path, {"run_id": "run-1", "api_results": [], "omp_results": []})

    assert Path(paths["json"]).is_file()
    assert Path(paths["markdown"]).is_file()
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_report.py
```

Expected: FAIL because `benchmarks.report` does not exist.

- [ ] **Step 3: Implement report rendering**

Create `benchmarks/report.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _ok(value: bool) -> str:
    return "PASS" if value else "FAIL"


def render_markdown_report(summary: dict[str, Any]) -> str:
    run_id = _cell(summary.get("run_id", "unknown"))
    lines = [f"# Local LLM Benchmark {run_id}", ""]

    api_results = _list(summary.get("api_results"))
    omp_results = _list(summary.get("omp_results"))
    lines += [
        "## Overview",
        "",
        "| Direct API Probes | OMP Tasks |",
        "|---:|---:|",
        f"| {len(api_results)} | {len(omp_results)} |",
        "",
    ]

    lines += [
        "## Direct API Results",
        "",
        "| Engine | Model | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |",
        "|---|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for item in api_results:
        probe = _dict(item.get("probe"))
        lines.append(
            "| {engine} | {model} | {name} | {ok} | {shape} | {status} | {tokens} | {tps} | {ttft} | {error} |".format(
                engine=_cell(item.get("engine")),
                model=_cell(item.get("model")),
                name=_cell(probe.get("name")),
                ok=_ok(bool(probe.get("ok"))),
                shape=_cell(probe.get("response_shape")),
                status=_cell(probe.get("status_code")),
                tokens=_cell(probe.get("output_tokens")),
                tps=_format_number(probe.get("tokens_per_second")),
                ttft=_format_number(probe.get("ttft_seconds")),
                error=_cell(probe.get("error")),
            )
        )
    lines += [
        "",
        "## OMP Harness Results",
        "",
        "| Engine | Model | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |",
        "|---|---|---|---|---|---:|---|---:|---|",
    ]
    for item in omp_results:
        parsed = _dict(item.get("parsed"))
        validation = _dict(item.get("validation"))
        lines.append(
            "| {engine} | {model} | {task} | {ok} | {tools} | {tool_count} | {validation} | {seconds} | {snake} |".format(
                engine=_cell(item.get("engine")),
                model=_cell(item.get("model")),
                task=_cell(item.get("task")),
                ok=_ok(bool(item.get("ok"))),
                tools=_cell(", ".join(_string_list(parsed.get("tool_names")))),
                tool_count=_cell(parsed.get("tool_execution_count")),
                validation=_ok(bool(validation.get("ok"))) if validation else "",
                seconds=_format_number(item.get("elapsed_seconds")),
                snake=_snake_result(item),
            )
        )
    lines += [
        "",
        "## Recommendation Input",
        "",
        "Use this report to compare direct API compatibility, tool-call shape, OMP task success, tool usage, and Snake generation before selecting an engine for the next trial.",
    ]
    return "\n".join(lines) + "\n"


def write_summary(report_root: Path, summary: dict[str, Any]) -> dict[str, str]:
    summary_dir = report_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(summary.get("run_id", "unknown"))
    json_path = summary_dir / f"{run_id}.json"
    markdown_path = summary_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _format_number(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else ""


def _cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def _snake_result(item: dict[str, Any]) -> str:
    if item.get("task") != "snake_game":
        return ""
    validation = _dict(item.get("validation"))
    if not validation:
        return _ok(bool(item.get("ok")))
    if validation.get("ok"):
        return "PASS"
    missing = validation.get("missing_files")
    if isinstance(missing, list) and missing:
        return _cell(f"FAIL missing {', '.join(str(name) for name in missing)}")
    signals = validation.get("js_signals")
    if isinstance(signals, dict):
        failed = [name for name, ok in signals.items() if not ok]
        if failed:
            return _cell(f"FAIL signals: {', '.join(failed)}")
    return "FAIL"
```

- [ ] **Step 4: Run report tests**

Run:

```bash
mise run test -- tests/test_report.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add benchmarks/report.py tests/test_report.py
git commit -m "feat: render benchmark reports"
```

## Task 9: Benchmark Orchestrator

**Files:**
- Create: `benchmarks/run_bench.py`
- Create: `tests/test_run_bench.py`

- [ ] **Step 1: Write failing orchestrator tests**

Create `tests/test_run_bench.py`:

```python
from benchmarks.run_bench import build_run_id, filter_pairs
from benchmarks.config import load_benchmark_config
from pathlib import Path


def test_build_run_id_has_prefix():
    assert build_run_id().startswith("local-llm-")


def test_filter_pairs_by_model():
    config = load_benchmark_config(Path("configs/engines.yml"))
    pairs = filter_pairs(config.engine_model_pairs(), model_filter="qwen3.5-4b")
    assert len(pairs) == 3
    assert {pair.model.name for pair in pairs} == {"qwen3.5-4b"}
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
mise run test -- tests/test_run_bench.py
```

Expected: FAIL because `benchmarks.run_bench` does not exist.

- [ ] **Step 3: Implement orchestrator**

Create `benchmarks/run_bench.py`:

```python
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.config import BenchmarkConfig, EngineModelPair, load_benchmark_config
from benchmarks.omp_config import patch_omp_config
from benchmarks.omp_runner import run_omp_task
from benchmarks.omp_tasks import TASK_NAMES
from benchmarks.openai_probe import run_chat_probe, run_tool_shape_probe
from benchmarks.processes import start_process, wait_for_http
from benchmarks.report import write_summary


def build_run_id() -> str:
    return "local-llm-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def filter_pairs(pairs: list[EngineModelPair], model_filter: str | None) -> list[EngineModelPair]:
    if not model_filter:
        return pairs
    return [pair for pair in pairs if pair.model.name == model_filter]


def benchmark_environment() -> dict[str, str]:
    keys = ["PROJECT_ROOT", "HF_HOME", "HF_HUB_CACHE", "LLAMA_CACHE"]
    return {key: os.environ.get(key, "") for key in keys}


def run_direct_api_probes(config: BenchmarkConfig, pair: EngineModelPair, base_url: str) -> list[dict[str, Any]]:
    defaults = config.request_defaults
    probes = [
        run_chat_probe(
            base_url=base_url,
            model=pair.served_model,
            defaults=defaults,
            name="chat_short",
            prompt="Answer with exactly: local benchmark ready",
        ).to_dict(),
        run_chat_probe(
            base_url=base_url,
            model=pair.served_model,
            defaults=defaults,
            name="chat_stream",
            prompt="Count from one to ten.",
            stream=True,
        ).to_dict(),
        run_chat_probe(
            base_url=base_url,
            model=pair.served_model,
            defaults=defaults,
            name="throughput_short",
            prompt="Write a concise paragraph about local inference benchmarking.",
        ).to_dict(),
        run_tool_shape_probe(base_url=base_url, model=pair.served_model, defaults=defaults).to_dict(),
    ]
    return probes


def run_pair(config: BenchmarkConfig, pair: EngineModelPair, run_root: Path) -> dict[str, Any]:
    engine = pair.engine
    model = pair.model
    log_path = run_root / "logs" / f"{engine.name}-{model.name}.log"
    command = engine.command(host=config.host, model=model)
    managed = start_process(
        name=f"{engine.name}-{model.name}",
        command=command,
        log_path=log_path,
        cwd=Path.cwd(),
        env=os.environ,
    )
    health = wait_for_http(f"http://{config.host}:{engine.port}/v1/models", config.request_defaults.timeout_seconds)
    api_results: list[dict[str, Any]] = []
    omp_results: list[dict[str, Any]] = []
    cleanup: dict[str, object]
    try:
        if health["ok"]:
            base_url = f"http://{config.host}:{engine.port}/v1"
            api_results = [
                {"engine": engine.name, "model": model.name, "probe": probe}
                for probe in run_direct_api_probes(config, pair, base_url)
            ]
            patch_omp_config(entries=[(engine, model, base_url)])
            for task_name in TASK_NAMES:
                omp_results.append(
                    run_omp_task(
                        engine=engine,
                        model=model,
                        task_name=task_name,
                        run_root=run_root,
                        timeout_seconds=1800,
                    )
                )
    finally:
        cleanup = managed.stop()
    return {
        "engine": engine.name,
        "model": model.name,
        "command": command,
        "health": health,
        "api_results": api_results,
        "omp_results": omp_results,
        "cleanup": cleanup,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-filter", type=str)
    args = parser.parse_args(argv)
    config = load_benchmark_config(args.config)
    run_id = build_run_id()
    run_root = config.report_root / "raw" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    pair_results = []
    api_results = []
    omp_results = []
    for pair in filter_pairs(config.engine_model_pairs(), args.model_filter):
        result = run_pair(config, pair, run_root)
        pair_results.append(result)
        api_results.extend(result["api_results"])
        omp_results.extend(result["omp_results"])
        (run_root / f"{pair.engine.name}-{pair.model.name}.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    write_summary(
        config.report_root,
        {
            "run_id": run_id,
            "environment": benchmark_environment(),
            "pairs": pair_results,
            "api_results": api_results,
            "omp_results": omp_results,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Task 9 hardening update: the orchestrator implementation should treat a healthy `/v1/models` response as insufficient if the newly started engine or proxy process has already exited. Record structured `startup` or `proxy_startup` failures with return code, log path, and command, then skip downstream probes/tasks for that pair. OMP tasks should run through the tracing proxy, not directly against the engine. Cleanup errors should be added as structured `cleanup` failures and make the pair fail. `main()` should still write raw pair results and the summary report, but return non-zero when any pair result has `ok == False`.

- [ ] **Step 4: Run orchestrator tests**

Run:

```bash
mise run test -- tests/test_run_bench.py
```

Expected: PASS.

- [ ] **Step 5: Run the full unit suite**

Run:

```bash
mise run test
```

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```bash
git add benchmarks/run_bench.py tests/test_run_bench.py
git commit -m "feat: orchestrate local llm benchmarks"
```

## Task 10: Engine Installation And First 4B Benchmark Run

**Files:**
- Modify: `docs/superpowers/plans/2026-05-03-local-llm-benchmark-harness.md` only through checklist updates during execution.
- Generated: `.venvs/`, `.cache/`, `models/`, `reports/`, `backups/`

- [x] **Step 1: Install Python engine venvs through mise**

Run:

```bash
mise run install-engines
```

Expected: `.venvs/vllm-mlx/bin/vllm-mlx` and `.venvs/rapid-mlx/bin/rapid-mlx` exist.

- [x] **Step 2: Verify llama.cpp server is available**

Run:

```bash
llama-server --version
```

Expected: prints llama.cpp version and Metal backend information.

- [x] **Step 3: Download GGUF model files into repo-local paths**

Run:

```bash
mkdir -p models/gguf/unsloth--Qwen3.5-4B-GGUF models/gguf/unsloth--Qwen3.5-9B-GGUF
curl -L --fail --output models/gguf/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_1.gguf https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_1.gguf
curl -L --fail --output models/gguf/unsloth--Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_0.gguf https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_0.gguf
```

Expected: both GGUF files exist under `models/gguf`.

- [x] **Step 4: Run 4B benchmark matrix**

Run:

```bash
mise run bench-fast
```

Expected: report files appear under `reports/benchmarks/summary/`, and every installable engine records either successful results or a clear failure.

- [x] **Step 5: Inspect the Markdown report**

Run:

```bash
ls -t reports/benchmarks/summary/*.md | head -1
```

Open the newest file and confirm it includes direct API results, OMP task results, tool metrics, and Snake game validator output.

- [x] **Step 6: Commit code only**

Run:

```bash
git status --short
git add mise.toml pyproject.toml .gitignore configs benchmarks tests docs/superpowers/plans/2026-05-03-local-llm-benchmark-harness.md
git commit -m "feat: run first local llm benchmark"
```

Expected: source files and config changes commit; generated model/cache/report directories stay untracked.

Task 10 execution note: `local-llm-20260503-132127` is the first usable 4B matrix. All three engines passed direct OpenAI-compatible probes. `vllm-mlx` passed all six OMP tasks, including the Snake game validator, with tool counts `[1, 1, 3, 5, 10, 20]`. `rapid-mlx` and `llama.cpp` passed direct probes but produced zero OMP tool executions and failed all OMP task validators. The run report is generated at `reports/benchmarks/summary/local-llm-20260503-132127.md`.

## Task 11: Full 4B/9B Benchmark And Recommendation

**Files:**
- Generated: `reports/benchmarks/summary/<run-id>.json`
- Generated: `reports/benchmarks/summary/<run-id>.md`

- [x] **Step 1: Run full matrix**

Run:

```bash
mise run bench
```

Expected: all six engine/model pairs attempt direct API and OMP runs sequentially.

- [x] **Step 2: Summarize the newest report**

Run:

```bash
ls -t reports/benchmarks/summary/*.md | head -1
```

Expected: command prints the newest Markdown report path.

- [x] **Step 3: Check OMP config backup and diff**

Run:

```bash
ls -t backups/omp/config.yml.*.bak | head -1
ls -t reports/benchmarks/omp-config-diff.*.patch | head -1
```

Expected: both commands print at least one file path.

- [x] **Step 4: Write recommendation summary in final response**

Use the newest Markdown report to identify:

```text
best_direct_api_engine=<engine-name>
best_omp_success_engine=<engine-name>
best_tool_call_shape_engine=<engine-name>
recommended_qwen3.6_27b_engine=<engine-name>
```

Expected: final response names the winning engine for the next Qwen3.6-27B trial and links to the report file.

Task 11 execution note: `local-llm-20260503-140300` is the clean full 4B/9B matrix after isolating runtime prefix caches per engine/model under `.cache/engines/<engine-model>/...`. All six engine/model pairs passed the direct OpenAI-compatible probes. `vllm-mlx` was the only engine that produced OMP tool executions and passed the five smaller OMP tasks for both 4B and 9B, but both vllm Snake runs failed validator signals. `rapid-mlx` and `llama.cpp` passed direct probes but produced zero OMP tool executions and failed all OMP task validators. Recommendation for the next Qwen3.6-27B trial: `vllm-mlx`, with Snake/task reliability treated as the next tuning problem rather than an engine-selection win condition. Report: `reports/benchmarks/summary/local-llm-20260503-140300.md`.

## Self-Review Checklist

- Spec coverage: The plan covers isolated installs, repo-local caches, vllm-mlx, rapid-mlx, llama.cpp, direct API probes, OMP runs, tool-call tracking, Snake game validation, reporting, OMP config backup/diff, and benchmark execution.
- Marker scan: No incomplete implementation steps remain.
- Type consistency: `EngineConfig`, `ModelConfig`, `EngineModelPair`, `RequestDefaults`, and task result dictionaries use the same field names across config, runner, report, and tests.
