from __future__ import annotations


class BenchmarkError(Exception):
    """Base for all benchmark framework exceptions."""
    pass


class ConfigurationError(BenchmarkError, ValueError):
    """Invalid config, CLI args, or input validation."""
    pass


class OperationalError(BenchmarkError, RuntimeError):
    """Infrastructure failures: port conflicts, health checks, process lifecycle."""
    pass


class ProbeError(BenchmarkError):
    """Errors during LLM probe execution."""

    def __init__(self, message: str, *, probe_name: str | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.probe_name = probe_name
        self.status_code = status_code


class ProbeConnectionError(ProbeError):
    """Network/connection failure during probe."""
    pass


class ProbeTimeoutError(ProbeError):
    """Probe exceeded its timeout."""
    pass


class ProbeProtocolError(ProbeError):
    """Unexpected response format or protocol violation."""
    pass


class TaskExecutionError(BenchmarkError):
    """Errors during benchmark task execution."""

    def __init__(self, message: str, *, phase: str | None = None, task_name: str | None = None) -> None:
        super().__init__(message)
        self.phase = phase
        self.task_name = task_name


class WorkspaceFixtureError(BenchmarkError, RuntimeError):
    """OMP workspace fixture setup failed."""
    pass


class ToolLoopError(BenchmarkError, RuntimeError):
    """OMP tool call loop is repeating failures."""

    def __init__(self, message: str, *, tool_loop: dict | None = None) -> None:
        super().__init__(message)
        self.tool_loop = tool_loop or {}
