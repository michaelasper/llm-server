from __future__ import annotations

from typing import Any, NotRequired, TypedDict


# ---------------------------------------------------------------------------
# Probe result (openai_probe.ProbeResult.to_dict())
# ---------------------------------------------------------------------------


class ProbeResultDict(TypedDict):
    name: str
    ok: bool
    status_code: int | None
    elapsed_seconds: float
    ttft_seconds: float | None
    output_tokens: int
    tokens_per_second: float | None
    response_shape: str
    error: NotRequired[str | None]
    response_excerpt: NotRequired[str | None]


# ---------------------------------------------------------------------------
# API probe result (run_bench._api_probe_results)
# ---------------------------------------------------------------------------


class ApiProbeResultDict(TypedDict, total=False):
    engine: str
    model: str
    profile: str
    served_model: str
    probe: dict[str, Any]


# ---------------------------------------------------------------------------
# OMP parsed output (omp_runner.parse_omp_json_output)
# ---------------------------------------------------------------------------


class ToolLoopDetection(TypedDict, total=False):
    detected: bool
    repeat_count: int
    threshold: int
    tool_name: str
    arguments_excerpt: str
    error_excerpt: str


class ToolLoopClassifier(TypedDict, total=False):
    detected: bool
    classifier: str
    repeat_count: int
    threshold: int
    tool_name: str
    similarity_threshold: float
    average_similarity: float
    max_similarity: float
    successful_tool_results_in_window: int
    successful_tool_results_after_first_failure: int
    first_failure_index: int
    last_failure_index: int
    arguments_excerpt: str
    error_excerpt: str


class OmpParsedOutput(TypedDict, total=False):
    json_ok: bool
    tool_execution_count: int
    tool_names: list[str]
    final_text: str
    error_message: str
    tool_loop: ToolLoopDetection
    tool_loop_classifier: ToolLoopClassifier
    assistant_turn_count: int
    assistant_total_input_tokens: int
    assistant_total_output_tokens: int
    assistant_cache_read_tokens: int
    assistant_cache_write_tokens: int
    assistant_turn_durations_ms: list[int | float]
    assistant_ttft_ms: list[int | float]


# ---------------------------------------------------------------------------
# OMP task result (omp_runner.run_omp_task / run_omp_task_with_retries)
# ---------------------------------------------------------------------------


class OmpValidationDict(TypedDict, total=False):
    ok: bool
    skipped: bool
    reason: str
    final_text: str
    error: str
    missing_files: list[str]


class OmpRetrySummary(TypedDict, total=False):
    enabled: bool
    attempts_requested: int
    attempts_used: int
    first_success_attempt: int | None
    failed_attempts: int
    total_elapsed_seconds: float
    time_to_success_seconds: float | None
    clean_workspace_per_attempt: bool
    total_tool_execution_count: int


class OmpCompactAttempt(TypedDict, total=False):
    attempt: int
    ok: bool
    elapsed_seconds: float | None
    exit_code: int | None
    workspace: str
    session_dir: str
    tool_execution_count: int
    tool_names: list[str]
    validation: OmpValidationDict
    final_text_excerpt: str
    error: dict[str, str]
    tool_loop: ToolLoopDetection
    tool_loop_classifier: ToolLoopClassifier
    stderr_excerpt: str


class OmpTaskResultDict(TypedDict, total=False):
    engine: str
    model: str
    profile: str
    served_model: str
    task: str
    command: list[str]
    workspace: str
    session_dir: str
    elapsed_seconds: float
    exit_code: int | None
    stdout: str
    stderr: str
    parsed: OmpParsedOutput
    validation: OmpValidationDict
    error: dict[str, str]
    ok: bool
    attempts: list[OmpCompactAttempt]
    retry: OmpRetrySummary


# ---------------------------------------------------------------------------
# HTTP health check (processes.wait_for_http)
# ---------------------------------------------------------------------------


class HealthCheckDict(TypedDict, total=False):
    ok: bool
    url: str
    status_code: int | None
    elapsed_seconds: float
    error: str | None
    response_body: str | None
    stopped: bool


# ---------------------------------------------------------------------------
# Process cleanup (processes.ManagedProcess.stop)
# ---------------------------------------------------------------------------


class ProcessCleanupDict(TypedDict):
    name: str
    returncode: int | None
    forced: bool
    log_path: str


# ---------------------------------------------------------------------------
# Resource metrics (processes.sample_process_resource_metrics)
# ---------------------------------------------------------------------------


class ResourceMetricDict(TypedDict, total=False):
    phase: str
    process: str
    ok: bool
    pid: int
    process_group_id: int
    scope: str
    rss_bytes: int
    rss_mb: float
    system_memory_mb: float
    error: str


# ---------------------------------------------------------------------------
# Pair run failure (run_bench._exception_failure / _exited_process_failure)
# ---------------------------------------------------------------------------


class ErrorDetail(TypedDict):
    type: str
    message: str


class PortInUseDetail(TypedDict):
    error: str
    host: str
    port: int


class PairFailureDict(TypedDict, total=False):
    phase: str
    error: ErrorDetail
    detail: HealthCheckDict | PortInUseDetail
    returncode: int
    log_path: str
    command: list[str]
    failed_probes: list[str]
    failed_tasks: list[str]
    task: str


# ---------------------------------------------------------------------------
# OMP config restore result
# ---------------------------------------------------------------------------


class OmpConfigRestoreDict(TypedDict, total=False):
    ok: bool
    error: ErrorDetail


# ---------------------------------------------------------------------------
# run_bench.run_pair / _pair_result — the main pair-level return type
# ---------------------------------------------------------------------------


class PairResultDict(TypedDict, total=False):
    engine: str
    model: str
    profile: str
    served_model: str
    cache_namespace: str
    command: list[str]
    health: HealthCheckDict
    proxy_health: HealthCheckDict
    api_results: list[ApiProbeResultDict]
    omp_results: list[OmpTaskResultDict]
    failures: list[PairFailureDict]
    cleanup: list[ProcessCleanupDict | dict[str, Any]]
    omp_config: dict[str, str] | None
    omp_config_restore: OmpConfigRestoreDict | None
    resource_metrics: list[ResourceMetricDict]
    ok: bool
    score: ScoreDict


# ---------------------------------------------------------------------------
# Score (experiments.score_profile_result)
# ---------------------------------------------------------------------------


class ScoreBuckets(TypedDict, total=False):
    reliability: float | None
    tool_behavior: float | None
    speed: float | None
    resource_behavior: float | None


class ScoreDict(TypedDict, total=False):
    total: float
    buckets: ScoreBuckets
    weights: dict[str, float]
    unavailable_buckets: list[str]


# ---------------------------------------------------------------------------
# Profile score record (run_experiments score_record)
# ---------------------------------------------------------------------------


class ProfileScoreRecord(TypedDict, total=False):
    profile: str
    bonus_of: str
    engine: str
    model: str
    served_model: str
    score: ScoreDict
    ok: bool


# ---------------------------------------------------------------------------
# Experiment summary (run_experiments write_summary payload)
# ---------------------------------------------------------------------------


class ExperimentSummaryDict(TypedDict, total=False):
    run_id: str
    experiment_mode: str
    environment: dict[str, str]
    pairs: list[PairResultDict]
    api_results: list[ApiProbeResultDict]
    omp_results: list[OmpTaskResultDict]
    profile_scores: list[ProfileScoreRecord]
    analytics_path: str


# ---------------------------------------------------------------------------
# Analysis — analysis.analyze_experiment_run
# ---------------------------------------------------------------------------


class AnalysisTimestamps(TypedDict, total=False):
    first: str | None
    last: str | None


class AnalysisProfileCounts(TypedDict):
    expected: int
    started: int
    completed: int
    scored: int


class RankingEntry(TypedDict, total=False):
    profile: str
    engine: str
    model: str
    served_model: str
    ok: bool | None
    promotable: bool
    total: float | None
    buckets: ScoreBuckets


class AnalysisRankings(TypedDict, total=False):
    overall: list[RankingEntry]
    by_bucket: dict[str, list[RankingEntry]]


class AnalysisTaskPattern(TypedDict, total=False):
    profile: str
    engine: str
    model: str
    task: str
    failure: str


class AnalysisApiFailure(TypedDict, total=False):
    profile: str
    engine: str
    model: str
    probe: str
    failure: str


class AnalysisFailedProfile(TypedDict, total=False):
    profile: str
    engine: str
    model: str
    failures: list[str]


class AnalysisFailurePatterns(TypedDict, total=False):
    failed_tasks: list[AnalysisTaskPattern]
    low_tool_tasks: list[AnalysisTaskPattern]
    tool_loop_tasks: list[AnalysisTaskPattern]
    tool_overuse_tasks: list[AnalysisTaskPattern]
    context_limit_tasks: list[AnalysisTaskPattern]
    api_failures: list[AnalysisApiFailure]
    failed_profiles: list[AnalysisFailedProfile]


class AnalysisProbeSummary(TypedDict, total=False):
    name: str
    ok: bool
    phase: str
    response_shape: str
    status_code: int
    output_tokens: int
    tokens_per_second: float
    ttft_seconds: float
    elapsed_seconds: float
    error_excerpt: str
    response_excerpt: str


class AnalysisTaskRetrySummary(TypedDict, total=False):
    enabled: bool
    attempts_requested: int
    attempts_used: int
    first_success_attempt: int | None
    failed_attempts: int
    total_elapsed_seconds: float
    time_to_success_seconds: float | None
    total_tool_execution_count: int


class AnalysisTaskToolLoopClassifier(TypedDict, total=False):
    classifier: str
    tool_name: str
    repeat_count: int
    threshold: int
    average_similarity: float
    max_similarity: float
    arguments_excerpt: str
    error_excerpt: str


class AnalysisTaskAttempt(TypedDict, total=False):
    attempt: int
    ok: bool
    elapsed_seconds: float
    exit_code: int
    tool_execution_count: int
    validation_ok: bool
    tool_names: list[str]
    final_text_excerpt: str
    error_excerpt: str


class AnalysisTaskSummary(TypedDict, total=False):
    name: str
    ok: bool
    exit_code: int
    elapsed_seconds: float
    validation_ok: bool
    tool_execution_count: int
    tool_loop_classifier: AnalysisTaskToolLoopClassifier
    retry: AnalysisTaskRetrySummary
    attempts: list[AnalysisTaskAttempt]
    assistant_turn_count: int
    assistant_total_input_tokens: int
    assistant_total_output_tokens: int
    assistant_cache_read_tokens: int
    assistant_cache_write_tokens: int
    assistant_turn_duration_ms_p50: float
    assistant_turn_duration_ms_p90: float
    assistant_turn_duration_ms_max: float
    assistant_ttft_ms_p50: float
    assistant_ttft_ms_p90: float
    assistant_ttft_ms_max: float
    tool_names: list[str]
    final_text_excerpt: str
    error_excerpt: str


class AnalysisResourceMetric(TypedDict, total=False):
    phase: str
    process: str
    ok: bool
    pid: int
    process_group_id: int
    rss_bytes: int
    rss_mb: float
    system_memory_mb: float
    scope: str
    error_excerpt: str


class AnalysisProfile(TypedDict, total=False):
    profile: str
    engine: str
    model: str
    served_model: str
    status: str
    ok: bool | None
    score: ScoreDict
    probes_requested: list[str]
    tasks_requested: list[str]
    fail_fast_probes: list[str]
    api_probes: list[AnalysisProbeSummary]
    tasks: list[AnalysisTaskSummary]
    resource_metrics: list[AnalysisResourceMetric]
    failures: list[str]
    promotable: bool


class AnalysisResultDict(TypedDict, total=False):
    schema_version: int
    analysis_version: int
    run_id: str
    mode: str | None
    run_root: str
    analytics_path: str
    status: str
    ok: bool | None
    timestamps: AnalysisTimestamps
    records_by_type: dict[str, int]
    profile_counts: AnalysisProfileCounts
    rankings: AnalysisRankings
    failure_patterns: AnalysisFailurePatterns
    profiles: list[AnalysisProfile]


# ---------------------------------------------------------------------------
# Status — status.build_status
# ---------------------------------------------------------------------------


class ProfilesByState(TypedDict, total=False):
    completed: list[AnalysisProfile]
    running: list[AnalysisProfile]
    observed: list[AnalysisProfile]


class StatusDict(TypedDict, total=False):
    analysis: AnalysisResultDict
    run_root: str
    analytics_path: str
    prompt_path: str
    prompt_fresh: bool
    expected: int
    started: int
    completed: int
    scored: int
    running: int
    pending: int
    failed: int
    profiles: ProfilesByState
