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


def test_render_markdown_report_contains_profile_rankings_when_scores_exist():
    markdown = render_markdown_report(
        {
            "run_id": "run-1",
            "profile_scores": [
                {
                    "profile": "baseline-hermes",
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "score": {"total": 0.75, "buckets": {"reliability": 1.0, "tool_behavior": 0.5}},
                }
            ],
            "api_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "probe": {"name": "chat", "ok": True},
                }
            ],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "profile": "baseline-hermes",
                    "task": "read_value",
                    "ok": True,
                }
            ],
        }
    )

    assert "## Experiment Profile Rankings" in markdown
    assert "| Rank | Profile | Engine | Model | Score | Reliability | Tool Behavior | Speed | Resource Behavior | OK | Promotable |" in markdown
    assert "| Engine | Model | Profile | Probe | Result | Shape | Status | Tokens | tok/s | TTFT | Error |" in markdown
    assert "| Engine | Model | Profile | Task | Result | Tools | Tool Count | Validation | Seconds | Snake Result |" in markdown
    assert "baseline-hermes" in markdown


def test_profile_rankings_prioritize_ok_profiles_before_higher_scored_failures():
    markdown = render_markdown_report(
        {
            "run_id": "run-1",
            "profile_scores": [
                {
                    "profile": "failed-fast",
                    "engine": "vllm-mlx",
                    "model": "qwen3.6-27b-mlx-4bit",
                    "ok": False,
                    "score": {"total": 0.99, "buckets": {"reliability": 0.9}},
                },
                {
                    "profile": "passes-gate",
                    "engine": "vllm-mlx",
                    "model": "qwen3.6-27b-mlx-4bit",
                    "ok": True,
                    "score": {"total": 0.81, "buckets": {"reliability": 1.0}},
                },
            ],
            "api_results": [],
            "omp_results": [],
        }
    )

    assert markdown.index("| 1 | passes-gate |") < markdown.index("| 2 | failed-fast |")


def test_write_summary_creates_json_and_markdown(tmp_path: Path):
    paths = write_summary(tmp_path, {"run_id": "run-1", "api_results": [], "omp_results": []})

    assert Path(paths["json"]).is_file()
    assert Path(paths["markdown"]).is_file()


def test_snake_missing_files_are_escaped_in_markdown_cell():
    markdown = render_markdown_report(
        {
            "run_id": "run-1",
            "api_results": [],
            "omp_results": [
                {
                    "engine": "rapid-mlx",
                    "model": "qwen3.5-4b",
                    "task": "snake_game",
                    "ok": False,
                    "validation": {"ok": False, "missing_files": ["bad|name.js", "line\r\nbreak.css"]},
                }
            ],
        }
    )

    assert "FAIL missing bad\\|name.js, line break.css" in markdown
    assert "bad|name.js" not in markdown
    assert "line\r" not in markdown
    assert "line\nbreak.css" not in markdown
