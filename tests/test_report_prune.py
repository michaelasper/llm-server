from pathlib import Path

from benchmarks.report_prune import apply_prune_plan, collect_prune_plan


def test_collect_prune_plan_keeps_newest_raw_runs_and_matching_outputs(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    old_raw = report_root / "raw" / "old-run"
    new_raw = report_root / "raw" / "new-run"
    old_raw.mkdir(parents=True)
    new_raw.mkdir(parents=True)
    (old_raw / "analytics.jsonl").write_text("{}\n")
    (new_raw / "analytics.jsonl").write_text("{}\n")
    (report_root / "analysis").mkdir()
    (report_root / "analysis" / "old-run.analysis.json").write_text("{}\n")
    (report_root / "analysis" / "old-run.prompt.md").write_text("old\n")
    (report_root / "analysis" / "new-run.analysis.json").write_text("{}\n")
    (report_root / "analysis" / "orphan.prompt.md").write_text("orphan\n")
    research_context = report_root / "analysis" / "research-agent-context.md"
    research_context.write_text("keep\n")
    (report_root / "summary").mkdir()
    (report_root / "summary" / "old-run.json").write_text("{}\n")
    (report_root / "summary" / "new-run.json").write_text("{}\n")

    plan = collect_prune_plan(report_root, keep=1)

    assert [path.name for path in plan.raw_dirs] == ["old-run"]
    assert sorted(path.name for path in plan.analysis_files) == [
        "old-run.analysis.json",
        "old-run.prompt.md",
        "orphan.prompt.md",
    ]
    assert [path.name for path in plan.summary_files] == ["old-run.json"]
    assert new_raw not in plan.all_paths()
    assert research_context not in plan.all_paths()


def test_apply_prune_plan_removes_only_planned_paths(tmp_path: Path):
    report_root = tmp_path / "benchmarks"
    old_raw = report_root / "raw" / "old-run"
    new_raw = report_root / "raw" / "new-run"
    old_raw.mkdir(parents=True)
    new_raw.mkdir(parents=True)
    (old_raw / "analytics.jsonl").write_text("{}\n")
    (new_raw / "analytics.jsonl").write_text("{}\n")
    (report_root / "analysis").mkdir()
    old_prompt = report_root / "analysis" / "old-run.prompt.md"
    new_prompt = report_root / "analysis" / "new-run.prompt.md"
    old_prompt.write_text("old\n")
    new_prompt.write_text("new\n")

    plan = collect_prune_plan(report_root, keep=1)
    removed = apply_prune_plan(plan)

    assert old_raw in removed
    assert old_prompt in removed
    assert not old_raw.exists()
    assert not old_prompt.exists()
    assert new_raw.exists()
    assert new_prompt.exists()
