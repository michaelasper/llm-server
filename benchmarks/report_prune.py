from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from benchmarks.config import DEFAULT_REPORT_ROOT


@dataclass(frozen=True)
class PrunePlan:
    raw_dirs: tuple[Path, ...]
    analysis_files: tuple[Path, ...]
    summary_files: tuple[Path, ...]

    def all_paths(self) -> list[Path]:
        return [*self.raw_dirs, *self.analysis_files, *self.summary_files]


def collect_prune_plan(report_root: Path, *, keep: int) -> PrunePlan:
    keep = max(0, keep)
    raw_root = report_root / "raw"
    raw_runs = sorted(_run_dirs(raw_root), key=_run_sort_key, reverse=True)
    keep_ids = {path.name for path in raw_runs[:keep]}
    prune_raw = tuple(raw_runs[keep:])
    prune_ids = {path.name for path in prune_raw}

    analysis_files = tuple(
        sorted(
            file
            for file in _generated_analysis_files(report_root / "analysis")
            if _analysis_run_id(file) in prune_ids or _analysis_run_id(file) not in keep_ids
        )
    )
    summary_files = tuple(
        sorted(
            file
            for file in (report_root / "summary").glob("*.json")
            if file.is_file() and file.stem in prune_ids
        )
    )
    return PrunePlan(raw_dirs=tuple(prune_raw), analysis_files=analysis_files, summary_files=summary_files)


def apply_prune_plan(plan: PrunePlan) -> list[Path]:
    removed: list[Path] = []
    for path in plan.all_paths():
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune old benchmark raw runs and matching generated outputs.")
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--keep", type=int, default=6, help="Number of newest raw runs to keep.")
    parser.add_argument("--delete", action="store_true", help="Actually remove planned files. Default is dry-run.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    plan = collect_prune_plan(args.report_root, keep=args.keep)
    paths = plan.all_paths()
    action = "Removing" if args.delete else "Would remove"
    print(f"{action} {len(paths)} benchmark paths under {args.report_root}:")
    for path in paths:
        print(path)
    if args.delete:
        removed = apply_prune_plan(plan)
        print(f"Removed {len(removed)} paths.")
    else:
        print("Dry run only. Re-run with --delete to apply.")
    return 0


def _run_dirs(raw_root: Path) -> list[Path]:
    if not raw_root.is_dir():
        return []
    return [path for path in raw_root.iterdir() if path.is_dir() and (path / "analytics.jsonl").is_file()]


def _run_sort_key(path: Path) -> tuple[float, str]:
    return ((path / "analytics.jsonl").stat().st_mtime, path.name)


def _analysis_run_id(path: Path) -> str:
    name = path.name
    for suffix in (".analysis.json", ".prompt.md"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _generated_analysis_files(analysis_root: Path) -> list[Path]:
    if not analysis_root.is_dir():
        return []
    return [
        path
        for pattern in ("*.analysis.json", "*.prompt.md")
        for path in analysis_root.glob(pattern)
        if path.is_file()
    ]


if __name__ == "__main__":
    raise SystemExit(main())
