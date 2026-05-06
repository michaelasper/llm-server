from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable


def clean_engine_caches(project_root: Path | None = None, *, preserve_paths: Iterable[Path] = ()) -> dict[str, object]:
    """Remove generated per-engine runtime caches without touching model weights."""
    root = _engine_cache_root(project_root)
    preserved = _validated_preserve_paths(root, preserve_paths)
    root.mkdir(parents=True, exist_ok=True)

    removed: list[str] = []
    for child in sorted(root.iterdir(), key=lambda path: str(path)):
        child_preserved = [path for path in preserved if _same_or_inside(path, child)]
        if child_preserved:
            removed.extend(_clean_inside(child, child_preserved))
            continue
        _remove_path(child)
        removed.append(str(child))

    return {
        "ok": True,
        "path": str(root),
        "removed_count": len(removed),
        "removed": removed,
        "preserved": [str(path) for path in preserved if path.exists()],
    }


def project_root_from_environment() -> Path:
    import os

    return Path(os.environ.get("PROJECT_ROOT") or Path.cwd())


def _engine_cache_root(project_root: Path | None) -> Path:
    project = (project_root or project_root_from_environment()).resolve()
    root = (project / ".cache" / "engines").resolve()
    if root.name != "engines" or root.parent.name != ".cache" or not _same_or_inside(root, project):
        raise ValueError(f"refusing to clean unsafe engine cache path: {root}")
    return root


def _validated_preserve_paths(root: Path, paths: Iterable[Path]) -> list[Path]:
    preserved: list[Path] = []
    for path in paths:
        resolved = path.expanduser()
        if not resolved.is_absolute():
            resolved = root.parent.parent / resolved
        resolved = resolved.resolve()
        if not _same_or_inside(resolved, root):
            raise ValueError(f"preserve path outside engine cache: {resolved}")
        preserved.append(resolved)
    return _dedupe_paths(preserved)


def _clean_inside(path: Path, preserved: list[Path]) -> list[str]:
    if path.is_symlink() or path.is_file():
        return []
    removed: list[str] = []
    for child in sorted(path.iterdir(), key=lambda item: str(item)):
        child_preserved = [preserve_path for preserve_path in preserved if _same_or_inside(preserve_path, child)]
        if child_preserved:
            removed.extend(_clean_inside(child, child_preserved))
            continue
        _remove_path(child)
        removed.append(str(child))
    return removed


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _same_or_inside(path: Path, parent: Path) -> bool:
    path = path.resolve()
    parent = parent.resolve()
    return path == parent or path.is_relative_to(parent)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        result.append(path)
    return result
