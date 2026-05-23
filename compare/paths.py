"""Path helpers shared by the comparison suites."""

from __future__ import annotations

import sys
from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    """Return the repository root by walking upward from `start`."""

    current = Path.cwd() if start is None else Path(start).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "cola").is_dir() and any(candidate.glob("Compare_*")):
            return candidate
    raise RuntimeError(f"Could not locate COLA project root from {current}")


def project_path(*parts: str, start: str | Path | None = None) -> Path:
    """Build an absolute path under the project root."""

    return find_project_root(start).joinpath(*parts)


def ensure_path(path: str | Path, *, prepend: bool = True) -> Path:
    """Ensure `path` is present in `sys.path` and return it as a resolved Path."""

    resolved = Path(path).resolve()
    text = str(resolved)
    if text in sys.path:
        if prepend and sys.path[0] != text:
            sys.path.remove(text)
            sys.path.insert(0, text)
    elif prepend:
        sys.path.insert(0, text)
    else:
        sys.path.append(text)
    return resolved


def ensure_project_root(start: str | Path | None = None) -> Path:
    """Ensure the project root is importable."""

    root = find_project_root(start)
    ensure_path(root)
    return root


def compare_task_root(family: str, *, start: str | Path | None = None) -> Path:
    """Return `Compare_<family>/task` for a comparison family."""

    family = str(family).strip()
    if not family.startswith("Compare_"):
        family = f"Compare_{family}"
    return project_path(family, "task", start=start)
