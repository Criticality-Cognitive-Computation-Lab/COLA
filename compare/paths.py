"""Path helpers shared by the comparison suites."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path


DATA_ROOT_ENV_KEYS = ("COLA_DATA_ROOT", "AUTODL_DATA_ROOT", "DATA_ROOT")


def _normalize_data_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def matches_data_alias(name: str, aliases: Iterable[str]) -> bool:
    """Match a dataset alias within the normalized path name."""
    normalized_name = _normalize_data_name(name)
    for alias in aliases:
        normalized_alias = _normalize_data_name(alias)
        if normalized_alias and normalized_alias in normalized_name:
            return True
    return False


def candidate_data_roots(project_root: Path) -> list[Path]:
    """Return dataset search roots in priority order with duplicate paths removed."""
    candidates = []
    for env_name in DATA_ROOT_ENV_KEYS:
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    candidates.extend([Path("/autodl-tmp/data"), project_root / "data", Path.cwd() / "data"])

    unique = []
    seen: set[str] = set()
    for path in candidates:
        try:
            key = str(path.resolve(strict=False))
        except Exception:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def resolve_data_root(default_subdir: str, aliases: Iterable[str], *, project_root: Path) -> Path:
    """Return the first matching dataset location or the project-local fallback."""
    aliases = tuple(aliases)
    for base in candidate_data_roots(project_root):
        if base.exists() and base.is_dir() and matches_data_alias(base.name, aliases):
            return base
        direct = base / default_subdir
        if direct.exists():
            return direct
        if not base.exists() or not base.is_dir():
            continue
        for child in base.iterdir():
            if matches_data_alias(child.name, aliases):
                return child if child.is_dir() else base
    return project_root / "data" / default_subdir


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
