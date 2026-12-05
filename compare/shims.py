"""Helpers for legacy task shim modules."""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

from .paths import ensure_project_root


def import_from_task_common(
    *,
    file: str | Path,
    family: str,
    module: str,
    names: Iterable[str],
) -> dict[str, Any]:
    """Import selected names from `Compare_<family>/task/common/<module>.py`.

    This keeps old task-local `sequence_utils.py` shims small while preserving
    their public exports and direct script execution behavior.
    """

    ensure_project_root(file)
    imported = import_module(f"{family}.task.common.{module}")
    return {name: getattr(imported, name) for name in names}


def reexport(target_globals: dict[str, Any], values: dict[str, Any]) -> None:
    target_globals.update(values)
    target_globals["__all__"] = list(values)
