"""Helpers for legacy task shim modules."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .paths import ensure_path, ensure_project_root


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

    root = ensure_project_root(file)
    task_root = root / family / "task"
    ensure_path(task_root)
    _purge_conflicting_common_package(task_root)
    imported = __import__(f"common.{module}", fromlist=list(names))
    return {name: getattr(imported, name) for name in names}


def reexport(target_globals: dict[str, Any], values: dict[str, Any]) -> None:
    target_globals.update(values)
    target_globals["__all__"] = list(values)


def _purge_conflicting_common_package(task_root: Path) -> None:
    common_module = sys.modules.get("common")
    module_file = getattr(common_module, "__file__", None)
    if module_file is None:
        if common_module is not None:
            for name in list(sys.modules):
                if name == "common" or name.startswith("common."):
                    del sys.modules[name]
        return
    try:
        Path(module_file).resolve().relative_to((task_root / "common").resolve())
        return
    except ValueError:
        pass
    for name in list(sys.modules):
        if name == "common" or name.startswith("common."):
            del sys.modules[name]
