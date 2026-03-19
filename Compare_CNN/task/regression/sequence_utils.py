"""CNN regression task entrypoint for sequence utils."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK_DIR.parents[1]
RNN_TASK_DIR = REPO_ROOT / "Compare_RNN" / "task"
if str(RNN_TASK_DIR) not in sys.path:
    sys.path.insert(0, str(RNN_TASK_DIR))

from common.sequence_core import run_regression_task  # noqa: E402

__all__ = ["run_regression_task"]
