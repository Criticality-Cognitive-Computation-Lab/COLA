"""RNN regression task entrypoint for sequence utils."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from common.sequence_core import (  # noqa: E402
    generate_lorenz_sequences,
    run_regression_task,
)

__all__ = [
    "generate_lorenz_sequences",
    "run_regression_task",
]
