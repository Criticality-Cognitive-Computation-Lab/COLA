"""Sequence preprocessing helpers shared by SNN classification tasks."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from common.snn_core import (  # noqa: E402
    load_mnist_images,
    load_timit_processed,
    run_classification_task,
    run_timit_task,
)

__all__ = [
    "load_mnist_images",
    "load_timit_processed",
    "run_classification_task",
    "run_timit_task",
]
