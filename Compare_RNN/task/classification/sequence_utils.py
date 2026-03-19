"""RNN classification task entrypoint for sequence utils."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from common.sequence_core import (  # noqa: E402
    build_repeated_targets,
    load_dvs_cifar10_sequences,
    load_mnist_images,
    load_permuted_mnist_sequences,
    load_row_cifar10_sequences,
    load_sequential_cifar10_sequences,
    load_shd_sequences,
    load_uci_har_sequences,
    load_uci_har_subject_ids,
    run_classification_task,
)

__all__ = [
    "build_repeated_targets",
    "load_dvs_cifar10_sequences",
    "load_mnist_images",
    "load_permuted_mnist_sequences",
    "load_row_cifar10_sequences",
    "load_sequential_cifar10_sequences",
    "load_shd_sequences",
    "load_uci_har_sequences",
    "load_uci_har_subject_ids",
    "run_classification_task",
]
