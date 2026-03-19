"""CNN classification task entrypoint for sequence utils."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from common.conv_core import (  # noqa: E402
    load_cifar10_images,
    load_dvs_cifar10_images,
    load_dvs_gesture_images,
    load_fashion_mnist_images,
    load_mnist_images,
    load_permuted_mnist_images,
    run_classification_task,
)

__all__ = [
    "load_cifar10_images",
    "load_dvs_cifar10_images",
    "load_dvs_gesture_images",
    "load_fashion_mnist_images",
    "load_mnist_images",
    "load_permuted_mnist_images",
    "run_classification_task",
]
