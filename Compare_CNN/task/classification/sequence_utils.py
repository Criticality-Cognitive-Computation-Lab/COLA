from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compare.shims import import_from_task_common, reexport  # noqa: E402

_EXPORTS = [
    "add_operational_mode_args",
    "load_cifar10_images",
    "load_dvs_cifar10_images",
    "load_dvs_gesture_images",
    "load_fashion_mnist_images",
    "load_mnist_images",
    "load_permuted_mnist_images",
    "parse_gain_grid",
    "resolve_data_root",
    "run_classification_task",
]

reexport(
    globals(),
    import_from_task_common(
        file=__file__,
        family="Compare_CNN",
        module="conv_core",
        names=_EXPORTS,
    ),
)
