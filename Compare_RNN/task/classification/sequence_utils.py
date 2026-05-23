from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compare.shims import import_from_task_common, reexport  # noqa: E402

_EXPORTS = [
    "add_next4_export_args",
    "add_plot_output_args",
    "build_repeated_targets",
    "load_dvs_cifar10_sequences",
    "load_mnist_images",
    "load_permuted_mnist_sequences",
    "load_row_cifar10_sequences",
    "load_sequential_cifar10_sequences",
    "load_shd_sequences",
    "load_uci_har_sequences",
    "load_uci_har_subject_ids",
    "parse_gain_grid",
    "resolve_data_root",
    "run_classification_task",
]

reexport(
    globals(),
    import_from_task_common(
        file=__file__,
        family="Compare_RNN",
        module="sequence_core",
        names=_EXPORTS,
    ),
)
