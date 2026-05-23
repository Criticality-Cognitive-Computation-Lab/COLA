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
    "generate_lorenz_sequences",
    "parse_gain_grid",
    "resolve_gain_init_mode",
    "run_regression_task",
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
