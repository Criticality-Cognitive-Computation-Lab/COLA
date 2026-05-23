# TASK_SPEC: row_cifar10_v1
"""RNN classification task entrypoint for row cifar10."""

# [Module Guide]
# - Imports And Dependencies: line 15
# - Runtime Setup And Shared Configuration: line 22
# - Functions And Task Logic: line 43
# - Command-Line Entry Point: line 115
# - Function `main`: line 45
# - __main__ guard: line 117
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
import argparse

import numpy as np

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
try:
    from .sequence_utils import (
        add_next4_export_args,
        add_plot_output_args,
        load_row_cifar10_sequences,
        parse_gain_grid,
        run_classification_task,
    )
except ImportError:
    from sequence_utils import (
        add_next4_export_args,
        add_plot_output_args,
        load_row_cifar10_sequences,
        parse_gain_grid,
        run_classification_task,
    )


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="row_cifar10")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--recurrent-cell", type=str, choices=["tanh", "lstm"], default="tanh")
    parser.add_argument("--lstm-cola-variant", type=str, choices=["gate_local", "state_credit", "block_state"], default="gate_local")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument(
        "--gain-init",
        type=str,
        choices=["scan", "unit_lyap", "two_point_logfit", "lyap_scan"],
        default="scan",
    )
    parser.add_argument("--gain-target-lyap", type=float, default=0.0)
    parser.add_argument("--gain-refine-steps", type=int, default=0)
    parser.add_argument("--time-weighting", type=str, choices=["none", "final", "late"], default="none")
    parser.add_argument("--step-labels", type=str, choices=["final", "fptt"], default="final")
    parser.add_argument("--tbptt-short", type=int, default=1)
    parser.add_argument("--tbptt-long", type=int, default=None)
    parser.add_argument("--no-eprop", action="store_true")
    parser.add_argument("--runtime-opt", type=str, choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--no-plot", action="store_true")
    add_plot_output_args(parser)
    add_next4_export_args(parser)
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.linspace(0.2, 2.2, 12, endpoint=False)
    gains = parse_gain_grid(args.gains, gains_default)

    train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels = (
        load_row_cifar10_sequences(
            train_limit=args.train_limit,
            test_limit=args.test_limit,
        )
    )
    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "classification",
        "task_name": "Row-Sequential CIFAR-10",
        "train_inputs": train_inputs,
        "train_targets": train_targets,
        "train_labels": train_labels,
        "test_inputs": test_inputs,
        "test_targets": test_targets,
        "test_labels": test_labels,
        "input_size": train_inputs.shape[1],
        "output_size": train_targets.shape[1],
        "time_weighting": args.time_weighting,
    }

    print("STAGE 1: Scanning gains for Row-Sequential CIFAR-10...")
    print("STAGE 2: COLA vs BPTT/E-Prop/FPTT on Row-Sequential CIFAR-10...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_classification_task(task_data, args, gains)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()

