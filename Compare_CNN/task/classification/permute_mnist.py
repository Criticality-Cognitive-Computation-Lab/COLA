# TASK_SPEC: permute_mnist_cnn_compare_v1
"""CNN classification task entrypoint for permute mnist."""

# [Module Guide]
# - Imports And Dependencies: line 14
# - Functions And Task Logic: line 24
# - Command-Line Entry Point: line 98
# - Function `main`: line 26
# - __main__ guard: line 100
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
import argparse

import numpy as np

if __package__:
    from .sequence_utils import (
        add_operational_mode_args,
        load_permuted_mnist_images,
        parse_gain_grid,
        run_classification_task,
    )
else:
    from sequence_utils import (
        add_operational_mode_args,
        load_permuted_mnist_images,
        parse_gain_grid,
        run_classification_task,
    )


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="permute_mnist")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--enc-channels", type=str, default="16,32")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--permute-seed", type=int, default=1234)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--gain-init", type=str, choices=["scan", "unit_lyap", "two_point_logfit"], default="scan")
    parser.add_argument("--gain-target-lyap", type=float, default=0.0)
    parser.add_argument("--time-weighting", type=str, choices=["none", "final", "late"], default="none")
    parser.add_argument("--step-labels", type=str, choices=["final", "fptt"], default="final")
    parser.add_argument("--train-encoder", dest="train_encoder", action="store_true")
    parser.add_argument("--freeze-encoder", dest="train_encoder", action="store_false")
    parser.add_argument("--tbptt-short", type=int, default=1)
    parser.add_argument("--tbptt-long", type=int, default=None)
    parser.add_argument("--runtime-opt", type=str, choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-rflo", action="store_true")
    parser.add_argument("--plot-path", type=str, default=None)
    add_operational_mode_args(parser)
    parser.set_defaults(train_encoder=True)
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.linspace(0.5, 1.8, 12)
    gains = parse_gain_grid(args.gains, gains_default)

    train_images, train_labels, test_images, test_labels = load_permuted_mnist_images(
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        permute_seed=args.permute_seed,
    )

    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "classification",
        "task_name": "Permuted MNIST (Static Image)",
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
        "input_channels": train_images.shape[1],
        "output_size": 10,
        "time_weighting": args.time_weighting,
    }

    print("STAGE 1: Scanning gains for Permuted MNIST (Static Image)...")
    print("STAGE 2: COLA vs BPTT/RFLO/FPTT/TBPTT on Permuted MNIST (Static Image)...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_classification_task(task_data, args, gains)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()

