# TASK_SPEC: pixel_mnist_cnn_compare_v1
"""CNN classification task entrypoint for pixel mnist."""

import argparse

import numpy as np

from sequence_utils import load_mnist_images, run_classification_task


def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="pixel_mnist")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--enc-channels", type=str, default="16,32")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=60000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--time-weighting", type=str, choices=["none", "final", "late"], default="none")
    parser.add_argument("--step-labels", type=str, choices=["final", "fptt"], default="final")
    parser.add_argument("--train-encoder", dest="train_encoder", action="store_true")
    parser.add_argument("--freeze-encoder", dest="train_encoder", action="store_false")
    parser.add_argument("--tbptt-short", type=int, default=1)
    parser.add_argument("--tbptt-long", type=int, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-eprop", action="store_true")
    parser.add_argument("--plot-path", type=str, default=None)
    parser.set_defaults(train_encoder=True)
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.linspace(0.5, 1.6, 8, endpoint=False)
    if args.gains:
        gains = np.array([float(x) for x in args.gains.split(",") if x.strip()], dtype=np.float32)
        if gains.size == 0:
            gains = gains_default
    else:
        gains = gains_default

    train_images, train_labels, test_images, test_labels = load_mnist_images(
        train_limit=args.train_limit,
        test_limit=args.test_limit,
    )

    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "classification",
        "task_name": "MNIST (Static Image, Pixel Alias)",
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
        "input_channels": train_images.shape[1],
        "output_size": 10,
        "time_weighting": args.time_weighting,
    }

    print("STAGE 1: Scanning gains for MNIST (Static Image, Pixel Alias)...")
    print("STAGE 2: Local Rule vs BPTT/E-Prop/FPTT/TBPTT on MNIST (Static Image, Pixel Alias)...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_classification_task(task_data, args, gains)


if __name__ == "__main__":
    main()


