# TASK_SPEC: dvs_gesture_cnn_compare_v1
"""CNN classification task entrypoint for dvs gesture."""

# [Module Guide]
# - Imports And Dependencies: line 14
# - Functions And Task Logic: line 26
# - Command-Line Entry Point: line 135
# - Function `main`: line 28
# - __main__ guard: line 137
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
import argparse
import os
import sys

import numpy as np

if __package__:
    from .sequence_utils import (
        add_operational_mode_args,
        load_dvs_gesture_images,
        resolve_data_root,
        parse_gain_grid,
        run_classification_task,
    )
else:
    from sequence_utils import (
        add_operational_mode_args,
        load_dvs_gesture_images,
        resolve_data_root,
        parse_gain_grid,
        run_classification_task,
    )


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="dvs_gesture")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--enc-channels", type=str, default="32,64")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--gesture-npz", type=str, default=None)
    parser.add_argument("--gesture-root", type=str, default=None)
    parser.add_argument("--gesture-time-bins", type=int, default=20)
    parser.add_argument(
        "--gesture-spatial-downsample",
        type=int,
        default=1,
        help="Spatial downsample factor for frames (e.g. 4 -> 32x32). Helps reduce RAM usage.",
    )
    parser.add_argument("--gesture-no-polarity", action="store_true")
    parser.add_argument(
        "--gesture-rebuild",
        action="store_true",
        help="Delete cached DVS-Gesture npz before running (forces re-download/processing).",
    )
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
    gains_default = np.linspace(0.05, 2.3, 12, endpoint=False)
    gains = parse_gain_grid(args.gains, gains_default)

    if args.gesture_rebuild:
        default_root = args.gesture_root or str(
            resolve_data_root("dvs_gesture", ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture"])
        )
        cached = args.gesture_npz or os.path.join(default_root, "dvs_gesture.npz")
        if os.path.exists(cached):
            print(f"[DVS] Removing cached npz: {cached}")
            os.remove(cached)

    try:
        train_images, train_labels, test_images, test_labels = load_dvs_gesture_images(
            npz_path=args.gesture_npz,
            train_limit=args.train_limit,
            test_limit=args.test_limit,
            root=args.gesture_root,
            time_bins=args.gesture_time_bins,
            spatial_downsample=args.gesture_spatial_downsample,
            use_polarity=not args.gesture_no_polarity,
        )
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

    max_train = int(np.max(train_labels)) if train_labels.size else -1
    max_test = int(np.max(test_labels)) if test_labels.size else -1
    output_size = max(max_train, max_test) + 1

    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "classification",
        "task_name": "DVS-Gesture (Static Frames)",
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
        "input_channels": train_images.shape[1],
        "output_size": output_size,
        "time_weighting": args.time_weighting,
    }

    print("STAGE 1: Scanning gains for DVS-Gesture (Static Frames)...")
    print("STAGE 2: COLA vs BPTT/RFLO/FPTT/TBPTT on DVS-Gesture (Static Frames)...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_classification_task(task_data, args, gains)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()

