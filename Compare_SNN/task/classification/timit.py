# TASK_SPEC: timit_snn_cola_v1
"""SNN classification task entrypoint for timit."""

import argparse

import numpy as np

from sequence_utils import load_timit_processed, run_timit_task


def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="timit")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--feature-type", type=str, choices=["mfcc", "fbank", "htk"], default="htk")
    parser.add_argument("--input-size", type=int, default=39)
    parser.add_argument("--architecture", type=str, choices=["auto", "ssnu", "snu", "lstm"], default="auto")
    parser.add_argument("--hidden-layers", type=str, default="200")
    parser.add_argument("--hidden", type=int, default=200)
    parser.add_argument("--unit-type", type=str, choices=["snu", "ssnu"], default="snu")
    parser.add_argument("--recurrent", dest="recurrent", action="store_true")
    parser.add_argument("--no-recurrent", dest="recurrent", action="store_false")
    parser.set_defaults(recurrent=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--scan-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-3)
    parser.add_argument("--rms-decay", type=float, default=0.95)
    parser.add_argument("--rms-eps", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--dev-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--scan-limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--no-bptt", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--plot-path", type=str, default=None)
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2], dtype=np.float32)
    if args.gains:
        gains = np.array([float(x) for x in args.gains.split(",") if x.strip()], dtype=np.float32)
        if gains.size == 0:
            gains = gains_default
    else:
        gains = gains_default

    print("[init] Loading processed TIMIT data...", flush=True)
    timit_data = load_timit_processed(
        dataset_dir=args.dataset_dir,
        feature_type=args.feature_type,
        input_dim=args.input_size,
        train_limit=args.train_limit,
        dev_limit=args.dev_limit,
        test_limit=args.test_limit,
    )
    print(
        "[init] Loaded: train={} dev={} test={} | feature={} input_dim={}".format(
            len(timit_data["train_features"]),
            len(timit_data["dev_features"]),
            len(timit_data["test_features"]),
            args.feature_type,
            int(timit_data["input_size"]),
        ),
        flush=True,
    )

    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "recognition",
        "task_name": "TIMIT Framewise Recognition (SNN, OSTL-aligned config)",
        "train_features": timit_data["train_features"],
        "train_labels": timit_data["train_labels"],
        "dev_features": timit_data["dev_features"],
        "dev_labels": timit_data["dev_labels"],
        "test_features": timit_data["test_features"],
        "test_labels": timit_data["test_labels"],
        "input_size": int(timit_data["input_size"]),
        "output_size": int(timit_data["output_size"]),
    }

    print("STAGE 1: Scan critical gains (0.8-1.2, 8 points incl. 1.0) on TIMIT...", flush=True)
    if args.architecture == "lstm":
        print("STAGE 2: Train BPTT-LSTM with paper-aligned setup...", flush=True)
    else:
        print("STAGE 2: Train CoLA-SNN vs BPTT-SNN with paper-aligned setup...", flush=True)
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_timit_task(task_data, args, gains)


if __name__ == "__main__":
    main()


