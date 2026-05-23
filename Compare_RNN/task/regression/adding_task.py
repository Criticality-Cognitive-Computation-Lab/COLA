# TASK_SPEC: adding_task_v1
"""RNN regression task entrypoint for adding task."""

# [Module Guide]
# - Imports And Dependencies: line 16
# - Runtime Setup And Shared Configuration: line 23
# - Functions And Task Logic: line 32
# - Command-Line Entry Point: line 130
# - Function `generate_adding_task`: line 34
# - Function `main`: line 56
# - __main__ guard: line 132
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
        parse_gain_grid,
        resolve_gain_init_mode,
        run_regression_task,
    )
except ImportError:
    from sequence_utils import (
        add_next4_export_args,
        add_plot_output_args,
        parse_gain_grid,
        resolve_gain_init_mode,
        run_regression_task,
    )


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def generate_adding_task(
    num_samples: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if seq_len < 2:
        seq_len = 2
    values = rng.random((num_samples, seq_len)).astype(np.float32)
    mask = np.zeros((num_samples, seq_len), dtype=np.float32)
    mid = min(max(1, seq_len // 2), seq_len - 1)
    for i in range(num_samples):
        p1 = int(rng.integers(0, mid))
        p2 = int(rng.integers(mid, seq_len))
        mask[i, p1] = 1.0
        mask[i, p2] = 1.0
    inputs = np.stack([values, mask], axis=1).astype(np.float32)
    weighted = values * mask
    cumulative = np.cumsum(weighted, axis=1, dtype=np.float32)
    targets = cumulative[:, None, :].astype(np.float32)
    return inputs, targets


def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="adding_task")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--recurrent-cell", type=str, choices=["tanh", "lstm"], default="tanh")
    parser.add_argument("--lstm-cola-variant", type=str, choices=["gate_local", "state_credit", "block_state"], default="gate_local")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples", type=int, default=8000)
    parser.add_argument("--test-samples", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--gain-init", type=str, choices=["scan", "unit_lyap", "two_point_logfit", "lyap_scan"], default="scan")
    parser.add_argument("--gain-target-lyap", type=float, default=0.0)
    parser.add_argument("--gain-refine-steps", type=int, default=0)
    parser.add_argument(
        "--time-weighting",
        type=str,
        choices=["none", "final", "late"],
        default="none",
    )
    parser.add_argument("--runtime-opt", type=str, choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-eprop", action="store_true")
    add_plot_output_args(parser)
    add_next4_export_args(parser)
    parser.add_argument("--pred-all-models", action="store_true")
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.linspace(0.3, 1.8, 12, endpoint=False)
    gains = parse_gain_grid(args.gains, gains_default)

    rng = np.random.default_rng(args.seed)
    train_inputs, train_targets = generate_adding_task(
        args.train_samples, args.seq_len, rng
    )
    test_inputs, test_targets = generate_adding_task(
        args.test_samples, args.seq_len, rng
    )

    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "regression",
        "task_name": "Adding Task",
        "train_inputs": train_inputs,
        "train_targets": train_targets,
        "test_inputs": test_inputs,
        "test_targets": test_targets,
        "input_size": train_inputs.shape[1],
        "output_size": train_targets.shape[1],
        "time_weighting": args.time_weighting,
        "prediction_plot": {
            "type": "timeseries",
            "dims": [0],
            "models": None if args.pred_all_models else ["COLA", "BPTT"],
        },
    }

    gain_init_mode = resolve_gain_init_mode(args)
    if gain_init_mode == "scan":
        print("STAGE 1: Scanning gains for Adding Task...")
    elif gain_init_mode == "two_point_logfit":
        print("STAGE 1: Estimating critical gain with two_point_logfit for Adding Task...")
    elif gain_init_mode == "unit_lyap":
        print("STAGE 1: Estimating gain from unit Lyapunov normalization for Adding Task...")
    elif gain_init_mode == "lyap_scan":
        print("STAGE 1: Estimating critical gain with Lyapunov scan for Adding Task...")
    else:
        print(f"STAGE 1: Initializing gain with mode '{gain_init_mode}' for Adding Task...")
    print("STAGE 2: COLA vs BPTT/E-Prop/FPTT on Adding Task...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_regression_task(task_data, args, gains)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()
