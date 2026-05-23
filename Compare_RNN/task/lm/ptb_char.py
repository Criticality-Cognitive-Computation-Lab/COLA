"""RNN language-model task entrypoint for ptb char."""

# [Module Guide]
# - Imports And Dependencies: line 14
# - Runtime Setup And Shared Configuration: line 20
# - Functions And Task Logic: line 45
# - Command-Line Entry Point: line 115
# - Function `main`: line 47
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
        build_char_vocab,
        encode_text,
        parse_gain_grid,
        run_lm_task,
        try_load_ptb_text,
    )
except ImportError:
    from sequence_utils import (
        add_next4_export_args,
        add_plot_output_args,
        build_char_vocab,
        encode_text,
        parse_gain_grid,
        run_lm_task,
        try_load_ptb_text,
    )


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def main() -> None:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="ptb_char")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--scan-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--recurrent-cell", type=str, choices=["tanh", "lstm"], default="tanh")
    parser.add_argument("--lstm-cola-variant", type=str, choices=["gate_local", "state_credit", "block_state"], default="gate_local")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ptb-path", type=str, default=None)
    parser.add_argument("--ptb-block-size", type=int, default=80)
    parser.add_argument("--ptb-steps-per-epoch", type=int, default=300)
    parser.add_argument("--ptb-val-steps", type=int, default=60)
    parser.add_argument("--ptb-max-chars", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--gain-init", type=str, choices=["scan", "unit_lyap", "two_point_logfit", "lyap_scan"], default="scan")
    parser.add_argument("--gain-target-lyap", type=float, default=0.0)
    parser.add_argument("--gain-refine-steps", type=int, default=0)
    parser.add_argument("--step-labels", type=str, choices=["final", "fptt"], default="final")
    parser.add_argument("--runtime-opt", type=str, choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-eprop", action="store_true")
    add_plot_output_args(parser)
    add_next4_export_args(parser)
    args = parser.parse_args()
    args.plot = not args.no_plot

    # The gain grid is task-specific here, while the shared runner performs the actual short scan.
    gains_default = np.linspace(0.5, 1.6, 12, endpoint=False)
    gains = parse_gain_grid(args.gains, gains_default)

    train_text, valid_text, test_text = try_load_ptb_text(args.ptb_path)
    stoi, _ = build_char_vocab(train_text)
    train_ids = encode_text(train_text, stoi)
    valid_ids = encode_text(valid_text, stoi)
    test_ids = encode_text(test_text, stoi)

    if args.ptb_max_chars is not None:
        train_ids = train_ids[: args.ptb_max_chars]
        valid_ids = valid_ids[: args.ptb_max_chars]
        test_ids = test_ids[: args.ptb_max_chars]

    vocab_size = len(stoi)
    # Keep only task-specific dataset metadata here; the shared runner owns optimization and reporting.
    task_data = {
        "task_type": "lm",
        "task_name": "PTB Char LM",
        "train_data": train_ids,
        "valid_data": valid_ids,
        "test_data": test_ids,
        "input_size": vocab_size,
        "output_size": vocab_size,
    }

    print("STAGE 1: Scanning gains for PTB char LM...")
    print("STAGE 2: COLA vs BPTT/E-Prop/FPTT on PTB char LM...")
    # Hand the fully prepared task spec to the shared runner for scanning, training, and evaluation.
    run_lm_task(task_data, args, gains)


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()

