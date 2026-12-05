"""Task- and conditioning-aware AR(1) diagnostics for period-3 COLA/BPTT."""

# [Module Guide]
# - Imports And Dependencies: line 23
# - Functions And Task Logic: line 52
# - Command-Line Entry Point: line 442
# - Function `generate_periodic_variant`: line 54
# - Function `split_train_val_sequences`: line 91
# - Function `parse_gain_grid`: line 117
# - Function `scan_model_gain`: line 121
# - Function `conditioned_phase_r2`: line 184
# - Function `conditioned_time_r2`: line 204
# - Function `conditioned_state_r2`: line 224
# - Function `global_ar1_metrics`: line 260
# - Function `evaluate_model_family`: line 269
# - Function `parse_args`: line 290
# - Function `main`: line 314
# - __main__ guard: line 444
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hypothesis_validation.stage4.common import (
    DEFAULT_DEVICE,
    build_bptt_model,
    build_scalar_cola_model,
    collect_true_delta,
    ensure_dir,
    evaluate_regression_mse,
    finite_mean,
    finite_median,
    fit_ar1,
    safe_r2,
    timestamp,
    train_batches,
)


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def generate_periodic_variant(
    num_samples: int,
    seq_len: int,
    period: int,
    rng: np.random.Generator,
    *,
    variant: str,
    lowpass_beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_samples = int(num_samples)
    seq_len = int(seq_len)
    amplitudes = rng.uniform(1.0, 1.0, size=(num_samples,)).astype(np.float32)
    if variant == "fixed_phase0":
        phases = np.zeros((num_samples,), dtype=np.int64)
    else:
        phases = rng.integers(0, int(period), size=(num_samples,), dtype=np.int64)

    angles = (2.0 * np.pi * phases.astype(np.float32)) / float(period)
    inputs = np.zeros((num_samples, 2, seq_len), dtype=np.float32)
    inputs[:, 0, 0] = amplitudes * np.cos(angles)
    inputs[:, 1, 0] = amplitudes * np.sin(angles)

    time_idx = np.arange(seq_len, dtype=np.float32)[None, :]
    phase_idx = phases.astype(np.float32)[:, None]
    target_angles = (2.0 * np.pi * (time_idx + phase_idx)) / float(period)
    targets = (amplitudes[:, None] * np.cos(target_angles)).astype(np.float32)
    if variant == "lowpass":
        beta = float(lowpass_beta)
        smoothed = np.zeros_like(targets)
        smoothed[:, 0] = targets[:, 0]
        for t in range(1, seq_len):
            smoothed[:, t] = (beta * smoothed[:, t - 1]) + ((1.0 - beta) * targets[:, t])
        targets = smoothed
    targets = targets[:, None, :]
    return inputs, targets, phases


def split_train_val_sequences(
    inputs: np.ndarray,
    targets: np.ndarray,
    phases: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = int(inputs.shape[0])
    indices = np.arange(count)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    val_count = max(1, int(round(count * float(val_fraction))))
    val_count = min(val_count, count - 1)
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]
    return (
        inputs[train_idx],
        targets[train_idx],
        phases[train_idx],
        inputs[val_idx],
        targets[val_idx],
        phases[val_idx],
    )


def parse_gain_grid(gain_spec: str) -> np.ndarray:
    return np.array([float(x) for x in str(gain_spec).split(",") if str(x).strip()], dtype=np.float32)


def scan_model_gain(
    build_fn: Any,
    args: argparse.Namespace,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    *,
    base_seed: int,
    gains: np.ndarray,
    scan_epochs: int,
) -> dict[str, Any]:
    rows: list[dict[str, float]] = []
    best_gain = float(gains[0])
    best_val = float("inf")
    for gain in gains:
        model = build_fn(args, seed=int(base_seed), gain=float(gain))
        train_batches(
            model,
            train_inputs,
            train_targets,
            batch_size=int(args.batch_size),
            epochs=int(scan_epochs),
            seed=int(base_seed + 1),
            progress=False,
            progress_prefix=f"[scan g={float(gain):.3f}]",
        )
        val_mse = float(evaluate_regression_mse(model, val_inputs, val_targets, batch_size=int(args.batch_size)))
        rows.append({"gain": float(gain), "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            best_gain = float(gain)
    return {"selected_gain": best_gain, "best_val_mse": best_val, "rows": rows}


def _flatten_tb(delta_seq: np.ndarray) -> np.ndarray:
    return np.transpose(delta_seq, (1, 0, 2)).reshape(delta_seq.shape[1], -1)


def _r2_payload(y_true_seq: np.ndarray, y_pred_seq: np.ndarray) -> dict[str, float]:
    y_true = _flatten_tb(y_true_seq)
    y_pred = _flatten_tb(y_pred_seq)
    r2 = safe_r2(y_true, y_pred)
    centered = y_true - np.mean(y_true, axis=1, keepdims=True)
    sst = np.sum(centered * centered, axis=1)
    mask = np.isfinite(r2) & np.isfinite(sst) & (sst > 0.0)
    weighted = float(np.sum(r2[mask] * sst[mask]) / np.sum(sst[mask])) if np.any(mask) else float("nan")
    return {
        "r2_mean": finite_mean(r2),
        "r2_median": finite_median(r2),
        "r2_weighted_mean": weighted,
    }


def _fit_predict_ar1(x_seq: np.ndarray, y_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = _flatten_tb(x_seq)
    y = _flatten_tb(y_seq)
    denom = np.sum(x * x, axis=1) + 1e-12
    alpha = np.sum(y * x, axis=1) / denom
    pred = alpha[None, :, None] * x_seq
    return alpha, pred


def conditioned_phase_r2(delta_true: np.ndarray, phases: np.ndarray, *, period: int) -> dict[str, Any]:
    preds = np.zeros_like(delta_true[1:])
    trues = delta_true[1:]
    alpha_rows = []
    for phase in range(int(period)):
        mask = np.asarray(phases) == phase
        if not np.any(mask):
            continue
        x_seq = delta_true[:-1, :, mask]
        y_seq = delta_true[1:, :, mask]
        alpha, pred = _fit_predict_ar1(x_seq, y_seq)
        preds[:, :, mask] = pred
        alpha_rows.append(alpha)
    payload = _r2_payload(trues, preds)
    if alpha_rows:
        alpha_all = np.stack(alpha_rows, axis=0)
        payload["alpha_abs_p95"] = float(np.percentile(np.abs(alpha_all), 95.0))
    return payload


def conditioned_time_r2(delta_true: np.ndarray, *, period: int) -> dict[str, Any]:
    preds = np.zeros_like(delta_true[1:])
    trues = delta_true[1:]
    alpha_rows = []
    for k in range(int(period)):
        idx = [t for t in range(delta_true.shape[0] - 1) if (t % int(period)) == k]
        if not idx:
            continue
        x_seq = delta_true[idx]
        y_seq = delta_true[np.array(idx) + 1]
        alpha, pred = _fit_predict_ar1(x_seq, y_seq)
        preds[idx] = pred
        alpha_rows.append(alpha)
    payload = _r2_payload(trues, preds)
    if alpha_rows:
        alpha_all = np.stack(alpha_rows, axis=0)
        payload["alpha_abs_p95"] = float(np.percentile(np.abs(alpha_all), 95.0))
    return payload


def conditioned_state_r2(delta_true: np.ndarray, phases: np.ndarray, *, period: int) -> dict[str, Any]:
    preds = np.zeros_like(delta_true[1:])
    trues = delta_true[1:]
    alpha_rows = []
    for state in range(int(period)):
        sxy = np.zeros((delta_true.shape[1],), dtype=np.float64)
        sxx = np.zeros((delta_true.shape[1],), dtype=np.float64)
        sample_mask_per_t = []
        for t in range(delta_true.shape[0] - 1):
            mask = ((np.asarray(phases) + t) % int(period)) == state
            sample_mask_per_t.append(mask)
        for t, mask in enumerate(sample_mask_per_t):
            if np.any(mask):
                x = delta_true[t][:, mask]
                y = delta_true[t + 1][:, mask]
                sxy += np.sum(y * x, axis=1)
                sxx += np.sum(x * x, axis=1)
        valid = sxx > 1e-12
        if not np.any(valid):
            continue
        alpha = np.zeros_like(sxx)
        alpha[valid] = sxy[valid] / sxx[valid]
        alpha_rows.append(alpha)
        for t, mask in enumerate(sample_mask_per_t):
            if not np.any(mask):
                continue
            pred_t = preds[t]
            pred_t[:, mask] = alpha[:, None] * delta_true[t][:, mask]
            preds[t] = pred_t
    payload = _r2_payload(trues, preds)
    if alpha_rows:
        alpha_all = np.stack(alpha_rows, axis=0)
        payload["alpha_abs_p95"] = float(np.percentile(np.abs(alpha_all), 95.0))
    return payload


def global_ar1_metrics(delta_true: np.ndarray) -> dict[str, Any]:
    alpha = fit_ar1(delta_true)["alpha"]
    pred = alpha[None, :, None] * delta_true[:-1]
    payload = _r2_payload(delta_true[1:], pred)
    payload["alpha_median"] = finite_median(alpha)
    payload["alpha_abs_p95"] = float(np.percentile(np.abs(alpha[np.isfinite(alpha)]), 95.0)) if np.any(np.isfinite(alpha)) else float("nan")
    return payload


def evaluate_model_family(
    label: str,
    model: Any,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    phases: np.ndarray,
    *,
    batch_size: int,
    period: int,
) -> dict[str, Any]:
    delta_true = collect_true_delta(model, test_inputs, test_targets).astype(np.float64)
    return {
        "label": label,
        "test_mse": float(evaluate_regression_mse(model, test_inputs, test_targets, batch_size=int(batch_size))),
        "global_ar1": global_ar1_metrics(delta_true),
        "phase_conditioned_ar1": conditioned_phase_r2(delta_true, phases, period=int(period)),
        "time_conditioned_ar1": conditioned_time_r2(delta_true, period=int(period)),
        "state_conditioned_ar1": conditioned_state_r2(delta_true, phases, period=int(period)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Period-3 AR(1) task suite for COLA and BPTT.")
    parser.add_argument("--variants", type=str, default="mixed,fixed_phase0,lowpass")
    parser.add_argument("--period", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--scan-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--scan-gains", type=str, default="0.75,0.8833333,1.0166667,1.15,1.2833333,1.4166666,1.55")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lowpass-beta", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--runtime-opt", choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--out-dir", type=str, default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (Path("runs") / "stage4_period3_ar1_task_suite" / timestamp())
    ensure_dir(out_dir)

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    results = []
    variants = [token.strip() for token in str(args.variants).split(",") if token.strip()]
    for variant in variants:
        base_seed = int(args.seed) + 1000 * int(args.period) + (17 * len(results))
        rng = np.random.default_rng(base_seed)
        train_inputs, train_targets, train_phases = generate_periodic_variant(
            int(args.train_samples),
            int(args.seq_len),
            int(args.period),
            rng,
            variant=str(variant),
            lowpass_beta=float(args.lowpass_beta),
        )
        test_inputs, test_targets, test_phases = generate_periodic_variant(
            int(args.test_samples),
            int(args.seq_len),
            int(args.period),
            rng,
            variant=str(variant),
            lowpass_beta=float(args.lowpass_beta),
        )
        scan_train_inputs, scan_train_targets, _scan_train_phases, val_inputs, val_targets, _val_phases = split_train_val_sequences(
            train_inputs,
            train_targets,
            train_phases,
            val_fraction=float(args.val_fraction),
            seed=base_seed + 5,
        )
        gains = parse_gain_grid(args.scan_gains)
        scalar_scan = scan_model_gain(
            build_scalar_cola_model,
            args,
            scan_train_inputs,
            scan_train_targets,
            val_inputs,
            val_targets,
            base_seed=base_seed + 11,
            gains=gains,
            scan_epochs=int(args.scan_epochs),
        )
        bptt_scan = scan_model_gain(
            build_bptt_model,
            args,
            scan_train_inputs,
            scan_train_targets,
            val_inputs,
            val_targets,
            base_seed=base_seed + 23,
            gains=gains,
            scan_epochs=int(args.scan_epochs),
        )

        scalar = build_scalar_cola_model(args, seed=base_seed, gain=float(scalar_scan["selected_gain"]))
        bptt = build_bptt_model(args, seed=base_seed, gain=float(bptt_scan["selected_gain"]))
        train_batches(
            scalar,
            train_inputs,
            train_targets,
            batch_size=int(args.batch_size),
            epochs=int(args.epochs),
            seed=base_seed + 31,
            progress=False,
            progress_prefix=f"[scalar {variant}]",
        )
        train_batches(
            bptt,
            train_inputs,
            train_targets,
            batch_size=int(args.batch_size),
            epochs=int(args.epochs),
            seed=base_seed + 31,
            progress=False,
            progress_prefix=f"[bptt {variant}]",
        )

        results.append(
            {
                "variant": str(variant),
                "task": {
                    "period": int(args.period),
                    "lowpass_beta": float(args.lowpass_beta) if variant == "lowpass" else None,
                },
                "scalar_gain_scan": scalar_scan,
                "bptt_gain_scan": bptt_scan,
                "scalar_cola": evaluate_model_family(
                    "scalar_cola",
                    scalar,
                    test_inputs,
                    test_targets,
                    test_phases,
                    batch_size=int(args.batch_size),
                    period=int(args.period),
                ),
                "bptt": evaluate_model_family(
                    "bptt",
                    bptt,
                    test_inputs,
                    test_targets,
                    test_phases,
                    batch_size=int(args.batch_size),
                    period=int(args.period),
                ),
            }
        )

    payload = {
        "timestamp": timestamp(),
        "device": str(DEFAULT_DEVICE),
        "args": vars(args),
        "results": results,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved to {results_path}")
    return 0


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    raise SystemExit(main())
