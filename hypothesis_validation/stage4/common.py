"""Shared utilities for stage-4 oscillatory COLA experiments."""

# [Module Guide]
# - Imports And Dependencies: line 14
# - Runtime Setup And Shared Configuration: line 28
# - Functions And Task Logic: line 61
# - Function `train_local_rule_batches`: line 393
# - Function `evaluate_scalar_model`: line 435
# - Function `evaluate_oracle_delta_fit`: line 467
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[2]
COMPARE_DIR = PROJECT_ROOT / "Compare_RNN"
# Expose Compare_RNN/task/common as a package path so imports such as
# `common.lstm_cells` keep resolving correctly even though this helper file is
# also imported as top-level `common`.
__path__ = [str(COMPARE_DIR / "task" / "common")]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(COMPARE_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARE_DIR))
from hypothesis_validation.stage1.probe_core import compute_delta_true  # noqa: E402
from task.common.sequence_core import (  # noqa: E402
    DEFAULT_DEVICE,
    BPTTRNN,
    TorchCOLARNN,
    _rnn_readout,
    _rnn_step,
    evaluate_regression_mse,
    iterate_minibatches,
    resolve_device,
    to_tensor,
    train_batches,
)


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_gain_grid(gain_spec: str | None, default_values: np.ndarray | None = None) -> np.ndarray:
    default_grid = (
        np.asarray(default_values, dtype=np.float32)
        if default_values is not None
        else np.linspace(0.35, 1.55, 10, endpoint=True, dtype=np.float32)
    )
    if gain_spec:
        gains = np.array([float(x) for x in str(gain_spec).split(",") if str(x).strip()], dtype=np.float32)
        if gains.size:
            return gains
    return default_grid


def finite_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def finite_median(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def fraction(mask: np.ndarray) -> float:
    arr = np.asarray(mask)
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr.astype(np.float64)))


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    sse = np.sum((y_true - y_pred) ** 2, axis=1)
    centered = y_true - np.mean(y_true, axis=1, keepdims=True)
    sst = np.sum(centered**2, axis=1) + eps
    return 1.0 - (sse / sst)


def generate_periodic_memory(
    num_samples: int,
    seq_len: int,
    period: int,
    rng: np.random.Generator,
    *,
    amplitude_min: float = 1.0,
    amplitude_max: float = 1.0,
    noise_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if period < 2:
        raise ValueError("period must be >= 2")
    num_samples = max(1, int(num_samples))
    seq_len = max(3, int(seq_len))

    amplitudes = rng.uniform(float(amplitude_min), float(amplitude_max), size=(num_samples,)).astype(np.float32)
    phases = rng.integers(0, int(period), size=(num_samples,), dtype=np.int64)
    angles = (2.0 * math.pi * phases.astype(np.float32)) / float(period)

    inputs = np.zeros((num_samples, 2, seq_len), dtype=np.float32)
    inputs[:, 0, 0] = amplitudes * np.cos(angles)
    inputs[:, 1, 0] = amplitudes * np.sin(angles)
    if noise_std > 0.0:
        inputs += rng.normal(0.0, float(noise_std), size=inputs.shape).astype(np.float32)

    time_idx = np.arange(seq_len, dtype=np.float32)[None, :]
    phase_idx = phases.astype(np.float32)[:, None]
    target_angles = (2.0 * math.pi * (time_idx + phase_idx)) / float(period)
    targets = amplitudes[:, None] * np.cos(target_angles)
    targets = targets[:, None, :].astype(np.float32)
    return inputs, targets


def split_train_val_sequences(
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_samples = int(inputs.shape[0])
    if num_samples < 2:
        return inputs, targets, inputs, targets
    val_count = max(1, min(num_samples - 1, int(round(num_samples * float(val_fraction)))))
    rng = np.random.default_rng(int(seed))
    indices = rng.permutation(num_samples)
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]
    return inputs[train_idx], targets[train_idx], inputs[val_idx], targets[val_idx]


def collect_true_delta(model: Any, inputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    device = model.W_hh.device
    inputs_t = torch.as_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, device=device, dtype=torch.float32)

    batch = int(inputs_t.shape[0])
    time_steps = int(inputs_t.shape[2])
    hidden = int(model.hidden_size)
    h_prev = torch.zeros((hidden, batch), device=device, dtype=torch.float32)
    u_seq = torch.zeros((time_steps, hidden, batch), device=device, dtype=torch.float32)
    g_seq = torch.zeros_like(u_seq)

    with torch.no_grad():
        for t in range(time_steps):
            input_t = inputs_t[:, :, t].T
            target_t = targets_t[:, :, t].T
            x_t = model.W_hh @ h_prev + model.W_xh @ input_t + model.b_h
            h_t = torch.tanh(x_t)
            y_hat_t = model.W_hy @ h_t + model.b_y
            error_t = y_hat_t - target_t
            u_seq[t] = 1.0 - h_t.square()
            g_seq[t] = model.W_hy.T @ error_t
            h_prev = h_t

    return compute_delta_true(
        model.W_hh.detach().cpu().numpy().astype(np.float64),
        u_seq.detach().cpu().numpy().astype(np.float64),
        g_seq.detach().cpu().numpy().astype(np.float64),
    )


def fit_ar1(delta_true: np.ndarray) -> dict[str, np.ndarray]:
    time_steps, hidden, _batch = delta_true.shape
    if time_steps < 2:
        nan_vec = np.full((hidden,), np.nan, dtype=np.float64)
        return {"alpha": nan_vec, "r2": nan_vec}

    x = np.transpose(delta_true[:-1], (1, 0, 2)).reshape(hidden, -1)
    y = np.transpose(delta_true[1:], (1, 0, 2)).reshape(hidden, -1)
    denom = np.sum(x * x, axis=1) + 1e-12
    alpha = np.sum(y * x, axis=1) / denom
    pred = alpha[:, None] * x
    r2 = safe_r2(y, pred)
    alpha[denom < 1e-8] = np.nan
    r2[denom < 1e-8] = np.nan
    return {"alpha": alpha.astype(np.float64), "r2": r2.astype(np.float64)}


def fit_ar2(delta_true: np.ndarray) -> dict[str, np.ndarray]:
    time_steps, hidden, _batch = delta_true.shape
    if time_steps < 3:
        nan_vec = np.full((hidden,), np.nan, dtype=np.float64)
        return {"a1": nan_vec, "a2": nan_vec, "r2": nan_vec}

    x1 = np.transpose(delta_true[1:-1], (1, 0, 2)).reshape(hidden, -1)
    x2 = np.transpose(delta_true[:-2], (1, 0, 2)).reshape(hidden, -1)
    y = np.transpose(delta_true[2:], (1, 0, 2)).reshape(hidden, -1)

    s11 = np.sum(x1 * x1, axis=1)
    s22 = np.sum(x2 * x2, axis=1)
    s12 = np.sum(x1 * x2, axis=1)
    sy1 = np.sum(y * x1, axis=1)
    sy2 = np.sum(y * x2, axis=1)

    det = (s11 * s22) - (s12 * s12)
    stable_det = det.copy()
    stable_det[np.abs(stable_det) < 1e-10] = np.nan

    a1 = ((sy1 * s22) - (sy2 * s12)) / stable_det
    a2 = ((sy2 * s11) - (sy1 * s12)) / stable_det
    pred = a1[:, None] * x1 + a2[:, None] * x2
    r2 = safe_r2(y, pred)

    invalid = ~np.isfinite(a1) | ~np.isfinite(a2)
    a1[invalid] = np.nan
    a2[invalid] = np.nan
    r2[invalid] = np.nan
    return {"a1": a1.astype(np.float64), "a2": a2.astype(np.float64), "r2": r2.astype(np.float64)}


def summarize_second_order_coefficients(a1: np.ndarray, a2: np.ndarray) -> dict[str, float]:
    a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    disc = (a1 * a1) + (4.0 * a2)
    complex_mask = np.isfinite(disc) & np.isfinite(a2) & (a2 < 0.0) & (disc < 0.0)

    radius = np.full_like(a1, np.nan)
    omega_deg = np.full_like(a1, np.nan)
    if np.any(complex_mask):
        radius[complex_mask] = np.sqrt(np.maximum(-a2[complex_mask], 0.0))
        denom = np.maximum(2.0 * radius[complex_mask], 1e-12)
        cos_omega = np.clip(a1[complex_mask] / denom, -1.0, 1.0)
        omega_deg[complex_mask] = np.degrees(np.arccos(cos_omega))

    scalar_like = np.abs(a2) < 1e-3
    return {
        "a1_median": finite_median(a1),
        "a2_median": finite_median(a2),
        "complex_frac": fraction(complex_mask),
        "scalar_like_frac": fraction(scalar_like),
        "radius_median": finite_median(radius),
        "omega_deg_median": finite_median(omega_deg),
    }


def summarize_oracle_fit(delta_true: np.ndarray) -> dict[str, float]:
    ar1 = fit_ar1(delta_true)
    ar2 = fit_ar2(delta_true)
    summary = summarize_second_order_coefficients(ar2["a1"], ar2["a2"])
    summary.update(
        {
            "delta_ar1_r2_mean": finite_mean(ar1["r2"]),
            "delta_ar1_r2_median": finite_median(ar1["r2"]),
            "delta_ar1_alpha_median": finite_median(ar1["alpha"]),
            "delta_ar1_alpha_neg_frac": fraction(np.asarray(ar1["alpha"], dtype=np.float64) < 0.0),
            "delta_ar2_r2_mean": finite_mean(ar2["r2"]),
            "delta_ar2_r2_median": finite_median(ar2["r2"]),
            "delta_ar2_minus_ar1_mean": finite_mean(np.asarray(ar2["r2"]) - np.asarray(ar1["r2"])),
            "delta_ar2_minus_ar1_median": finite_median(np.asarray(ar2["r2"]) - np.asarray(ar1["r2"])),
        }
    )
    return summary


def score_scalar_trace_fit(delta_true: np.ndarray, alpha: np.ndarray) -> dict[str, float]:
    time_steps, hidden, _batch = delta_true.shape
    if time_steps < 2:
        return {"trace_fit_r2_mean": float("nan"), "trace_fit_r2_median": float("nan")}
    x = np.transpose(delta_true[:-1], (1, 0, 2)).reshape(hidden, -1)
    y = np.transpose(delta_true[1:], (1, 0, 2)).reshape(hidden, -1)
    alpha_vec = np.asarray(alpha, dtype=np.float64).reshape(hidden)
    pred = alpha_vec[:, None] * x
    r2 = safe_r2(y, pred)
    return {
        "trace_fit_r2_mean": finite_mean(r2),
        "trace_fit_r2_median": finite_median(r2),
    }


def score_second_order_trace_fit(delta_true: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> dict[str, float]:
    time_steps, hidden, _batch = delta_true.shape
    if time_steps < 3:
        return {"trace_fit_r2_mean": float("nan"), "trace_fit_r2_median": float("nan")}
    x1 = np.transpose(delta_true[1:-1], (1, 0, 2)).reshape(hidden, -1)
    x2 = np.transpose(delta_true[:-2], (1, 0, 2)).reshape(hidden, -1)
    y = np.transpose(delta_true[2:], (1, 0, 2)).reshape(hidden, -1)
    a1_vec = np.asarray(a1, dtype=np.float64).reshape(hidden)
    a2_vec = np.asarray(a2, dtype=np.float64).reshape(hidden)
    pred = a1_vec[:, None] * x1 + a2_vec[:, None] * x2
    r2 = safe_r2(y, pred)
    return {
        "trace_fit_r2_mean": finite_mean(r2),
        "trace_fit_r2_median": finite_median(r2),
    }


def build_bptt_model(args: Any, *, seed: int, gain: float | None = None) -> BPTTRNN:
    model = BPTTRNN(
        input_size=2,
        hidden_size=int(args.hidden),
        output_size=1,
        eta=float(args.lr),
        loss_mode="mse",
        seed=int(seed),
        device=str(DEFAULT_DEVICE),
        runtime_opt=str(getattr(args, "runtime_opt", "none")),
    )
    gain_value = float(args.gain if gain is None else gain)
    model.initialize_weights_with_gain(gain_value, seed=int(seed))
    return model


def build_scalar_cola_model(args: Any, *, seed: int, gain: float | None = None) -> TorchCOLARNN:
    model = TorchCOLARNN(
        input_size=2,
        hidden_size=int(args.hidden),
        output_size=1,
        eta=float(args.lr),
        lambda_window=int(args.cola_lambda_window),
        alpha_rho=float(args.cola_alpha_rho),
        loss_mode="mse",
        seed=int(seed),
        device=str(DEFAULT_DEVICE),
        runtime_opt=str(getattr(args, "runtime_opt", "none")),
    )
    gain_value = float(args.gain if gain is None else gain)
    model.initialize_weights_with_gain(gain_value, seed=int(seed))
    return model


def select_scalar_cola_gain(
    args: Any,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    *,
    base_seed: int,
    gains: np.ndarray,
    scan_epochs: int,
) -> dict[str, float | list[dict[str, float]]]:
    scan_epochs = max(1, int(scan_epochs))
    rows: list[dict[str, float]] = []
    best_gain = float(gains[0])
    best_val = float("inf")
    for offset, gain in enumerate(np.asarray(gains, dtype=np.float32)):
        model = build_scalar_cola_model(args, seed=int(base_seed), gain=float(gain))
        train_batches(
            model,
            train_inputs,
            train_targets,
            batch_size=int(args.batch_size),
            epochs=scan_epochs,
            seed=int(base_seed + 1),
            progress=bool(getattr(args, "progress", False)),
            progress_prefix=f"[GAIN-SCAN g={float(gain):.3f}]",
        )
        val_mse = float(
            evaluate_regression_mse(
                model,
                val_inputs,
                val_targets,
                batch_size=int(args.batch_size),
            )
        )
        rows.append({"gain": float(gain), "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            best_gain = float(gain)
    return {"selected_gain": best_gain, "best_val_mse": best_val, "rows": rows}


def train_local_rule_batches(
    model: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int,
    epochs: int,
    seed: int,
    progress_prefix: str,
    progress: bool,
) -> None:
    epochs = max(0, int(epochs))
    if epochs == 0:
        return

    rng = np.random.default_rng(seed)
    device = resolve_device(getattr(model, "device", DEFAULT_DEVICE))
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)

    batches_per_epoch = math.ceil(int(inputs_t.shape[0]) / int(batch_size))
    log_every = max(1, batches_per_epoch // 5)
    for epoch in range(epochs):
        if progress:
            print(
                f"{progress_prefix} epoch={epoch + 1:02d}/{epochs:02d} | batches={batches_per_epoch}",
                flush=True,
            )
        for batch_idx, (inputs_batch, targets_batch) in enumerate(
            iterate_minibatches(inputs_t, targets_t, int(batch_size), rng),
            start=1,
        ):
            h_prev = model.get_zero_hidden_state(int(inputs_batch.shape[0]))
            model.run_one_cycle_and_update_directly_noloss(inputs_batch, targets_batch, h_prev)
            if progress and (batch_idx % log_every == 0 or batch_idx == batches_per_epoch):
                print(
                    f"{progress_prefix} epoch={epoch + 1:02d}/{epochs:02d} | "
                    f"batch={batch_idx:04d}/{batches_per_epoch:04d}",
                    flush=True,
                )


def evaluate_scalar_model(
    label: str,
    model: TorchCOLARNN,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    *,
    batch_size: int,
    probe_batch: int,
) -> dict[str, float | str]:
    probe_count = min(int(probe_batch), int(test_inputs.shape[0]))
    alpha = model.alpha_hat.detach().cpu().numpy().reshape(-1).astype(np.float64)
    lam = model.lambda_vals.detach().cpu().numpy().reshape(-1).astype(np.float64)
    delta_true = collect_true_delta(model, test_inputs[:probe_count], test_targets[:probe_count])
    payload: dict[str, float | str] = {
        "label": str(label),
        "test_mse": float(evaluate_regression_mse(model, test_inputs, test_targets, batch_size=int(batch_size))),
        "a1_median": finite_median(alpha),
        "a2_median": 0.0,
        "lambda_median": finite_median(lam),
        "complex_frac": 0.0,
        "scalar_like_frac": 1.0,
        "radius_median": float("nan"),
        "omega_deg_median": float("nan"),
    }
    payload.update(score_scalar_trace_fit(delta_true, alpha))
    oracle = summarize_oracle_fit(delta_true)
    payload["oracle_delta_ar1_r2_mean"] = float(oracle["delta_ar1_r2_mean"])
    payload["oracle_delta_ar2_r2_mean"] = float(oracle["delta_ar2_r2_mean"])
    payload["oracle_delta_ar2_minus_ar1_mean"] = float(oracle["delta_ar2_minus_ar1_mean"])
    return payload


def evaluate_oracle_delta_fit(model: Any, inputs: np.ndarray, targets: np.ndarray, *, probe_batch: int) -> dict[str, float]:
    probe_count = min(int(probe_batch), int(inputs.shape[0]))
    delta_true = collect_true_delta(model, inputs[:probe_count], targets[:probe_count])
    return summarize_oracle_fit(delta_true)

