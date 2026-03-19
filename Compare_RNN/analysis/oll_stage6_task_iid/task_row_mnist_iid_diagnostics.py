"""Analysis script for task row mnist iid diagnostics experiments and diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve()
CORE_DIR = HERE.parents[1] / "oll_stage1_probe"
if str(CORE_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(CORE_DIR))

from probe_core import compute_delta_true, lowpass_ema  # noqa: E402

TASK_DIR = HERE.parents[2] / "task" / "classification"
if str(TASK_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(TASK_DIR))

from sequence_utils import build_repeated_targets, load_mnist_images, load_uci_har_sequences  # noqa: E402
from common.sequence_core import (  # noqa: E402
    BPTTRNN,
    DEFAULT_DEVICE,
    build_time_weights,
    evaluate_classifier_final_step,
    extract_params,
    load_params,
    split_train_val,
    train_batches,
)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _effective_rank_from_svals(S: np.ndarray, eps: float = 1e-12) -> float:
    if S.size == 0:
        return float("nan")
    power = S**2
    denom = float(np.sum(power) + eps)
    p = power / denom
    return float(1.0 / (np.sum(p**2) + eps))


def _evr1_from_svals(S: np.ndarray, eps: float = 1e-12) -> float:
    if S.size == 0:
        return float("nan")
    power = S**2
    denom = float(np.sum(power) + eps)
    return float(power[0] / denom)


def _mean_abs_offdiag_corr(X: np.ndarray) -> float:
    if X.ndim != 2:
        return float("nan")
    num_samples, num_units = X.shape
    if num_samples < 2 or num_units < 2:
        return float("nan")
    C = np.corrcoef(X, rowvar=False)
    mask = ~np.eye(num_units, dtype=bool)
    vals = np.abs(C[mask])
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else float("nan")


def _compute_ar1_short_window(
    h_bar: np.ndarray,
    window: int,
    with_bias: bool,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float, float]:
    t_steps, hidden = h_bar.shape
    W = max(2, int(window))
    alpha_seq = np.zeros((t_steps, hidden), dtype=np.float64)
    rel_vals = []
    pred_last_vals = []
    true_last_vals = []
    for t in range(W, t_steps - 1):
        x = h_bar[t - W : t]
        y = h_bar[t - W + 1 : t + 1]

        if with_bias:
            x_mean = np.mean(x, axis=0)
            y_mean = np.mean(y, axis=0)
            cov = np.mean((x - x_mean) * (y - y_mean), axis=0)
            var = np.mean((x - x_mean) ** 2, axis=0) + eps
            alpha = cov / var
            beta = y_mean - alpha * x_mean
            y_hat = alpha[None, :] * x + beta[None, :]
        else:
            xy = np.mean(x * y, axis=0)
            xx = np.mean(x * x, axis=0) + eps
            alpha = xy / xx
            y_hat = alpha[None, :] * x
            beta = 0.0

        alpha_seq[t] = alpha
        mse = np.mean((y - y_hat) ** 2, axis=0)
        rel = mse / (np.mean(y**2, axis=0) + eps)
        rel_vals.append(rel)

        pred_last_vals.append(alpha * h_bar[t - 1] + beta)
        true_last_vals.append(h_bar[t])

    rel_mean = float(np.mean(rel_vals)) if rel_vals else float("nan")
    if not pred_last_vals:
        r2_mean = float("nan")
    else:
        preds = np.stack(pred_last_vals, axis=0)
        trues = np.stack(true_last_vals, axis=0)
        sse = np.mean((trues - preds) ** 2, axis=0)
        t_mean = np.mean(trues, axis=0)
        sst = np.mean((trues - t_mean) ** 2, axis=0) + eps
        r2 = 1.0 - (sse / sst)
        r2_mean = float(np.mean(r2))
    return alpha_seq, rel_mean, r2_mean


def _forward_collect(
    model: BPTTRNN,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = model.device
    inputs_t = torch.as_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, device=device, dtype=torch.float32)

    batch = int(inputs_t.shape[0])
    time_steps = int(inputs_t.shape[2])
    hidden = int(model.hidden_size)

    h_prev = torch.zeros((hidden, batch), device=device, dtype=torch.float32)
    states = torch.zeros((time_steps, hidden, batch), device=device, dtype=torch.float32)
    u_seq = torch.zeros_like(states)
    g_seq = torch.zeros_like(states)

    W_hh = model.W_hh
    W_xh = model.W_xh
    b_h = model.b_h
    W_hy = model.W_hy
    b_y = model.b_y

    with torch.no_grad():
        for t in range(time_steps):
            I_t = inputs_t[:, :, t].T
            y_true_t = targets_t[:, :, t].T
            x_t = W_hh @ h_prev + W_xh @ I_t + b_h
            h_t = torch.tanh(x_t)
            u_t = 1.0 - h_t**2
            y_hat_t = W_hy @ h_t + b_y
            p_t = torch.softmax(y_hat_t, dim=0)
            g_t = W_hy.T @ (p_t - y_true_t)

            states[t] = h_t
            u_seq[t] = u_t
            g_seq[t] = g_t
            h_prev = h_t

    return (
        states.detach().cpu().numpy().astype(np.float64),
        u_seq.detach().cpu().numpy().astype(np.float64),
        g_seq.detach().cpu().numpy().astype(np.float64),
    )


def _compute_batch_metrics(
    model: BPTTRNN,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    error_lp_rho: float,
    ar_window: int,
) -> dict[str, float]:
    states, u_seq, g_seq = _forward_collect(model, inputs, targets)
    g_lp = lowpass_ema(g_seq, float(error_lp_rho))
    delta_true = compute_delta_true(model.W_hh.detach().cpu().numpy().astype(np.float64), u_seq, g_lp)

    delta_bar = np.mean(delta_true, axis=2)  # time x hidden

    d_svals = np.linalg.svd(delta_bar, full_matrices=False, compute_uv=False)
    eff_rank = _effective_rank_from_svals(d_svals)
    evr1 = _evr1_from_svals(d_svals)
    offdiag_corr = _mean_abs_offdiag_corr(delta_bar)

    alpha_seq, rel_mse, r2 = _compute_ar1_short_window(delta_bar, int(ar_window), with_bias=True)

    # Loop-gain closure residual: z_t ≈ mu ⊙ delta_t, with
    # z_t = W^T (alpha_t ⊙ delta_t) and mu fitted by least squares per unit.
    w_hh = model.W_hh.detach().cpu().numpy().astype(np.float64)
    start_t = max(1, int(ar_window))
    if delta_bar.shape[0] > start_t:
        z_list = []
        d_list = []
        for t in range(start_t, delta_bar.shape[0]):
            alpha_t = alpha_seq[t]
            delta_t = delta_bar[t]
            z_t = w_hh.T @ (alpha_t * delta_t)
            z_list.append(z_t)
            d_list.append(delta_t)
        Z = np.stack(z_list, axis=0)
        D = np.stack(d_list, axis=0)
        num = np.sum(Z * D, axis=0)
        den = np.sum(D * D, axis=0) + 1e-12
        mu = num / den
        Z_hat = D * mu[None, :]
        denom = np.linalg.norm(Z, axis=1) + np.linalg.norm(Z_hat, axis=1) + 1e-12
        closure_resid = float(np.mean(np.linalg.norm(Z - Z_hat, axis=1) / denom))
    else:
        closure_resid = float("nan")

    return {
        "delta_ar1_r2": float(r2),
        "delta_ar1_rel_mse": float(rel_mse),
        "eff_rank_delta": float(eff_rank),
        "evr1_delta": float(evr1),
        "delta_offdiag_abs_corr": float(offdiag_corr),
        "closure_resid": float(closure_resid),
    }


def _aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else []
    out: dict[str, float] = {}
    for k in keys:
        vals = [r.get(k, float("nan")) for r in rows]
        vals = [v for v in vals if v == v]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _sample_batches(
    data_inputs: np.ndarray,
    data_targets: np.ndarray,
    *,
    batch_size: int,
    num_batches: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    num_samples = int(data_inputs.shape[0])
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(int(num_batches)):
        if batch_size >= num_samples:
            idx = rng.choice(num_samples, size=batch_size, replace=True)
        else:
            idx = rng.choice(num_samples, size=batch_size, replace=False)
        batches.append((data_inputs[idx], data_targets[idx]))
    return batches


def _load_task_data(args: argparse.Namespace) -> dict[str, Any]:
    if args.task == "row_mnist":
        train_images, train_labels, test_images, test_labels = load_mnist_images(
            train_limit=args.train_limit,
            test_limit=args.test_limit,
        )
        train_inputs = np.transpose(train_images, (0, 2, 1)).astype(np.float32)
        test_inputs = np.transpose(test_images, (0, 2, 1)).astype(np.float32)
        time_steps = int(train_inputs.shape[2])
        train_targets = build_repeated_targets(train_labels, 10, time_steps)
        test_targets = build_repeated_targets(test_labels, 10, time_steps)
        task_label = "Row-Sequential MNIST"
    elif args.task == "uci_har":
        try:
            train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels = load_uci_har_sequences(
                npz_path=args.har_npz,
                train_limit=args.train_limit,
                test_limit=args.test_limit,
                root=args.har_root,
            )
        except RuntimeError as exc:
            # Fallback: accept a simplified npz with 'features' and 'labels'
            # and split by standard UCI HAR sizes if available.
            if args.har_npz is None:
                raise
            data = np.load(args.har_npz)
            if "features" not in data or "labels" not in data:
                raise
            features = data["features"].astype(np.float32)
            labels = data["labels"].reshape(-1).astype(np.int64)
            # If features are (N, T, C), transpose to (N, C, T) expected by our RNN code.
            if features.ndim == 3 and features.shape[1] > features.shape[2]:
                features = np.transpose(features, (0, 2, 1))
            total = int(features.shape[0])
            if total == 10299:
                train_size = 7352
            else:
                train_size = int(0.8 * total)
            train_inputs = features[:train_size]
            test_inputs = features[train_size:]
            train_labels = labels[:train_size]
            test_labels = labels[train_size:]
            time_steps = int(train_inputs.shape[2])
            num_classes = int(max(np.max(train_labels), np.max(test_labels))) + 1
            train_targets = build_repeated_targets(train_labels, num_classes, time_steps)
            test_targets = build_repeated_targets(test_labels, num_classes, time_steps)
        time_steps = int(train_inputs.shape[2])
        task_label = "UCI HAR"
    else:
        raise ValueError(f"Unknown task={args.task!r}")

    return {
        "task_label": task_label,
        "train_inputs": train_inputs,
        "train_targets": train_targets,
        "train_labels": train_labels,
        "test_inputs": test_inputs,
        "test_targets": test_targets,
        "test_labels": test_labels,
        "time_steps": time_steps,
    }


def _scan_gain(
    args: argparse.Namespace,
    data: dict[str, Any],
    gains: list[float],
) -> float:
    tr_inputs, tr_targets, tr_labels, val_inputs, val_targets, val_labels = split_train_val(
        data["train_inputs"], data["train_targets"], data["train_labels"], 0.1, np.random.default_rng(args.seed)
    )
    time_steps = int(data["time_steps"])
    step_weights = build_time_weights(time_steps, args.time_weighting)
    best_gain = float(gains[0])
    best_acc = -float("inf")
    for g in gains:
        model = BPTTRNN(
            tr_inputs.shape[1],
            args.hidden,
            tr_targets.shape[1],
            eta=args.lr,
            loss_mode="ce",
            time_normalization=False,
            seed=args.seed,
            device=DEFAULT_DEVICE,
        )
        model.initialize_weights_with_gain(float(g), seed=args.seed)
        for epoch in range(int(args.scan_epochs)):
            train_batches(
                model,
                tr_inputs,
                tr_targets,
                args.batch_size,
                1,
                args.seed + 10 + epoch,
                step_weights=step_weights,
                epoch_offset=epoch,
            )
        _val_loss, val_acc = evaluate_classifier_final_step(
            model,
            val_inputs,
            val_targets,
            val_labels,
            args.batch_size,
        )
        if val_acc > best_acc:
            best_acc = float(val_acc)
            best_gain = float(g)
    return best_gain


def _train_task_bptt(args: argparse.Namespace) -> tuple[BPTTRNN, dict[str, float], dict[str, Any]]:
    data = _load_task_data(args)
    train_inputs = data["train_inputs"]
    train_targets = data["train_targets"]
    train_labels = data["train_labels"]
    test_inputs = data["test_inputs"]
    test_targets = data["test_targets"]
    test_labels = data["test_labels"]
    time_steps = int(data["time_steps"])

    rng = np.random.default_rng(args.seed)
    tr_inputs, tr_targets, tr_labels, val_inputs, val_targets, val_labels = split_train_val(
        train_inputs, train_targets, train_labels, 0.1, rng
    )

    device = DEFAULT_DEVICE
    model = BPTTRNN(
        train_inputs.shape[1],
        args.hidden,
        train_targets.shape[1],
        eta=args.lr,
        loss_mode="ce",
        time_normalization=False,
        seed=args.seed,
        device=device,
    )
    gain = float(args.gain)
    if args.auto_gain:
        gains = [float(x) for x in args.gains.split(",") if x.strip()]
        if not gains:
            raise ValueError("auto_gain enabled but --gains is empty.")
        gain = _scan_gain(args, data, gains)
    model.initialize_weights_with_gain(gain, seed=args.seed)

    step_weights = build_time_weights(time_steps, args.time_weighting)
    best_val_acc = -float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_params = None

    for epoch in range(int(args.epochs)):
        train_batches(
            model,
            tr_inputs,
            tr_targets,
            args.batch_size,
            1,
            args.seed + 10 + epoch,
            step_weights=step_weights,
            epoch_offset=epoch,
        )
        val_loss, val_acc = evaluate_classifier_final_step(
            model,
            val_inputs,
            val_targets,
            val_labels,
            args.batch_size,
        )
        if val_acc > best_val_acc:
            best_val_acc = float(val_acc)
            best_val_loss = float(val_loss)
            best_epoch = epoch + 1
            best_params = extract_params(model)

    if best_params is not None:
        load_params(model, best_params)
    test_loss, test_acc = evaluate_classifier_final_step(
        model,
        test_inputs,
        test_targets,
        test_labels,
        args.batch_size,
    )

    train_summary = {
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "test_acc": float(test_acc),
        "test_loss": float(test_loss),
        "gain_used": float(gain),
    }
    data_bundle = {
        "task_label": data["task_label"],
        "test_inputs": test_inputs,
        "test_targets": test_targets,
        "val_inputs": val_inputs,
        "val_targets": val_targets,
        "train_inputs": tr_inputs,
        "train_targets": tr_targets,
    }
    return model, train_summary, data_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-level IID diagnostics on Row-MNIST (true gradients)")
    parser.add_argument("--task", type=str, choices=["row_mnist", "uci_har"], default="row_mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=20000)
    parser.add_argument("--test-limit", type=int, default=2000)
    parser.add_argument("--gain", type=float, default=0.533)
    parser.add_argument("--auto-gain", action="store_true")
    parser.add_argument("--gains", type=str, default="0.2,0.4,0.6,0.8,1.0,1.2")
    parser.add_argument("--scan-epochs", type=int, default=5)
    parser.add_argument("--time-weighting", type=str, choices=["none", "final", "late"], default="none")

    parser.add_argument("--probe-batches", type=int, default=40)
    parser.add_argument("--probe-batch-size", type=int, default=64)
    parser.add_argument("--probe-split", type=str, choices=["train", "val", "test"], default="test")

    parser.add_argument("--error-lp-rho", type=float, default=0.0)
    parser.add_argument("--ar-window", type=int, default=8)

    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--har-npz", type=str, default=None)
    parser.add_argument("--har-root", type=str, default=None)

    args = parser.parse_args()

    stamp = _timestamp()
    if args.out_dir is not None:
        out_dir = Path(str(args.out_dir))
        if out_dir.exists() and not bool(args.overwrite):
            raise SystemExit(f"[OUT] {out_dir} exists; pass --overwrite to write into it.")
        _ensure_dir(out_dir)
    else:
        out_dir = Path("paper_figure") / f"stage6_task_iid_{stamp}"
        _ensure_dir(out_dir)
    print(f"[OUT] {out_dir}")

    model, train_summary, data_bundle = _train_task_bptt(args)

    if args.probe_split == "train":
        inputs = data_bundle["train_inputs"]
        targets = data_bundle["train_targets"]
    elif args.probe_split == "val":
        inputs = data_bundle["val_inputs"]
        targets = data_bundle["val_targets"]
    else:
        inputs = data_bundle["test_inputs"]
        targets = data_bundle["test_targets"]

    rng = np.random.default_rng(args.seed + 999)
    batches = _sample_batches(
        inputs,
        targets,
        batch_size=int(args.probe_batch_size),
        num_batches=int(args.probe_batches),
        rng=rng,
    )

    rows: list[dict[str, float]] = []
    for batch_inputs, batch_targets in batches:
        rows.append(
            _compute_batch_metrics(
                model,
                batch_inputs,
                batch_targets,
                error_lp_rho=float(args.error_lp_rho),
                ar_window=int(args.ar_window),
            )
        )

    summary = _aggregate_metrics(rows)
    results = {
        "train_summary": train_summary,
        "config": {
            "task": str(args.task),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "hidden": int(args.hidden),
            "lr": float(args.lr),
            "seed": int(args.seed),
            "train_limit": int(args.train_limit),
            "test_limit": int(args.test_limit),
            "gain": float(args.gain),
            "auto_gain": bool(args.auto_gain),
            "gains": str(args.gains),
            "scan_epochs": int(args.scan_epochs),
            "time_weighting": str(args.time_weighting),
            "probe_batches": int(args.probe_batches),
            "probe_batch_size": int(args.probe_batch_size),
            "probe_split": str(args.probe_split),
            "error_lp_rho": float(args.error_lp_rho),
            "ar_window": int(args.ar_window),
        },
        "metrics": rows,
        "summary": summary,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[SUMMARY]", summary)


if __name__ == "__main__":
    main()
