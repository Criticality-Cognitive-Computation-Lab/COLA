"""Unified reviewer-facing suite for periodic tasks and local-credit diagnostics."""

# [Module Guide]
# - Imports And Dependencies: line 16
# - Runtime Setup And Shared Configuration: line 30
# - Functions And Task Logic: line 119
# - Command-Line Entry Point: line 572
# - Function `parse_args`: line 121
# - Function `run_task`: line 382
# - Function `main`: line 531
# - __main__ guard: line 574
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

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hypothesis_validation.stage4.common import (  # noqa: E402
    DEFAULT_DEVICE,
    build_bptt_model,
    build_scalar_cola_model,
    ensure_dir,
    evaluate_oracle_delta_fit,
    evaluate_scalar_model,
    evaluate_regression_mse,
    timestamp,
    train_batches,
    train_local_rule_batches,
)
from hypothesis_validation.stage4.period3_ar1_task_suite import (  # noqa: E402
    evaluate_model_family,
    generate_periodic_variant,
    parse_gain_grid,
    scan_model_gain,
    split_train_val_sequences,
)
from hypothesis_validation.stage4.trace_models import OscillatorTraceCOLARNN  # noqa: E402


PATTERN_BASES: dict[str, tuple[float, ...]] = {
    "p3_ternary_10m1_mixed": (1.0, 0.0, -1.0),
    "p3_step_11m1_mixed": (1.0, 1.0, -1.0),
}

TASK_SPECS: dict[str, dict[str, Any]] = {
    "p3_cosine_mixed": {
        "kind": "cosine",
        "period": 3,
        "variant": "mixed",
        "label": "period-3 cosine mixed",
        "description": "Original mixed period-3 cosine task with random phase and fast target.",
    },
    "p3_cosine_fixed_phase0": {
        "kind": "cosine",
        "period": 3,
        "variant": "fixed_phase0",
        "label": "period-3 cosine fixed_phase0",
        "description": "Same period-3 cosine rollout with phase fixed to 0; isolates phase mixing.",
    },
    "p3_cosine_lowpass": {
        "kind": "cosine",
        "period": 3,
        "variant": "lowpass",
        "label": "period-3 cosine lowpass",
        "description": "Same period-3 cosine rollout with low-pass filtered targets; isolates high-frequency forcing.",
    },
    "p3_ternary_10m1_mixed": {
        "kind": "pattern",
        "period": 3,
        "variant": "mixed",
        "pattern": PATTERN_BASES["p3_ternary_10m1_mixed"],
        "label": "period-3 ternary [1, 0, -1] mixed",
        "description": "Fast three-level period-3 rollout under mixed phase.",
    },
    "p3_step_11m1_mixed": {
        "kind": "pattern",
        "period": 3,
        "variant": "mixed",
        "pattern": PATTERN_BASES["p3_step_11m1_mixed"],
        "label": "period-3 step [1, 1, -1] mixed",
        "description": "Fast step-like period-3 rollout under mixed phase.",
    },
    "p4_cosine_mixed": {
        "kind": "cosine",
        "period": 4,
        "variant": "mixed",
        "label": "period-4 cosine mixed",
        "description": "Higher-period cosine rollout; ideal complex rotation is 90 degrees.",
    },
    "p5_cosine_mixed": {
        "kind": "cosine",
        "period": 5,
        "variant": "mixed",
        "label": "period-5 cosine mixed",
        "description": "Higher-period cosine rollout; ideal complex rotation is 72 degrees.",
    },
}


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reviewer-facing periodic task suite.")
    parser.add_argument(
        "--tasks",
        type=str,
        default="p3_cosine_mixed,p3_cosine_fixed_phase0,p3_cosine_lowpass,p3_ternary_10m1_mixed,p3_step_11m1_mixed,p4_cosine_mixed,p5_cosine_mixed",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--warm-start-epochs", type=int, default=8)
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
    parser.add_argument("--probe-batch", type=int, default=128)
    parser.add_argument("--cola-alpha-rho", type=float, default=0.995)
    parser.add_argument("--cola-lambda-window", type=int, default=50)
    parser.add_argument("--trace-coeff-rho", type=float, default=0.995)
    parser.add_argument("--trace-rho-max", type=float, default=0.99)
    parser.add_argument("--trace-lambda-cap", type=float, default=0.99)
    parser.add_argument("--trace-denom-floor", type=float, default=0.001)
    parser.add_argument("--trace-residual-gate", type=float, default=1.0)
    parser.add_argument("--runtime-opt", choices=["none", "tf32", "compile", "cuda_graph"], default="none")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--progress", action="store_true")
    return parser.parse_args()


def _build_oscillator_model(args: argparse.Namespace, *, seed: int, gain: float) -> OscillatorTraceCOLARNN:
    model = OscillatorTraceCOLARNN(
        input_size=2,
        hidden_size=int(args.hidden),
        output_size=1,
        eta=float(args.lr),
        coeff_rho=float(args.trace_coeff_rho),
        trace_rho_max=float(args.trace_rho_max),
        lambda_window=int(args.cola_lambda_window),
        lambda_cap=float(args.trace_lambda_cap),
        denom_floor=float(args.trace_denom_floor),
        loss_mode="mse",
        seed=int(seed),
        device=str(DEFAULT_DEVICE),
        residual_gate=float(args.trace_residual_gate),
        freeze_loop_gain=False,
    )
    model.initialize_weights_with_gain(float(gain), seed=int(seed))
    return model


def _build_oscillator_warm(args: argparse.Namespace, *, seed: int, source_model: Any) -> OscillatorTraceCOLARNN:
    model = OscillatorTraceCOLARNN(
        input_size=2,
        hidden_size=int(args.hidden),
        output_size=1,
        eta=float(args.lr) * 0.5,
        coeff_rho=float(args.trace_coeff_rho),
        trace_rho_max=float(args.trace_rho_max),
        lambda_window=int(args.cola_lambda_window),
        lambda_cap=float(args.trace_lambda_cap),
        denom_floor=float(args.trace_denom_floor),
        loss_mode="mse",
        seed=int(seed),
        device=str(DEFAULT_DEVICE),
        residual_gate=float(args.trace_residual_gate),
        freeze_loop_gain=False,
    )
    model.copy_from_scalar_model(source_model, reset_trace=True)
    return model


def _scan_local_model_gain(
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
    for gain in np.asarray(gains, dtype=np.float32):
        model = build_fn(args, seed=int(base_seed), gain=float(gain))
        train_local_rule_batches(
            model,
            train_inputs,
            train_targets,
            batch_size=int(args.batch_size),
            epochs=int(scan_epochs),
            seed=int(base_seed + 1),
            progress_prefix=f"[OSC-SCAN g={float(gain):.3f}]",
            progress=bool(args.progress),
        )
        val_mse = float(evaluate_regression_mse(model, val_inputs, val_targets, batch_size=int(args.batch_size)))
        rows.append({"gain": float(gain), "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            best_gain = float(gain)
    return {"selected_gain": best_gain, "best_val_mse": best_val, "rows": rows}


def _generate_pattern_task(
    *,
    num_samples: int,
    seq_len: int,
    pattern: tuple[float, ...],
    variant: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    period = len(pattern)
    num_samples = int(num_samples)
    seq_len = int(seq_len)
    amplitudes = rng.uniform(1.0, 1.0, size=(num_samples,)).astype(np.float32)
    if str(variant) == "fixed_phase0":
        phases = np.zeros((num_samples,), dtype=np.int64)
    else:
        phases = rng.integers(0, int(period), size=(num_samples,), dtype=np.int64)

    angles = (2.0 * np.pi * phases.astype(np.float32)) / float(period)
    inputs = np.zeros((num_samples, 2, seq_len), dtype=np.float32)
    inputs[:, 0, 0] = amplitudes * np.cos(angles)
    inputs[:, 1, 0] = amplitudes * np.sin(angles)

    base = np.asarray(pattern, dtype=np.float32)
    targets = np.zeros((num_samples, seq_len), dtype=np.float32)
    for n in range(num_samples):
        phase = int(phases[n])
        for t in range(seq_len):
            targets[n, t] = base[(phase + t) % period]
    targets = (amplitudes[:, None] * targets)[:, None, :]
    return inputs, targets.astype(np.float32), phases


def _generate_task_data(task_id: str, spec: dict[str, Any], args: argparse.Namespace, *, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    if str(spec["kind"]) == "cosine":
        train_inputs, train_targets, train_phases = generate_periodic_variant(
            int(args.train_samples),
            int(args.seq_len),
            int(spec["period"]),
            rng,
            variant=str(spec["variant"]),
            lowpass_beta=float(args.lowpass_beta),
        )
        test_inputs, test_targets, test_phases = generate_periodic_variant(
            int(args.test_samples),
            int(args.seq_len),
            int(spec["period"]),
            rng,
            variant=str(spec["variant"]),
            lowpass_beta=float(args.lowpass_beta),
        )
    elif str(spec["kind"]) == "pattern":
        train_inputs, train_targets, train_phases = _generate_pattern_task(
            num_samples=int(args.train_samples),
            seq_len=int(args.seq_len),
            pattern=tuple(spec["pattern"]),
            variant=str(spec["variant"]),
            rng=rng,
        )
        test_inputs, test_targets, test_phases = _generate_pattern_task(
            num_samples=int(args.test_samples),
            seq_len=int(args.seq_len),
            pattern=tuple(spec["pattern"]),
            variant=str(spec["variant"]),
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported task kind: {spec['kind']}")
    return train_inputs, train_targets, train_phases, test_inputs, test_targets, test_phases


def _zero_baseline_mse(targets: np.ndarray) -> float:
    arr = np.asarray(targets, dtype=np.float64)
    return float(np.mean(arr * arr))


def _evaluate_bptt_bundle(
    model: Any,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    test_phases: np.ndarray,
    *,
    batch_size: int,
    probe_batch: int,
    period: int,
) -> dict[str, Any]:
    family = evaluate_model_family("bptt", model, test_inputs, test_targets, test_phases, batch_size=int(batch_size), period=int(period))
    trace = {"label": "bptt", "test_mse": float(family["test_mse"])}
    trace.update(evaluate_oracle_delta_fit(model, test_inputs, test_targets, probe_batch=int(probe_batch)))
    family["trace_summary"] = trace
    return family


def _evaluate_scalar_bundle(
    model: Any,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    test_phases: np.ndarray,
    *,
    batch_size: int,
    probe_batch: int,
    period: int,
) -> dict[str, Any]:
    family = evaluate_model_family("scalar_cola", model, test_inputs, test_targets, test_phases, batch_size=int(batch_size), period=int(period))
    family["trace_summary"] = evaluate_scalar_model("scalar_cola", model, test_inputs, test_targets, batch_size=int(batch_size), probe_batch=int(probe_batch))
    return family


def _evaluate_oscillator_bundle(
    model: OscillatorTraceCOLARNN,
    label: str,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    test_phases: np.ndarray,
    *,
    batch_size: int,
    probe_batch: int,
    period: int,
) -> dict[str, Any]:
    family = evaluate_model_family(str(label), model, test_inputs, test_targets, test_phases, batch_size=int(batch_size), period=int(period))
    family["trace_summary"] = model.evaluate_model(str(label), test_inputs, test_targets, batch_size=int(batch_size), probe_batch=int(probe_batch))
    return family


def _summary_row(task_id: str, spec: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    scalar = payload["scalar_cola"]
    bptt = payload["bptt"]
    osc = payload["oscillator_cola"]
    osc_warm = payload["oscillator_cola_warm"]
    return {
        "task_id": task_id,
        "label": str(spec["label"]),
        "period": int(spec["period"]),
        "kind": str(spec["kind"]),
        "variant": str(spec["variant"]),
        "zero_baseline_mse": float(payload["zero_baseline_mse"]),
        "scalar_mse": float(scalar["test_mse"]),
        "bptt_mse": float(bptt["test_mse"]),
        "oscillator_mse": float(osc["test_mse"]),
        "oscillator_warm_mse": float(osc_warm["test_mse"]),
        "scalar_global_r2": float(scalar["global_ar1"]["r2_weighted_mean"]),
        "bptt_global_r2": float(bptt["global_ar1"]["r2_weighted_mean"]),
        "oscillator_global_r2": float(osc["global_ar1"]["r2_weighted_mean"]),
        "oscillator_trace_r2": float(osc["trace_summary"]["trace_fit_r2_mean"]),
        "oscillator_complex_frac": float(osc["trace_summary"]["complex_frac"]),
        "oscillator_omega_deg": float(osc["trace_summary"]["omega_deg_median"]),
    }


def run_task(task_id: str, spec: dict[str, Any], args: argparse.Namespace, *, task_index: int) -> dict[str, Any]:
    base_seed = int(args.seed) + 1000 * task_index + 6000
    train_inputs, train_targets, train_phases, test_inputs, test_targets, test_phases = _generate_task_data(task_id, spec, args, seed=base_seed)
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
    oscillator_scan = _scan_local_model_gain(
        _build_oscillator_model,
        args,
        scan_train_inputs,
        scan_train_targets,
        val_inputs,
        val_targets,
        base_seed=base_seed + 35,
        gains=gains,
        scan_epochs=int(args.scan_epochs),
    )

    scalar = build_scalar_cola_model(args, seed=base_seed, gain=float(scalar_scan["selected_gain"]))
    bptt = build_bptt_model(args, seed=base_seed, gain=float(bptt_scan["selected_gain"]))
    oscillator = _build_oscillator_model(args, seed=base_seed, gain=float(oscillator_scan["selected_gain"]))

    train_batches(
        scalar,
        train_inputs,
        train_targets,
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=base_seed + 51,
        progress=bool(args.progress),
        progress_prefix=f"[scalar {task_id}]",
    )
    train_batches(
        bptt,
        train_inputs,
        train_targets,
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=base_seed + 51,
        progress=bool(args.progress),
        progress_prefix=f"[bptt {task_id}]",
    )
    train_local_rule_batches(
        oscillator,
        train_inputs,
        train_targets,
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=base_seed + 51,
        progress_prefix=f"[oscillator {task_id}]",
        progress=bool(args.progress),
    )

    oscillator_warm = _build_oscillator_warm(args, seed=base_seed + 73, source_model=scalar)
    train_local_rule_batches(
        oscillator_warm,
        train_inputs,
        train_targets,
        batch_size=int(args.batch_size),
        epochs=int(args.warm_start_epochs),
        seed=base_seed + 81,
        progress_prefix=f"[oscillator-warm {task_id}]",
        progress=bool(args.progress),
    )

    payload = {
        "task_id": task_id,
        "label": str(spec["label"]),
        "description": str(spec["description"]),
        "kind": str(spec["kind"]),
        "variant": str(spec["variant"]),
        "period": int(spec["period"]),
        "pattern_values": list(spec["pattern"]) if "pattern" in spec else None,
        "lowpass_beta": float(args.lowpass_beta) if str(spec["variant"]) == "lowpass" else None,
        "zero_baseline_mse": _zero_baseline_mse(test_targets),
        "scalar_gain_scan": scalar_scan,
        "bptt_gain_scan": bptt_scan,
        "oscillator_gain_scan": oscillator_scan,
        "scalar_cola": _evaluate_scalar_bundle(
            scalar,
            test_inputs,
            test_targets,
            test_phases,
            batch_size=int(args.batch_size),
            probe_batch=int(args.probe_batch),
            period=int(spec["period"]),
        ),
        "bptt": _evaluate_bptt_bundle(
            bptt,
            test_inputs,
            test_targets,
            test_phases,
            batch_size=int(args.batch_size),
            probe_batch=int(args.probe_batch),
            period=int(spec["period"]),
        ),
        "oscillator_cola": _evaluate_oscillator_bundle(
            oscillator,
            "oscillator_cola",
            test_inputs,
            test_targets,
            test_phases,
            batch_size=int(args.batch_size),
            probe_batch=int(args.probe_batch),
            period=int(spec["period"]),
        ),
        "oscillator_cola_warm": _evaluate_oscillator_bundle(
            oscillator_warm,
            "oscillator_cola_warm",
            test_inputs,
            test_targets,
            test_phases,
            batch_size=int(args.batch_size),
            probe_batch=int(args.probe_batch),
            period=int(spec["period"]),
        ),
    }
    payload["summary"] = _summary_row(task_id, spec, payload)
    return payload


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (Path("runs") / "stage4_periodic_reviewer_suite" / timestamp())
    ensure_dir(out_dir)

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    task_ids = [token.strip() for token in str(args.tasks).split(",") if token.strip()]
    if not task_ids:
        raise ValueError("No tasks selected.")
    unknown = [task_id for task_id in task_ids if task_id not in TASK_SPECS]
    if unknown:
        raise ValueError(f"Unknown task ids: {unknown}")

    results: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for task_index, task_id in enumerate(task_ids):
        spec = TASK_SPECS[task_id]
        payload = run_task(task_id, spec, args, task_index=task_index)
        results.append(payload)
        summary_rows.append(payload["summary"])

    summary_rows.sort(key=lambda row: float(row["scalar_mse"]))
    payload = {
        "timestamp": timestamp(),
        "device": str(DEFAULT_DEVICE),
        "args": vars(args),
        "task_ids": task_ids,
        "results": results,
        "summary": summary_rows,
    }
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved to {out_path}")
    return 0


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    raise SystemExit(main())
