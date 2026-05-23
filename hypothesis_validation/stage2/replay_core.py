# [Module Guide]
# - Imports And Dependencies: line 12
# - Classes And Data Containers: line 77
# - Functions And Task Logic: line 97
# - Class `LoadedTaskBundle`: line 79
# - Class `CheckpointRef`: line 88
# - Function `evaluate_bundle_metric`: line 743
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hypothesis_validation.stage2.export_utils import restore_model_checkpoint
from hypothesis_validation.stage1.probe_core import compute_delta_true
from hypothesis_validation.stage3.lambda_temporal_diagnostics import (
    _compute_ar1_short_window,
    _effective_rank_from_svals,
    _lambda_self_consistency,
    _spectral_radius,
)
from Compare_RNN.task.common.sequence_core import (
    BPTTRNN,
    DEFAULT_DEVICE,
    EPROP_FEEDBACK,
    EPROP_SEED,
    FPTT_LAMBDA,
    FPTT_ORACLE_MOMENTUM,
    FPTT_PARTS,
    SNAP_LEVEL,
    UORO_EPSILON_PERTURBATION,
    UORO_EPSILON_STABILITY,
    StandardEPropRNN,
    StrictFPTTClassifier,
    StrictFPTTRegressor,
    TorchCOLARNN,
    TorchSnApRNN,
    TorchUORORNN,
    batch_iterator,
    build_time_weights,
    build_char_vocab,
    build_lm_lyapunov_driver,
    build_repeated_targets,
    build_lyapunov_driver,
    calculate_lyapunov_exponent_numpy,
    encode_text,
    evaluate_classifier_final_step,
    evaluate_language_model,
    evaluate_regression_mse,
    evaluate_regression_mse_rollout,
    generate_lorenz_sequences,
    load_mnist_images,
    load_row_cifar10_sequences,
    load_uci_har_sequences,
    load_uci_har_subject_ids,
    normalize_method_name,
    resolve_device,
    try_load_ptb_text,
)
from Compare_RNN.task.common.lstm_cells import TorchBPTTLSTM, TorchCOLALSTM


@dataclass(frozen=True)

# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class LoadedTaskBundle:
    task_id: str
    task_name: str
    task_type: str
    run_config: dict[str, Any]
    data: dict[str, Any]


@dataclass(frozen=True)
class CheckpointRef:
    method: str
    label: str
    epoch: int
    requested_fraction: float
    path: Path


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def to_numpy(value: Any, *, dtype: np.dtype = np.float64) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().to(dtype=torch.float64).numpy().astype(dtype, copy=False)
    return np.asarray(value, dtype=dtype)


def scalar_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def metric_higher_is_better(metric_label: str) -> bool:
    token = str(metric_label).strip().lower()
    return "acc" in token or "accuracy" in token


def checkpoint_label(requested_fraction: float) -> str:
    if abs(float(requested_fraction)) < 1e-9:
        return "epoch0"
    return f"pct{int(round(float(requested_fraction) * 100.0)):03d}"


def flatten_time_matrix(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T, H, B), got {arr.shape}")
    return np.transpose(arr, (0, 2, 1)).reshape(arr.shape[0] * arr.shape[2], arr.shape[1])


def softmax_columns(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / (np.sum(exp_logits, axis=0, keepdims=True) + 1e-12)


def cosine_similarity(true_value: np.ndarray, pred_value: np.ndarray) -> float:
    a = np.asarray(true_value, dtype=np.float64).reshape(-1)
    b = np.asarray(pred_value, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def relative_error(true_value: np.ndarray, pred_value: np.ndarray) -> float:
    target = np.asarray(true_value, dtype=np.float64)
    pred = np.asarray(pred_value, dtype=np.float64)
    denom = float(np.linalg.norm(target) + 1e-12)
    return float(np.linalg.norm(pred - target) / denom)


def r2_score(true_value: np.ndarray, pred_value: np.ndarray) -> float:
    target = np.asarray(true_value, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred_value, dtype=np.float64).reshape(-1)
    denom = float(np.var(target) + 1e-12)
    return float(1.0 - np.mean((target - pred) ** 2) / denom)


def evr_from_matrix(matrix: np.ndarray, top_k: int) -> float:
    X = flatten_time_matrix(matrix)
    if X.size == 0:
        return float("nan")
    _u, svals, _vt = np.linalg.svd(X, full_matrices=False)
    power = svals**2
    denom = float(np.sum(power) + 1e-12)
    return float(np.sum(power[: max(1, int(top_k))]) / denom)


def effective_rank(matrix: np.ndarray) -> float:
    X = flatten_time_matrix(matrix)
    if X.size == 0:
        return float("nan")
    _u, svals, _vt = np.linalg.svd(X, full_matrices=False)
    return float(_effective_rank_from_svals(svals))


def truncated_rank_r2(matrix: np.ndarray, top_k: int) -> float:
    X = flatten_time_matrix(matrix)
    if X.size == 0:
        return float("nan")
    X = np.asarray(X, dtype=np.float64)
    center = np.mean(X, axis=0, keepdims=True)
    X_centered = X - center
    denom = float(np.sum(X_centered**2) + 1e-12)
    if denom <= 1e-12:
        return float("nan")
    _u, svals, vt = np.linalg.svd(X_centered, full_matrices=False)
    k = max(1, min(int(top_k), int(svals.size)))
    if k <= 0:
        return float("nan")
    X_hat = (X_centered @ vt[:k].T) @ vt[:k]
    resid = X_centered - X_hat
    return float(1.0 - np.sum(resid**2) / denom)


def temporal_ar1_r2(matrix: np.ndarray) -> float:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 2:
        return float("nan")
    prev = np.transpose(arr[:-1], (1, 0, 2)).reshape(arr.shape[1], -1)
    curr = np.transpose(arr[1:], (1, 0, 2)).reshape(arr.shape[1], -1)
    total_sse = 0.0
    total_sst = 0.0
    for idx in range(prev.shape[0]):
        x = prev[idx]
        y = curr[idx]
        if x.size == 0 or y.size == 0:
            continue
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        x_centered = x - x_mean
        y_centered = y - y_mean
        denom = float(np.sum(x_centered**2))
        slope = 0.0 if denom <= 1e-12 else float(np.sum(x_centered * y_centered) / denom)
        intercept = y_mean - slope * x_mean
        pred = intercept + slope * x
        total_sse += float(np.sum((y - pred) ** 2))
        total_sst += float(np.sum((y - y_mean) ** 2))
    if total_sst <= 1e-12:
        return float("nan")
    return float(1.0 - total_sse / total_sst)


def mean_hidden_ar1_r2(states: np.ndarray, window: int = 16) -> float:
    h_bar = np.mean(np.asarray(states, dtype=np.float64), axis=2)
    _alpha, _rel, r2 = _compute_ar1_short_window(h_bar, max(2, int(window)), with_bias=True)
    return float(r2)


def resolve_checkpoint(manifest: dict[str, Any], method: str, label: str | None) -> CheckpointRef:
    method_meta = (manifest.get("methods") or {}).get(method)
    if method_meta is None:
        raise KeyError(f"Method not found in manifest: {method}")
    checkpoints = list(method_meta.get("checkpoints") or [])
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints recorded for method={method}")
    chosen = None
    if label is None or label == "latest":
        chosen = max(checkpoints, key=lambda row: (int(row.get("epoch", 0)), float(row.get("requested_fraction", 0.0))))
    else:
        for row in checkpoints:
            if checkpoint_label(float(row.get("requested_fraction", 0.0))) == label:
                chosen = row
                break
    if chosen is None:
        raise FileNotFoundError(f"Checkpoint label={label!r} not found for method={method}")
    path = Path(str(chosen["path"]))
    if not path.is_absolute():
        candidate = path.resolve()
        if candidate.exists():
            path = candidate
        else:
            path = (Path(manifest["_seed_dir"]) / path).resolve()
    return CheckpointRef(
        method=method,
        label=checkpoint_label(float(chosen.get("requested_fraction", 0.0))),
        epoch=int(chosen.get("epoch", 0)),
        requested_fraction=float(chosen.get("requested_fraction", 0.0)),
        path=path,
    )


def _load_row_mnist_sequences(run_config: dict[str, Any]) -> dict[str, Any]:
    args = dict(run_config.get("args") or {})
    train_images, train_labels, test_images, test_labels = load_mnist_images(
        train_limit=args.get("train_limit"),
        test_limit=args.get("test_limit"),
    )
    train_inputs = np.transpose(train_images, (0, 2, 1)).astype(np.float32)
    test_inputs = np.transpose(test_images, (0, 2, 1)).astype(np.float32)
    time_steps = int(train_inputs.shape[2])
    return {
        "train_inputs": train_inputs,
        "train_targets": build_repeated_targets(train_labels, 10, time_steps),
        "train_labels": train_labels.astype(np.int64),
        "test_inputs": test_inputs,
        "test_targets": build_repeated_targets(test_labels, 10, time_steps),
        "test_labels": test_labels.astype(np.int64),
    }


def _load_adding_task(run_config: dict[str, Any]) -> dict[str, Any]:
    from Compare_RNN.task.regression.adding_task import generate_adding_task

    args = dict(run_config.get("args") or {})
    rng = np.random.default_rng(int(run_config.get("seed", 0)))
    train_inputs, train_targets = generate_adding_task(int(args["train_samples"]), int(args["seq_len"]), rng)
    test_inputs, test_targets = generate_adding_task(int(args["test_samples"]), int(args["seq_len"]), rng)
    return {
        "train_inputs": train_inputs,
        "train_targets": train_targets,
        "test_inputs": test_inputs,
        "test_targets": test_targets,
    }


def _load_lorenz_image(run_config: dict[str, Any]) -> dict[str, Any]:
    args = dict(run_config.get("args") or {})
    total = int(args["train_samples"]) + int(args["test_samples"])
    inputs, targets = generate_lorenz_sequences(
        num_samples=total,
        seq_len=int(args["seq_len"]),
        frame_h=int(args["frame_h"]),
        frame_w=int(args["frame_w"]),
        dt=float(args["dt"]),
        sigma=float(args["sigma"]),
        rho=float(args["rho"]),
        beta=float(args["beta"]),
        warmup=int(args["warmup"]),
        seed=int(run_config.get("seed", 0)),
        blur_sigma=float(args["blur_sigma"]),
    )
    n_train = int(args["train_samples"])
    return {
        "train_inputs": inputs[:n_train],
        "train_targets": targets[:n_train],
        "test_inputs": inputs[n_train:],
        "test_targets": targets[n_train:],
    }


def _load_char_lm(run_config: dict[str, Any], *, wikitext: bool) -> dict[str, Any]:
    args = dict(run_config.get("args") or {})
    if wikitext:
        from Compare_RNN.task.lm.wikitext2_char import try_load_wikitext2_raw

        train_text, valid_text, test_text = try_load_wikitext2_raw(args.get("wikitext_path"))
    else:
        train_text, valid_text, test_text = try_load_ptb_text(args.get("ptb_path"))
    stoi, _itos = build_char_vocab(train_text)
    train_ids = encode_text(train_text, stoi)
    valid_ids = encode_text(valid_text, stoi)
    test_ids = encode_text(test_text, stoi)
    max_chars = args.get("ptb_max_chars")
    if max_chars not in (None, ""):
        max_chars_i = int(max_chars)
        train_ids = train_ids[:max_chars_i]
        valid_ids = valid_ids[:max_chars_i]
        test_ids = test_ids[:max_chars_i]
    return {
        "train_data": train_ids,
        "valid_data": valid_ids,
        "test_data": test_ids,
        "vocab_size": int(len(stoi)),
    }


def load_task_bundle_from_manifest(manifest_path: str | Path) -> LoadedTaskBundle:
    manifest = read_json(manifest_path)
    run_config = dict(manifest.get("run_config") or {})
    task_id = str(manifest.get("task_id") or run_config.get("task_id") or "")
    task_type = str(run_config.get("task_type") or "")
    task_name = str(manifest.get("task_name") or run_config.get("task_name") or task_id)
    args = dict(run_config.get("args") or {})

    if task_id == "uci_har":
        data = {}
        train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels = load_uci_har_sequences(
            npz_path=args.get("har_npz"),
            train_limit=args.get("train_limit"),
            test_limit=args.get("test_limit"),
            root=args.get("har_root"),
        )
        train_groups, test_groups = load_uci_har_subject_ids(
            npz_path=args.get("har_npz"),
            train_limit=args.get("train_limit"),
            test_limit=args.get("test_limit"),
            root=args.get("har_root"),
        )
        data.update(
            {
                "train_inputs": train_inputs,
                "train_targets": train_targets,
                "train_labels": train_labels,
                "train_groups": train_groups,
                "test_inputs": test_inputs,
                "test_targets": test_targets,
                "test_labels": test_labels,
                "test_groups": test_groups,
            }
        )
    elif task_id == "row_mnist":
        data = _load_row_mnist_sequences(run_config)
    elif task_id == "row_cifar10":
        train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels = load_row_cifar10_sequences(
            train_limit=args.get("train_limit"),
            test_limit=args.get("test_limit"),
        )
        data = {
            "train_inputs": train_inputs,
            "train_targets": train_targets,
            "train_labels": train_labels,
            "test_inputs": test_inputs,
            "test_targets": test_targets,
            "test_labels": test_labels,
        }
    elif task_id == "adding_task":
        data = _load_adding_task(run_config)
    elif task_id == "lorenz_image":
        data = _load_lorenz_image(run_config)
    elif task_id == "ptb_char":
        data = _load_char_lm(run_config, wikitext=False)
    elif task_id == "wikitext2_char":
        data = _load_char_lm(run_config, wikitext=True)
    else:
        raise ValueError(f"Unsupported task_id for replay analysis: {task_id}")

    return LoadedTaskBundle(
        task_id=task_id,
        task_name=task_name,
        task_type=task_type,
        run_config=run_config,
        data=data,
    )


def build_model_from_run_config(run_config: dict[str, Any], method: str, device: torch.device | str | None = None) -> Any:
    task_type = str(run_config.get("task_type") or "")
    input_size = int(run_config.get("input_size") or run_config.get("vocab_size") or 0)
    hidden = int(run_config["hidden"])
    output_size = int(run_config.get("output_size") or run_config.get("vocab_size") or 0)
    lr = float(run_config["lr"])
    runtime_opt = str(run_config.get("runtime_opt") or "none").strip().lower()
    device_obj = resolve_device(device or DEFAULT_DEVICE)
    args = dict(run_config.get("args") or {})
    norm = normalize_method_name(method)
    tbptt_short = int(run_config.get("tbptt_short") or args.get("tbptt_short") or 1)
    tbptt_long = int(run_config.get("tbptt_long") or args.get("tbptt_long") or max(2, min(10, int(run_config.get("time_steps", 10)))))
    cola_lambda_window = int(args.get("cola_lambda_window", 50))
    cola_alpha_rho = float(args.get("cola_alpha_rho", 0.995))
    recurrent_cell = str(run_config.get("recurrent_cell") or args.get("recurrent_cell") or "tanh").strip().lower()
    cola_variant = str(run_config.get("cola_variant") or args.get("lstm_cola_variant") or "gate_local").strip().lower()
    loss_mode = "ce" if task_type in {"classification", "lm"} else "mse"

    if "TBPTT-" in method.upper():
        steps = int(method.upper().split("TBPTT-")[1].split(")")[0])
        if recurrent_cell == "lstm":
            return TorchBPTTLSTM(
                input_size,
                hidden,
                output_size,
                eta=lr,
                loss_mode=loss_mode,
                tbptt_steps=steps,
                time_normalization=(task_type == "regression"),
                seed=int(run_config.get("seed", 0)),
                device=device_obj,
                runtime_opt=runtime_opt,
            )
        return BPTTRNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            loss_mode=loss_mode,
            tbptt_steps=steps,
            time_normalization=(task_type == "regression"),
            seed=int(run_config.get("seed", 0)),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "cola":
        if recurrent_cell == "lstm":
            return TorchCOLALSTM(
                input_size,
                hidden,
                output_size,
                eta=lr,
                lambda_window=cola_lambda_window,
                alpha_rho=cola_alpha_rho,
                loss_mode=loss_mode,
                seed=int(run_config.get("seed", 0)),
                device=device_obj,
                runtime_opt=runtime_opt,
                cola_variant=cola_variant,
            )
        return TorchCOLARNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            lambda_window=cola_lambda_window,
            alpha_rho=cola_alpha_rho,
            loss_mode=loss_mode,
            seed=int(run_config.get("seed", 0)),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "bptt":
        tbptt_steps = None
        if "tbptt" in method.lower() and "TBPTT-" in method.upper():
            tbptt_steps = int(method.upper().split("TBPTT-")[1].split(")")[0])
        if recurrent_cell == "lstm":
            return TorchBPTTLSTM(
                input_size,
                hidden,
                output_size,
                eta=lr,
                loss_mode=loss_mode,
                tbptt_steps=tbptt_steps,
                time_normalization=(task_type == "regression"),
                seed=int(run_config.get("seed", 0)),
                device=device_obj,
                runtime_opt=runtime_opt,
            )
        return BPTTRNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            loss_mode=loss_mode,
            tbptt_steps=tbptt_steps,
            time_normalization=(task_type == "regression"),
            seed=int(run_config.get("seed", 0)),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if recurrent_cell == "lstm":
        raise ValueError(f"Unsupported LSTM replay method: {method}")
    if norm == "eprop":
        return StandardEPropRNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            feedback=EPROP_FEEDBACK,
            seed=EPROP_SEED,
            loss_mode=loss_mode,
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "uoro":
        return TorchUORORNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            loss_mode=loss_mode,
            epsilon_perturbation=UORO_EPSILON_PERTURBATION,
            epsilon_stability=UORO_EPSILON_STABILITY,
            seed=int(run_config.get("seed", 0)),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "snap1":
        return TorchSnApRNN(
            input_size,
            hidden,
            output_size,
            eta=lr,
            loss_mode=loss_mode,
            snap_level=SNAP_LEVEL,
            seed=int(run_config.get("seed", 0)),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "fptt":
        if task_type == "regression":
            return StrictFPTTRegressor(
                input_size,
                hidden,
                output_size,
                eta=lr,
                parts=FPTT_PARTS,
                clip=5.0,
                lmbda=FPTT_LAMBDA,
                device=device_obj,
                runtime_opt=runtime_opt,
            )
        return StrictFPTTClassifier(
            input_size,
            hidden,
            output_size,
            eta=lr,
            parts=FPTT_PARTS,
            clip=5.0,
            lmbda=FPTT_LAMBDA,
            oracle_momentum=FPTT_ORACLE_MOMENTUM,
            label_mode=("all" if task_type == "lm" else "last"),
            oracle_id=(f"{run_config.get('task_id')}_lm" if task_type == "lm" else str(run_config.get("task_id"))),
            use_oracle=(task_type == "classification"),
            device=device_obj,
            runtime_opt=runtime_opt,
        )
    if norm == "tbptt1":
        return build_model_from_run_config(run_config, f"TBPTT-{tbptt_short}", device=device_obj)
    if norm == "tbptt10":
        return build_model_from_run_config(run_config, f"TBPTT-{tbptt_long}", device=device_obj)
    raise ValueError(f"Unsupported method for replay analysis: {method}")


def load_model_from_checkpoint(
    manifest_path: str | Path,
    method: str,
    *,
    checkpoint_label_name: str | None = None,
    device: torch.device | str | None = None,
) -> tuple[dict[str, Any], LoadedTaskBundle, Any, CheckpointRef]:
    manifest = read_json(manifest_path)
    manifest["_seed_dir"] = str(Path(manifest_path).resolve().parent)
    bundle = load_task_bundle_from_manifest(manifest_path)
    ckpt_ref = resolve_checkpoint(manifest, method, checkpoint_label_name)
    payload = torch.load(ckpt_ref.path, map_location=resolve_device(device or DEFAULT_DEVICE))
    model = build_model_from_run_config(bundle.run_config, method, device=device)
    restore_model_checkpoint(model, payload["model_state"])
    if hasattr(model, "reset_state_buffers"):
        model.reset_state_buffers()
    return manifest, bundle, model, ckpt_ref


def sample_eval_sequences(
    bundle: LoadedTaskBundle,
    *,
    num_sequences: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    data = bundle.data
    rows: list[dict[str, Any]] = []
    if bundle.task_type in {"classification", "regression"}:
        test_inputs = np.asarray(data["test_inputs"], dtype=np.float32)
        test_targets = np.asarray(data["test_targets"], dtype=np.float32)
        test_labels = None
        if "test_labels" in data:
            test_labels = np.asarray(data["test_labels"])
        n = int(test_inputs.shape[0])
        if n <= 0:
            return rows
        count = min(max(1, int(num_sequences)), n)
        indices = rng.choice(n, size=count, replace=False)
        for idx in indices.tolist():
            row = {
                "sample_id": int(idx),
                "inputs": test_inputs[idx : idx + 1],
                "targets": test_targets[idx : idx + 1],
            }
            if test_labels is not None:
                row["label"] = int(test_labels[idx])
            rows.append(row)
        return rows

    vocab_size = int(data["vocab_size"])
    test_data = np.asarray(data["test_data"], dtype=np.int64)
    block_size = int(bundle.run_config["block_size"])
    iterator = batch_iterator(test_data, vocab_size, block_size, 1, max(1, int(num_sequences)), rng)
    for sample_id, (inputs, targets) in enumerate(iterator):
        rows.append({"sample_id": int(sample_id), "inputs": np.asarray(inputs, dtype=np.float32), "targets": np.asarray(targets, dtype=np.float32)})
    return rows


def resolve_bundle_eval_config(bundle: LoadedTaskBundle) -> tuple[str, int]:
    if bundle.task_type != "regression":
        return "teacher", 1
    run_config = dict(bundle.run_config or {})
    args = dict(run_config.get("args") or {})
    eval_mode = run_config.get("eval_mode")
    if eval_mode in (None, ""):
        eval_mode = args.get("eval_mode")
    if eval_mode in (None, ""):
        eval_mode = args.get("pred_mode")
    if eval_mode in (None, ""):
        eval_mode = "teacher"
    eval_mode = str(eval_mode).strip().lower()
    if eval_mode in {"autoregressive", "ar"}:
        eval_mode = "rollout"
    if eval_mode not in {"teacher", "rollout"}:
        eval_mode = "teacher"

    warmup = run_config.get("eval_warmup")
    if warmup in (None, ""):
        warmup = args.get("eval_warmup")
    if warmup in (None, ""):
        warmup = args.get("pred_warmup")
    if warmup in (None, ""):
        warmup = 1
    warmup_steps = max(1, int(warmup))
    return eval_mode, warmup_steps


def _subset_rows(data: np.ndarray, limit: int | None) -> np.ndarray:
    arr = np.asarray(data)
    if limit is None or limit <= 0 or arr.shape[0] <= int(limit):
        return arr
    return arr[: int(limit)]


def _assign_parameter_like(current: Any, value: np.ndarray | torch.Tensor) -> None:
    if torch.is_tensor(current):
        tensor = torch.as_tensor(value, dtype=current.dtype, device=current.device)
        restored = tensor.to(device=current.device, dtype=current.dtype)
        with torch.no_grad():
            current.copy_(restored)
        return
    setattr(current, np.asarray(value, dtype=np.float32).copy())


def apply_model_perturbations(
    model: Any,
    *,
    recurrent_gain_scale: float = 1.0,
    readout_mix: float = 0.0,
    perturb_seed: int = 0,
) -> None:
    scale = float(recurrent_gain_scale)
    mix = float(max(0.0, min(1.0, readout_mix)))
    if abs(scale - 1.0) > 1e-12 and hasattr(model, "W_hh"):
        W_hh = to_numpy(getattr(model, "W_hh"), dtype=np.float32)
        _assign_parameter_like(getattr(model, "W_hh"), W_hh * np.float32(scale))
    if mix > 0.0 and hasattr(model, "W_hy"):
        W_hy = to_numpy(getattr(model, "W_hy"), dtype=np.float32)
        rng = np.random.default_rng(int(perturb_seed))
        perm = rng.permutation(W_hy.shape[1])
        mixed = (1.0 - mix) * W_hy + mix * W_hy[:, perm]
        _assign_parameter_like(getattr(model, "W_hy"), mixed.astype(np.float32, copy=False))
    if hasattr(model, "reset_state_buffers"):
        model.reset_state_buffers()


def evaluate_bundle_metric(
    bundle: LoadedTaskBundle,
    model: Any,
    *,
    max_samples: int | None = None,
    lm_eval_steps: int = 64,
) -> dict[str, Any]:
    run_config = dict(bundle.run_config or {})
    batch_size = max(1, int(run_config.get("batch_size", 16)))
    if bundle.task_type == "classification":
        test_inputs = _subset_rows(np.asarray(bundle.data["test_inputs"], dtype=np.float32), max_samples)
        test_targets = _subset_rows(np.asarray(bundle.data["test_targets"], dtype=np.float32), max_samples)
        test_labels = _subset_rows(np.asarray(bundle.data["test_labels"], dtype=np.int64), max_samples)
        loss, acc = evaluate_classifier_final_step(model, test_inputs, test_targets, test_labels, batch_size)
        return {
            "metric_label": "Test Accuracy",
            "metric_name": "accuracy",
            "metric_value": float(acc),
            "loss_value": float(loss),
            "higher_is_better": True,
        }
    if bundle.task_type == "regression":
        eval_mode, eval_warmup = resolve_bundle_eval_config(bundle)
        time_steps = int(bundle.run_config.get("time_steps") or bundle.data["test_inputs"].shape[2])
        step_weights = build_time_weights(time_steps, bundle.run_config.get("time_weighting"))
        test_inputs = _subset_rows(np.asarray(bundle.data["test_inputs"], dtype=np.float32), max_samples)
        test_targets = _subset_rows(np.asarray(bundle.data["test_targets"], dtype=np.float32), max_samples)
        if eval_mode == "rollout":
            metric = evaluate_regression_mse_rollout(
                model,
                test_inputs,
                test_targets,
                batch_size,
                warmup_steps=eval_warmup,
                step_weights=step_weights,
            )
            label = "Test MSE (Rollout)"
        else:
            metric = evaluate_regression_mse(
                model,
                test_inputs,
                test_targets,
                batch_size,
                step_weights=step_weights,
            )
            label = "Test MSE (Teacher)"
        return {
            "metric_label": label,
            "metric_name": "mse",
            "metric_value": float(metric),
            "loss_value": float(metric),
            "higher_is_better": False,
            "eval_mode": eval_mode,
            "eval_warmup": int(eval_warmup),
        }
    vocab_size = int(bundle.data["vocab_size"])
    block_size = int(run_config["block_size"])
    batch = min(batch_size, 8)
    loss = evaluate_language_model(
        model,
        np.asarray(bundle.data["test_data"], dtype=np.int64),
        vocab_size,
        block_size,
        batch,
        max(1, int(lm_eval_steps)),
    )
    return {
        "metric_label": "Test Loss",
        "metric_name": "loss",
        "metric_value": float(loss),
        "loss_value": float(loss),
        "higher_is_better": False,
    }


def _weights_to_numpy(model: Any) -> dict[str, np.ndarray]:
    return {
        "W_hh": to_numpy(model.W_hh),
        "W_xh": to_numpy(model.W_xh),
        "b_h": to_numpy(model.b_h),
        "W_hy": to_numpy(model.W_hy),
        "b_y": to_numpy(model.b_y),
    }


def _is_lstm_block_state_model(model: Any) -> bool:
    return (
        str(getattr(model, "recurrent_kind", "")).strip().lower() == "lstm"
        and str(getattr(model, "cola_variant", "")).strip().lower() == "block_state"
    )


def _lstm_probe_step(
    model: TorchCOLALSTM,
    input_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_prev: torch.Tensor,
) -> dict[str, torch.Tensor]:
    preact_raw = (model.W_hh @ h_prev) + (model.W_xh @ input_t) + model.b_h
    if preact_raw.requires_grad:
        preact = preact_raw
        preact.retain_grad()
    else:
        preact = preact_raw.detach().requires_grad_(True)
    a_i, a_f, a_o, a_g = torch.split(preact, model.hidden_size, dim=0)
    i_t = torch.sigmoid(a_i)
    f_t = torch.sigmoid(a_f)
    o_t = torch.sigmoid(a_o)
    g_t = torch.tanh(a_g)
    c_t = (f_t * c_prev) + (i_t * g_t)
    tanh_c_t = torch.tanh(c_t)
    h_t = o_t * tanh_c_t
    y_hat_t = (model.W_hy @ h_t) + model.b_y
    return {
        "preact": preact,
        "a_i": a_i,
        "a_f": a_f,
        "a_o": a_o,
        "a_g": a_g,
        "i_t": i_t,
        "f_t": f_t,
        "o_t": o_t,
        "g_t": g_t,
        "c_t": c_t,
        "tanh_c_t": tanh_c_t,
        "h_t": h_t,
        "y_hat_t": y_hat_t,
    }


def _stack_grads_or_zeros(grads: list[torch.Tensor | None], refs: list[torch.Tensor]) -> torch.Tensor:
    rows = []
    for idx, grad in enumerate(grads):
        if grad is None:
            rows.append(torch.zeros_like(refs[idx]))
        else:
            rows.append(grad)
    return torch.stack(rows, dim=0)


def _collect_frozen_trace_lstm_block_state(
    model: TorchCOLALSTM,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    loss_mode: str,
    eval_mode: str = "teacher",
    eval_warmup: int = 1,
) -> dict[str, np.ndarray]:
    device = resolve_device(getattr(model, "device", DEFAULT_DEVICE))
    inputs_t = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    targets_t = torch.as_tensor(targets, dtype=torch.float32, device=device)

    batch = int(inputs_t.shape[0])
    time_steps = int(inputs_t.shape[2])
    hidden = int(model.hidden_size)
    output = int(model.output_size)
    use_rollout = str(eval_mode).strip().lower() == "rollout" and int(inputs_t.shape[1]) == output
    warmup_steps = max(1, min(int(eval_warmup), time_steps))

    h_prev = torch.zeros((hidden, batch), dtype=torch.float32, device=device)
    c_prev = torch.zeros((hidden, batch), dtype=torch.float32, device=device)
    prev_output: torch.Tensor | None = None
    total_loss = torch.zeros((), dtype=torch.float32, device=device)

    h_list: list[torch.Tensor] = []
    c_list: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []
    hidden_source_list: list[torch.Tensor] = []
    cell_source_list: list[torch.Tensor] = []
    dh_dh_list: list[torch.Tensor] = []
    dh_dc_list: list[torch.Tensor] = []
    dc_dh_list: list[torch.Tensor] = []
    dc_dc_list: list[torch.Tensor] = []
    slope_i_list: list[torch.Tensor] = []
    slope_f_list: list[torch.Tensor] = []
    slope_o_list: list[torch.Tensor] = []
    slope_g_list: list[torch.Tensor] = []
    gate_source_list: list[torch.Tensor] = []
    preact_refs: list[torch.Tensor] = []

    delta_true_list: list[torch.Tensor | None] = [None] * time_steps
    hidden_true_list: list[torch.Tensor | None] = [None] * time_steps
    cell_true_list: list[torch.Tensor | None] = [None] * time_steps

    for t in range(time_steps):
        if use_rollout and t >= warmup_steps and prev_output is not None:
            input_t = prev_output
        else:
            input_t = inputs_t[:, :, t].T
        target_t = targets_t[:, :, t].T
        step = _lstm_probe_step(model, input_t, h_prev, c_prev)
        preact_refs.append(step["preact"])
        h_list.append(step["h_t"])
        c_list.append(step["c_t"])
        logits_list.append(step["y_hat_t"])

        step["preact"].register_hook(lambda grad, slot=t: delta_true_list.__setitem__(slot, grad.detach()))
        step["h_t"].register_hook(lambda grad, slot=t: hidden_true_list.__setitem__(slot, grad.detach()))
        step["c_t"].register_hook(lambda grad, slot=t: cell_true_list.__setitem__(slot, grad.detach()))

        if loss_mode == "ce":
            dL_dy = torch.softmax(step["y_hat_t"], dim=0) - target_t
            loss_t = -(target_t * torch.log_softmax(step["y_hat_t"], dim=0)).sum(dim=0).mean()
        else:
            dL_dy = step["y_hat_t"] - target_t
            loss_t = 0.5 * torch.sum((step["y_hat_t"] - target_t).square(), dim=0).mean()
        total_loss = total_loss + loss_t

        g_h = model.W_hy.T @ dL_dy
        block = model._compute_state_block_terms(step, c_prev)
        hidden_source = g_h
        cell_source = block["common"] * g_h
        gate_source = torch.cat(
            [
                block["slope_i"] * cell_source,
                block["slope_f"] * cell_source,
                block["slope_o"] * hidden_source,
                block["slope_g"] * cell_source,
            ],
            dim=0,
        )

        hidden_source_list.append(hidden_source.detach())
        cell_source_list.append(cell_source.detach())
        dh_dh_list.append(block["dh_dh_diag"].detach())
        dh_dc_list.append(block["dh_dc_diag"].detach())
        dc_dh_list.append(block["dc_dh_diag"].detach())
        dc_dc_list.append(block["dc_dc"].detach())
        slope_i_list.append(block["slope_i"].detach())
        slope_f_list.append(block["slope_f"].detach())
        slope_o_list.append(block["slope_o"].detach())
        slope_g_list.append(block["slope_g"].detach())
        gate_source_list.append(gate_source.detach())

        if use_rollout:
            prev_output = step["y_hat_t"].detach()
        h_prev = step["h_t"]
        c_prev = step["c_t"]

    total_loss.backward()

    delta_true = _stack_grads_or_zeros(delta_true_list, preact_refs)
    hidden_true = _stack_grads_or_zeros(hidden_true_list, h_list)
    cell_true = _stack_grads_or_zeros(cell_true_list, c_list)
    states = torch.stack(h_list, dim=0)
    cells = torch.stack(c_list, dim=0)
    logits = torch.stack(logits_list, dim=0)
    hidden_source = torch.stack(hidden_source_list, dim=0)
    cell_source = torch.stack(cell_source_list, dim=0)
    dh_dh_diag = torch.stack(dh_dh_list, dim=0)
    dh_dc_diag = torch.stack(dh_dc_list, dim=0)
    dc_dh_diag = torch.stack(dc_dh_list, dim=0)
    dc_dc = torch.stack(dc_dc_list, dim=0)
    slope_i = torch.stack(slope_i_list, dim=0)
    slope_f = torch.stack(slope_f_list, dim=0)
    slope_o = torch.stack(slope_o_list, dim=0)
    slope_g = torch.stack(slope_g_list, dim=0)
    local_source = torch.stack(gate_source_list, dim=0)
    return {
        "replay_kind": "lstm_block_state",
        "states": to_numpy(states),
        "cell_states": to_numpy(cells),
        "logits": to_numpy(logits),
        "g_seq": to_numpy(hidden_source),
        "u_seq": to_numpy(dh_dh_diag),
        "local_source": to_numpy(local_source),
        "delta_true_total": to_numpy(delta_true),
        "delta_true_future": to_numpy(delta_true - local_source),
        "hidden_source": to_numpy(hidden_source),
        "cell_source": to_numpy(cell_source),
        "hidden_credit_true": to_numpy(hidden_true),
        "cell_credit_true": to_numpy(cell_true),
        "dh_dh_diag": to_numpy(dh_dh_diag),
        "dh_dc_diag": to_numpy(dh_dc_diag),
        "dc_dh_diag": to_numpy(dc_dh_diag),
        "dc_dc": to_numpy(dc_dc),
        "slope_i": to_numpy(slope_i),
        "slope_f": to_numpy(slope_f),
        "slope_o": to_numpy(slope_o),
        "slope_g": to_numpy(slope_g),
    }


def collect_frozen_trace(
    model: Any,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    loss_mode: str,
    eval_mode: str = "teacher",
    eval_warmup: int = 1,
) -> dict[str, np.ndarray]:
    if _is_lstm_block_state_model(model):
        return _collect_frozen_trace_lstm_block_state(
            model,
            inputs,
            targets,
            loss_mode=loss_mode,
            eval_mode=eval_mode,
            eval_warmup=eval_warmup,
        )
    weights = _weights_to_numpy(model)
    W_hh = weights["W_hh"]
    W_xh = weights["W_xh"]
    b_h = weights["b_h"]
    W_hy = weights["W_hy"]
    b_y = weights["b_y"]

    batch = int(inputs.shape[0])
    time_steps = int(inputs.shape[2])
    hidden = int(W_hh.shape[0])
    output = int(W_hy.shape[0])
    h_prev = np.zeros((hidden, batch), dtype=np.float64)
    states = np.zeros((time_steps, hidden, batch), dtype=np.float64)
    logits = np.zeros((time_steps, output, batch), dtype=np.float64)
    g_seq = np.zeros((time_steps, hidden, batch), dtype=np.float64)
    u_seq = np.zeros((time_steps, hidden, batch), dtype=np.float64)
    local_source = np.zeros((time_steps, hidden, batch), dtype=np.float64)

    inputs_tm = np.transpose(np.asarray(inputs, dtype=np.float64), (2, 1, 0))
    targets_tm = np.transpose(np.asarray(targets, dtype=np.float64), (2, 1, 0))
    use_rollout = (
        str(eval_mode).strip().lower() == "rollout"
        and int(inputs_tm.shape[1]) == output
    )
    warmup_steps = max(1, min(int(eval_warmup), time_steps))
    prev_output = None
    for t in range(time_steps):
        if use_rollout and t >= warmup_steps and prev_output is not None:
            I_t = prev_output
        else:
            I_t = inputs_tm[t]
        y_t = targets_tm[t]
        h_t = np.tanh((W_hh @ h_prev) + (W_xh @ I_t) + b_h)
        logit_t = (W_hy @ h_t) + b_y
        if loss_mode == "ce":
            dL_dy = softmax_columns(logit_t) - y_t
        else:
            dL_dy = logit_t - y_t
        g_t = W_hy.T @ dL_dy
        u_t = 1.0 - h_t**2
        states[t] = h_t
        logits[t] = logit_t
        g_seq[t] = g_t
        u_seq[t] = u_t
        local_source[t] = u_t * g_t
        if use_rollout:
            prev_output = logit_t
        h_prev = h_t

    delta_true = compute_delta_true(W_hh, u_seq, g_seq)
    return {
        "replay_kind": "tanh_scalar",
        "states": states,
        "logits": logits,
        "g_seq": g_seq,
        "u_seq": u_seq,
        "local_source": local_source,
        "delta_true_total": delta_true,
        "delta_true_future": delta_true - local_source,
    }


def _stabilize_denominator(denominator: np.ndarray, floor: float) -> np.ndarray:
    denom = np.asarray(denominator, dtype=np.float64)
    mask = np.abs(denom) < float(floor)
    if not np.any(mask):
        return denom
    sign = np.sign(denom)
    sign[sign == 0.0] = 1.0
    return np.where(mask, float(floor) * sign, denom)


def build_cola_state_from_model(model: Any) -> dict[str, np.ndarray]:
    hidden = int(model.hidden_size)
    shape = (hidden, 1)
    if _is_lstm_block_state_model(model):
        return {
            "mode": np.array(["lstm_block_state"], dtype=object),
            "hidden_alpha_num": to_numpy(getattr(model, "hidden_alpha_num", np.zeros(shape, dtype=np.float64))),
            "hidden_alpha_den": to_numpy(getattr(model, "hidden_alpha_den", np.zeros(shape, dtype=np.float64))),
            "hidden_alpha_hat": to_numpy(getattr(model, "hidden_alpha_hat", np.zeros(shape, dtype=np.float64))),
            "hidden_loop_a2": to_numpy(getattr(model, "hidden_S_A2", np.zeros(shape, dtype=np.float64))),
            "hidden_loop_ab": to_numpy(getattr(model, "hidden_S_AB", np.zeros(shape, dtype=np.float64))),
            "hidden_loop_gain": to_numpy(getattr(model, "hidden_lambda_vals", np.zeros(shape, dtype=np.float64))),
            "cell_alpha_num": to_numpy(getattr(model, "cell_alpha_num", np.zeros(shape, dtype=np.float64))),
            "cell_alpha_den": to_numpy(getattr(model, "cell_alpha_den", np.zeros(shape, dtype=np.float64))),
            "cell_alpha_hat": to_numpy(getattr(model, "cell_alpha_hat", np.zeros(shape, dtype=np.float64))),
            "cell_loop_a2": to_numpy(getattr(model, "cell_S_A2", np.zeros(shape, dtype=np.float64))),
            "cell_loop_ab": to_numpy(getattr(model, "cell_S_AB", np.zeros(shape, dtype=np.float64))),
            "cell_loop_gain": to_numpy(getattr(model, "cell_lambda_vals", np.zeros(shape, dtype=np.float64))),
        }
    return {
        "mode": np.array(["tanh_scalar"], dtype=object),
        "alpha_num": to_numpy(getattr(model, "alpha_num", np.zeros(shape, dtype=np.float64))),
        "alpha_den": to_numpy(getattr(model, "alpha_den", np.zeros(shape, dtype=np.float64))),
        "alpha_hat": to_numpy(getattr(model, "alpha_hat", np.zeros(shape, dtype=np.float64))),
        "loop_a2": to_numpy(getattr(model, "S_A2", np.zeros(shape, dtype=np.float64))),
        "loop_ab": to_numpy(getattr(model, "S_AB", np.zeros(shape, dtype=np.float64))),
        "loop_gain": to_numpy(getattr(model, "lambda_vals", np.zeros(shape, dtype=np.float64))),
    }


def _update_alpha_state(
    num: np.ndarray,
    den: np.ndarray,
    hat: np.ndarray,
    delta_t: np.ndarray,
    prev_delta: np.ndarray | None,
    *,
    alpha_rho: float,
    alpha_clip_min: float,
    alpha_clip_max: float,
    eps: float,
) -> np.ndarray:
    if prev_delta is None:
        return hat
    dtp_mean = np.mean(delta_t * prev_delta, axis=1, keepdims=True)
    dpp_mean = np.mean(prev_delta**2, axis=1, keepdims=True)
    num[...] = alpha_rho * num + (1.0 - alpha_rho) * dtp_mean
    den[...] = alpha_rho * den + (1.0 - alpha_rho) * dpp_mean
    hat[...] = np.clip(num / (den + eps), alpha_clip_min, alpha_clip_max)
    return hat


def _loop_gain_cap(primary_slope: np.ndarray, cross_slope: np.ndarray, denom_floor: float, lambda_cap: float) -> np.ndarray:
    slope_cap = np.max(np.abs(primary_slope) + np.abs(cross_slope), axis=1, keepdims=True) + 1e-12
    safe_cap = (1.0 - denom_floor) / slope_cap
    return np.minimum(safe_cap, float(lambda_cap))


def _solve_block_state_credit(
    hidden_source: np.ndarray,
    cell_source: np.ndarray,
    dh_dh_diag: np.ndarray,
    dh_dc_diag: np.ndarray,
    dc_dh_diag: np.ndarray,
    dc_dc: np.ndarray,
    hidden_loop_gain: np.ndarray,
    cell_loop_gain: np.ndarray,
    *,
    denom_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    a_term = 1.0 - hidden_loop_gain * dh_dh_diag
    b_term = -hidden_loop_gain * dh_dc_diag
    c_term = -cell_loop_gain * dc_dh_diag
    d_term = 1.0 - cell_loop_gain * dc_dc
    determinant = _stabilize_denominator((a_term * d_term) - (b_term * c_term), denom_floor)
    hidden_credit = ((d_term * hidden_source) - (b_term * cell_source)) / determinant
    cell_credit = ((-c_term * hidden_source) + (a_term * cell_source)) / determinant
    return hidden_credit, cell_credit


def _block_state_gate_delta(
    slope_i: np.ndarray,
    slope_f: np.ndarray,
    slope_o: np.ndarray,
    slope_g: np.ndarray,
    hidden_credit: np.ndarray,
    cell_credit: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            slope_i * cell_credit,
            slope_f * cell_credit,
            slope_o * hidden_credit,
            slope_g * cell_credit,
        ],
        axis=0,
    )


def _replay_local_rule_lstm_block_state(
    trace: dict[str, np.ndarray],
    model: TorchCOLALSTM,
    *,
    use_oracle_alpha: bool = False,
    use_oracle_lambda: bool = False,
    perturb_step: int | None = None,
    perturb_lambda_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    state = build_cola_state_from_model(model)
    alpha_rho = float(getattr(model, "alpha_rho", 0.995))
    alpha_clip_min = float(getattr(model, "alpha_clip_min", -0.99))
    alpha_clip_max = float(getattr(model, "alpha_clip_max", 0.99))
    lambda_rho = float(
        getattr(
            model,
            "lambda_rho",
            (max(2, int(getattr(model, "lambda_window", 50))) - 1.0) / max(2, int(getattr(model, "lambda_window", 50))),
        )
    )
    lambda_cap = float(getattr(model, "lambda_cap", 0.99))
    denom_floor = float(getattr(model, "denom_floor", 1e-3))
    eps = float(getattr(model, "eps_lambda", 1e-8))

    local_source = np.asarray(trace["local_source"], dtype=np.float64)
    delta_true = np.asarray(trace["delta_true_total"], dtype=np.float64)
    hidden_source = np.asarray(trace["hidden_source"], dtype=np.float64)
    cell_source = np.asarray(trace["cell_source"], dtype=np.float64)
    hidden_credit_true = np.asarray(trace["hidden_credit_true"], dtype=np.float64)
    cell_credit_true = np.asarray(trace["cell_credit_true"], dtype=np.float64)
    dh_dh_diag = np.asarray(trace["dh_dh_diag"], dtype=np.float64)
    dh_dc_diag = np.asarray(trace["dh_dc_diag"], dtype=np.float64)
    dc_dh_diag = np.asarray(trace["dc_dh_diag"], dtype=np.float64)
    dc_dc = np.asarray(trace["dc_dc"], dtype=np.float64)
    slope_i = np.asarray(trace["slope_i"], dtype=np.float64)
    slope_f = np.asarray(trace["slope_f"], dtype=np.float64)
    slope_o = np.asarray(trace["slope_o"], dtype=np.float64)
    slope_g = np.asarray(trace["slope_g"], dtype=np.float64)

    time_steps, hidden, _batch = hidden_source.shape
    delta_used = np.zeros_like(delta_true)
    hidden_credit_used = np.zeros_like(hidden_source)
    cell_credit_used = np.zeros_like(cell_source)
    alpha_hidden_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)
    alpha_cell_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)
    lambda_hidden_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)
    lambda_cell_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)

    prev_hidden_used = None
    prev_cell_used = None
    prev_hidden_true = None
    prev_cell_true = None
    perturb_applied = False
    for t in range(time_steps):
        if perturb_step is not None and (not perturb_applied) and t >= int(perturb_step):
            state["hidden_loop_gain"] = state["hidden_loop_gain"] * float(perturb_lambda_scale)
            state["cell_loop_gain"] = state["cell_loop_gain"] * float(perturb_lambda_scale)
            perturb_applied = True

        if use_oracle_lambda and prev_hidden_true is not None and prev_cell_true is not None:
            hidden_drive = (dh_dh_diag[t] * (state["hidden_alpha_hat"] * prev_hidden_true)) + (
                dh_dc_diag[t] * (state["cell_alpha_hat"] * prev_cell_true)
            )
            hidden_residual = (state["hidden_alpha_hat"] * prev_hidden_true) - hidden_source[t]
            cell_drive = (dc_dh_diag[t] * (state["hidden_alpha_hat"] * prev_hidden_true)) + (
                dc_dc[t] * (state["cell_alpha_hat"] * prev_cell_true)
            )
            cell_residual = (state["cell_alpha_hat"] * prev_cell_true) - cell_source[t]
            hidden_raw = np.mean(hidden_drive * hidden_residual, axis=1, keepdims=True) / (
                np.mean(hidden_drive**2, axis=1, keepdims=True) + eps
            )
            cell_raw = np.mean(cell_drive * cell_residual, axis=1, keepdims=True) / (
                np.mean(cell_drive**2, axis=1, keepdims=True) + eps
            )
            state["hidden_loop_gain"] = np.clip(
                hidden_raw,
                -_loop_gain_cap(dh_dh_diag[t], dh_dc_diag[t], denom_floor, lambda_cap),
                _loop_gain_cap(dh_dh_diag[t], dh_dc_diag[t], denom_floor, lambda_cap),
            )
            state["cell_loop_gain"] = np.clip(
                cell_raw,
                -_loop_gain_cap(dc_dc[t], dc_dh_diag[t], denom_floor, lambda_cap),
                _loop_gain_cap(dc_dc[t], dc_dh_diag[t], denom_floor, lambda_cap),
            )

        hidden_credit_t, cell_credit_t = _solve_block_state_credit(
            hidden_source[t],
            cell_source[t],
            dh_dh_diag[t],
            dh_dc_diag[t],
            dc_dh_diag[t],
            dc_dc[t],
            state["hidden_loop_gain"],
            state["cell_loop_gain"],
            denom_floor=denom_floor,
        )
        delta_t = _block_state_gate_delta(
            slope_i[t],
            slope_f[t],
            slope_o[t],
            slope_g[t],
            hidden_credit_t,
            cell_credit_t,
        )
        delta_used[t] = delta_t
        hidden_credit_used[t] = hidden_credit_t
        cell_credit_used[t] = cell_credit_t
        lambda_hidden_used[t] = state["hidden_loop_gain"]
        lambda_cell_used[t] = state["cell_loop_gain"]

        if use_oracle_alpha and prev_hidden_true is not None and prev_cell_true is not None:
            state["hidden_alpha_hat"] = np.clip(
                np.mean(hidden_credit_true[t] * prev_hidden_true, axis=1, keepdims=True)
                / (np.mean(prev_hidden_true**2, axis=1, keepdims=True) + eps),
                alpha_clip_min,
                alpha_clip_max,
            )
            state["cell_alpha_hat"] = np.clip(
                np.mean(cell_credit_true[t] * prev_cell_true, axis=1, keepdims=True)
                / (np.mean(prev_cell_true**2, axis=1, keepdims=True) + eps),
                alpha_clip_min,
                alpha_clip_max,
            )
        else:
            _update_alpha_state(
                state["hidden_alpha_num"],
                state["hidden_alpha_den"],
                state["hidden_alpha_hat"],
                hidden_credit_t,
                prev_hidden_used,
                alpha_rho=alpha_rho,
                alpha_clip_min=alpha_clip_min,
                alpha_clip_max=alpha_clip_max,
                eps=eps,
            )
            _update_alpha_state(
                state["cell_alpha_num"],
                state["cell_alpha_den"],
                state["cell_alpha_hat"],
                cell_credit_t,
                prev_cell_used,
                alpha_rho=alpha_rho,
                alpha_clip_min=alpha_clip_min,
                alpha_clip_max=alpha_clip_max,
                eps=eps,
            )

        alpha_hidden_used[t] = state["hidden_alpha_hat"]
        alpha_cell_used[t] = state["cell_alpha_hat"]

        if (not use_oracle_lambda) and prev_hidden_used is not None and prev_cell_used is not None:
            hidden_drive = (dh_dh_diag[t] * (state["hidden_alpha_hat"] * prev_hidden_used)) + (
                dh_dc_diag[t] * (state["cell_alpha_hat"] * prev_cell_used)
            )
            hidden_residual = (state["hidden_alpha_hat"] * prev_hidden_used) - hidden_source[t]
            hidden_a2 = np.mean(hidden_drive**2, axis=1, keepdims=True)
            hidden_ab = np.mean(hidden_drive * hidden_residual, axis=1, keepdims=True)
            state["hidden_loop_a2"] = (lambda_rho * state["hidden_loop_a2"]) + ((1.0 - lambda_rho) * hidden_a2)
            state["hidden_loop_ab"] = (lambda_rho * state["hidden_loop_ab"]) + ((1.0 - lambda_rho) * hidden_ab)
            state["hidden_loop_gain"] = np.clip(
                state["hidden_loop_ab"] / (state["hidden_loop_a2"] + eps),
                -_loop_gain_cap(dh_dh_diag[t], dh_dc_diag[t], denom_floor, lambda_cap),
                _loop_gain_cap(dh_dh_diag[t], dh_dc_diag[t], denom_floor, lambda_cap),
            )

            cell_drive = (dc_dh_diag[t] * (state["hidden_alpha_hat"] * prev_hidden_used)) + (
                dc_dc[t] * (state["cell_alpha_hat"] * prev_cell_used)
            )
            cell_residual = (state["cell_alpha_hat"] * prev_cell_used) - cell_source[t]
            cell_a2 = np.mean(cell_drive**2, axis=1, keepdims=True)
            cell_ab = np.mean(cell_drive * cell_residual, axis=1, keepdims=True)
            state["cell_loop_a2"] = (lambda_rho * state["cell_loop_a2"]) + ((1.0 - lambda_rho) * cell_a2)
            state["cell_loop_ab"] = (lambda_rho * state["cell_loop_ab"]) + ((1.0 - lambda_rho) * cell_ab)
            state["cell_loop_gain"] = np.clip(
                state["cell_loop_ab"] / (state["cell_loop_a2"] + eps),
                -_loop_gain_cap(dc_dc[t], dc_dh_diag[t], denom_floor, lambda_cap),
                _loop_gain_cap(dc_dc[t], dc_dh_diag[t], denom_floor, lambda_cap),
            )

        prev_hidden_used = hidden_credit_t
        prev_cell_used = cell_credit_t
        prev_hidden_true = hidden_credit_true[t]
        prev_cell_true = cell_credit_true[t]

    alpha_used = 0.5 * (alpha_hidden_used + alpha_cell_used)
    lambda_used = 0.5 * (lambda_hidden_used + lambda_cell_used)
    return {
        "delta_total": delta_used,
        "delta_future": delta_used - local_source,
        "alpha_used": alpha_used,
        "lambda_used": lambda_used,
        "alpha_used_hidden": alpha_hidden_used,
        "alpha_used_cell": alpha_cell_used,
        "lambda_used_hidden": lambda_hidden_used,
        "lambda_used_cell": lambda_cell_used,
        "hidden_credit_total": hidden_credit_used,
        "cell_credit_total": cell_credit_used,
        "perturb_applied": bool(perturb_applied),
        "effective_perturb_step": (None if not perturb_applied else int(perturb_step)),
    }


def _replay_local_rule_scalar(
    trace: dict[str, np.ndarray],
    model: TorchCOLARNN,
    *,
    use_oracle_alpha: bool = False,
    use_oracle_lambda: bool = False,
    spatial_mix: float = 0.0,
    perturb_step: int | None = None,
    perturb_lambda_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    state = build_cola_state_from_model(model)
    alpha_rho = float(getattr(model, "alpha_rho", 0.995))
    alpha_clip_min = float(getattr(model, "alpha_clip_min", -0.99))
    alpha_clip_max = float(getattr(model, "alpha_clip_max", 0.99))
    lambda_rho = float(getattr(model, "lambda_rho", (max(2, int(getattr(model, "lambda_window", 50))) - 1.0) / max(2, int(getattr(model, "lambda_window", 50)))))
    lambda_cap = float(getattr(model, "lambda_cap", 0.99))
    denom_floor = float(getattr(model, "denom_floor", 1e-3))
    eps = float(getattr(model, "eps_lambda", 1e-8))

    g_seq = np.asarray(trace["g_seq"], dtype=np.float64)
    u_seq = np.asarray(trace["u_seq"], dtype=np.float64)
    local_source = np.asarray(trace["local_source"], dtype=np.float64)
    delta_true = np.asarray(trace["delta_true_total"], dtype=np.float64)

    time_steps, hidden, _batch = g_seq.shape
    delta_used = np.zeros_like(delta_true)
    alpha_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)
    lambda_used = np.zeros((time_steps, hidden, 1), dtype=np.float64)

    prev_delta = None
    prev_g = None
    prev_u = None
    rng = np.random.default_rng(0)
    mix = float(max(0.0, min(1.0, spatial_mix)))
    perturb_applied = False
    for t in range(time_steps):
        g_t = g_seq[t]
        u_t = u_seq[t]
        src_t = local_source[t]

        if mix > 0.0:
            perm = rng.permutation(hidden)
            shuffled = src_t[perm]
            src_t = (1.0 - mix) * src_t + mix * shuffled

        if perturb_step is not None and (not perturb_applied) and t >= int(perturb_step):
            state["loop_gain"] = state["loop_gain"] * float(perturb_lambda_scale)
            perturb_applied = True

        if use_oracle_lambda:
            oracle_lambda = np.zeros((hidden, 1), dtype=np.float64)
            mask = np.abs(delta_true[t]) > 1e-8
            if np.any(mask):
                oracle_mu = np.zeros_like(delta_true[t])
                oracle_mu[mask] = 1.0 - (src_t[mask] / delta_true[t][mask])
                oracle_lambda[:, 0] = np.mean(oracle_mu / np.maximum(np.abs(u_t), 1e-8), axis=1)
            slope_cap = np.max(np.abs(u_t), axis=1, keepdims=True) + 1e-12
            safe_cap = (1.0 - denom_floor) / slope_cap
            cap = np.minimum(safe_cap, lambda_cap)
            loop_gain = np.clip(oracle_lambda, -cap, cap)
        else:
            loop_gain = state["loop_gain"]

        denom = _stabilize_denominator(1.0 - loop_gain * u_t, denom_floor)
        delta_t = src_t / denom
        delta_used[t] = delta_t
        lambda_used[t] = loop_gain

        if prev_delta is not None:
            if use_oracle_alpha:
                num = np.mean(delta_true[t] * delta_true[t - 1], axis=1, keepdims=True)
                den = np.mean(delta_true[t - 1] ** 2, axis=1, keepdims=True) + eps
                state["alpha_hat"] = np.clip(num / den, alpha_clip_min, alpha_clip_max)
            else:
                _update_alpha_state(
                    state["alpha_num"],
                    state["alpha_den"],
                    state["alpha_hat"],
                    delta_t,
                    prev_delta,
                    alpha_rho=alpha_rho,
                    alpha_clip_min=alpha_clip_min,
                    alpha_clip_max=alpha_clip_max,
                    eps=eps,
                )
        alpha_used[t] = state["alpha_hat"]

        if prev_g is not None and prev_u is not None:
            a_s = prev_u * u_t * (state["alpha_hat"] * prev_g - g_t)
            b_s = state["alpha_hat"] * prev_u * prev_g - u_t * g_t
            a2 = np.mean(a_s**2, axis=1, keepdims=True)
            ab = np.mean(a_s * b_s, axis=1, keepdims=True)
            state["loop_a2"] = lambda_rho * state["loop_a2"] + (1.0 - lambda_rho) * a2
            state["loop_ab"] = lambda_rho * state["loop_ab"] + (1.0 - lambda_rho) * ab
            raw_loop = state["loop_ab"] / (state["loop_a2"] + eps)
            slope_cap = np.max(np.abs(u_t), axis=1, keepdims=True) + 1e-12
            safe_cap = (1.0 - denom_floor) / slope_cap
            cap = np.minimum(safe_cap, lambda_cap)
            state["loop_gain"] = np.clip(raw_loop, -cap, cap)

        prev_delta = delta_t
        prev_g = g_t
        prev_u = u_t

    return {
        "delta_total": delta_used,
        "delta_future": delta_used - local_source,
        "alpha_used": alpha_used,
        "lambda_used": lambda_used,
        "perturb_applied": bool(perturb_applied),
        "effective_perturb_step": (None if not perturb_applied else int(perturb_step)),
    }


def replay_local_rule(
    trace: dict[str, np.ndarray],
    model: Any,
    *,
    use_oracle_alpha: bool = False,
    use_oracle_lambda: bool = False,
    spatial_mix: float = 0.0,
    perturb_step: int | None = None,
    perturb_lambda_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    replay_kind = str(trace.get("replay_kind", "tanh_scalar"))
    if replay_kind == "lstm_block_state":
        return _replay_local_rule_lstm_block_state(
            trace,
            model,
            use_oracle_alpha=use_oracle_alpha,
            use_oracle_lambda=use_oracle_lambda,
            perturb_step=perturb_step,
            perturb_lambda_scale=perturb_lambda_scale,
        )
    return _replay_local_rule_scalar(
        trace,
        model,
        use_oracle_alpha=use_oracle_alpha,
        use_oracle_lambda=use_oracle_lambda,
        spatial_mix=spatial_mix,
        perturb_step=perturb_step,
        perturb_lambda_scale=perturb_lambda_scale,
    )


def summarize_replay_metrics(
    trace: dict[str, np.ndarray],
    replay: dict[str, np.ndarray],
) -> dict[str, float]:
    states = np.asarray(trace["states"], dtype=np.float64)
    g_seq = np.asarray(trace["g_seq"], dtype=np.float64)
    u_seq = np.asarray(trace["u_seq"], dtype=np.float64)
    local_source = np.asarray(trace["local_source"], dtype=np.float64)
    delta_true_total = np.asarray(trace["delta_true_total"], dtype=np.float64)
    delta_true_future = np.asarray(trace["delta_true_future"], dtype=np.float64)
    delta_used = np.asarray(replay["delta_total"], dtype=np.float64)
    delta_future = np.asarray(replay["delta_future"], dtype=np.float64)
    alpha_used = np.asarray(replay["alpha_used"], dtype=np.float64)
    lambda_used = np.asarray(replay["lambda_used"], dtype=np.float64)

    if str(trace.get("replay_kind", "tanh_scalar")) == "lstm_block_state":
        hidden_source = np.asarray(trace["hidden_source"], dtype=np.float64)
        cell_source = np.asarray(trace["cell_source"], dtype=np.float64)
        dh_dh_diag = np.asarray(trace["dh_dh_diag"], dtype=np.float64)
        dh_dc_diag = np.asarray(trace["dh_dc_diag"], dtype=np.float64)
        dc_dh_diag = np.asarray(trace["dc_dh_diag"], dtype=np.float64)
        dc_dc = np.asarray(trace["dc_dc"], dtype=np.float64)
        hidden_credit = np.asarray(replay["hidden_credit_total"], dtype=np.float64)
        cell_credit = np.asarray(replay["cell_credit_total"], dtype=np.float64)
        alpha_hidden = np.asarray(replay["alpha_used_hidden"], dtype=np.float64)
        alpha_cell = np.asarray(replay["alpha_used_cell"], dtype=np.float64)
        lambda_hidden = np.asarray(replay["lambda_used_hidden"], dtype=np.float64)
        lambda_cell = np.asarray(replay["lambda_used_cell"], dtype=np.float64)
        self_errors: list[float] = []
        for t in range(1, hidden_credit.shape[0]):
            hidden_drive = (dh_dh_diag[t] * (alpha_hidden[t] * hidden_credit[t - 1])) + (
                dh_dc_diag[t] * (alpha_cell[t] * cell_credit[t - 1])
            )
            hidden_residual = (alpha_hidden[t] * hidden_credit[t - 1]) - hidden_source[t]
            cell_drive = (dc_dh_diag[t] * (alpha_hidden[t] * hidden_credit[t - 1])) + (
                dc_dc[t] * (alpha_cell[t] * cell_credit[t - 1])
            )
            cell_residual = (alpha_cell[t] * cell_credit[t - 1]) - cell_source[t]
            hidden_err = np.linalg.norm(hidden_residual - (lambda_hidden[t] * hidden_drive)) / (
                np.linalg.norm(hidden_residual) + 1e-12
            )
            cell_err = np.linalg.norm(cell_residual - (lambda_cell[t] * cell_drive)) / (
                np.linalg.norm(cell_residual) + 1e-12
            )
            if math.isfinite(hidden_err):
                self_errors.append(float(hidden_err))
            if math.isfinite(cell_err):
                self_errors.append(float(cell_err))
        lambda_self = float(np.mean(self_errors)) if self_errors else float("nan")
        alpha_stack = np.concatenate([alpha_hidden.reshape(-1), alpha_cell.reshape(-1)])
        lambda_stack = np.concatenate([lambda_hidden.reshape(-1), lambda_cell.reshape(-1)])
    else:
        lambda_self = _lambda_self_consistency(u_seq, g_seq, np.mean(alpha_used, axis=2), lambda_used)
        alpha_stack = alpha_used.reshape(-1)
        lambda_stack = lambda_used.reshape(-1)
    return {
        "cos_total": cosine_similarity(delta_true_total, delta_used),
        "cos_future": cosine_similarity(delta_true_future, delta_future),
        "rel_total": relative_error(delta_true_total, delta_used),
        "rel_future": relative_error(delta_true_future, delta_future),
        "r2_total": r2_score(delta_true_total, delta_used),
        "r2_future": r2_score(delta_true_future, delta_future),
        "temp_ar1_r2_total": temporal_ar1_r2(delta_true_total),
        "temp_ar1_r2_future": temporal_ar1_r2(delta_true_future),
        "temp_ar1_r2_used_total": temporal_ar1_r2(delta_used),
        "temp_ar1_r2_used_future": temporal_ar1_r2(delta_future),
        "evr1_total": evr_from_matrix(delta_true_total, 1),
        "evr4_total": evr_from_matrix(delta_true_total, 4),
        "effective_rank_total": effective_rank(delta_true_total),
        "evr1_used_total": evr_from_matrix(delta_used, 1),
        "evr4_used_total": evr_from_matrix(delta_used, 4),
        "effective_rank_used_total": effective_rank(delta_used),
        "spatial_r2_rank1_total": truncated_rank_r2(delta_true_total, 1),
        "spatial_r2_rank4_total": truncated_rank_r2(delta_true_total, 4),
        "spatial_r2_rank1_used_total": truncated_rank_r2(delta_used, 1),
        "spatial_r2_rank4_used_total": truncated_rank_r2(delta_used, 4),
        "evr1_future": evr_from_matrix(delta_true_future, 1),
        "evr4_future": evr_from_matrix(delta_true_future, 4),
        "effective_rank_future": effective_rank(delta_true_future),
        "evr1_used_future": evr_from_matrix(delta_future, 1),
        "evr4_used_future": evr_from_matrix(delta_future, 4),
        "effective_rank_used_future": effective_rank(delta_future),
        "spatial_r2_rank1_future": truncated_rank_r2(delta_true_future, 1),
        "spatial_r2_rank4_future": truncated_rank_r2(delta_true_future, 4),
        "spatial_r2_rank1_used_future": truncated_rank_r2(delta_future, 1),
        "spatial_r2_rank4_used_future": truncated_rank_r2(delta_future, 4),
        "hidden_ar1_r2": mean_hidden_ar1_r2(states, window=min(16, max(2, states.shape[0] - 1))),
        "closure_r2": r2_score(delta_true_total, delta_used),
        "lambda_self_resid": float(lambda_self),
        "lambda_mean": float(np.mean(lambda_stack)),
        "lambda_abs_max": float(np.max(np.abs(lambda_stack))),
        "alpha_mean": float(np.mean(alpha_stack)),
        "alpha_abs_max": float(np.max(np.abs(alpha_stack))),
        "source_evr1": evr_from_matrix(local_source, 1),
        "source_effective_rank": effective_rank(local_source),
    }


def aggregate_numeric_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float))})
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "median": float(np.median(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "q75": float(np.quantile(arr, 0.75)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "count": float(arr.size),
        }
    return summary


def build_lyapunov_driver_for_bundle(bundle: LoadedTaskBundle) -> Any:
    if bundle.task_type == "lm":
        return build_lm_lyapunov_driver(
            bundle.data["train_data"],
            int(bundle.data["vocab_size"]),
            int(bundle.run_config["block_size"]),
            int(bundle.run_config["seed"]),
        )
    return build_lyapunov_driver(np.asarray(bundle.data["test_inputs"], dtype=np.float32))


def analyze_loaded_checkpoint(
    manifest_path: str | Path,
    manifest: dict[str, Any],
    bundle: LoadedTaskBundle,
    model: TorchCOLARNN,
    ckpt_ref: CheckpointRef,
    *,
    num_sequences: int,
    seed: int,
    spatial_mix: float = 0.0,
    perturb_step: int | None = None,
    perturb_lambda_scale: float = 1.0,
    include_task_metric: bool = False,
    eval_max_samples: int | None = None,
    lm_eval_steps: int = 64,
) -> dict[str, Any]:
    eval_mode, eval_warmup = resolve_bundle_eval_config(bundle)
    samples = sample_eval_sequences(bundle, num_sequences=num_sequences, seed=seed)
    metric_rows: list[dict[str, Any]] = []
    for sample in samples:
        trace = collect_frozen_trace(
            model,
            np.asarray(sample["inputs"], dtype=np.float32),
            np.asarray(sample["targets"], dtype=np.float32),
            loss_mode=("ce" if bundle.task_type in {"classification", "lm"} else "mse"),
            eval_mode=eval_mode,
            eval_warmup=eval_warmup,
        )
        baseline = replay_local_rule(
            trace,
            model,
            spatial_mix=spatial_mix,
            perturb_step=perturb_step,
            perturb_lambda_scale=perturb_lambda_scale,
        )
        oracle_alpha = replay_local_rule(trace, model, use_oracle_alpha=True)
        oracle_lambda = replay_local_rule(trace, model, use_oracle_lambda=True)
        oracle_both = replay_local_rule(trace, model, use_oracle_alpha=True, use_oracle_lambda=True)

        base_metrics = summarize_replay_metrics(trace, baseline)
        alpha_metrics = summarize_replay_metrics(trace, oracle_alpha)
        lambda_metrics = summarize_replay_metrics(trace, oracle_lambda)
        both_metrics = summarize_replay_metrics(trace, oracle_both)
        metric_rows.append(
            {
                "sample_id": int(sample["sample_id"]),
                "cos_total": base_metrics["cos_total"],
                "cos_future": base_metrics["cos_future"],
                "rel_total": base_metrics["rel_total"],
                "rel_future": base_metrics["rel_future"],
                "r2_total": base_metrics["r2_total"],
                "r2_future": base_metrics["r2_future"],
                "temp_ar1_r2_total": base_metrics["temp_ar1_r2_total"],
                "temp_ar1_r2_future": base_metrics["temp_ar1_r2_future"],
                "temp_ar1_r2_used_total": base_metrics["temp_ar1_r2_used_total"],
                "temp_ar1_r2_used_future": base_metrics["temp_ar1_r2_used_future"],
                "hidden_ar1_r2": base_metrics["hidden_ar1_r2"],
                "evr1_total": base_metrics["evr1_total"],
                "evr4_total": base_metrics["evr4_total"],
                "evr1_future": base_metrics["evr1_future"],
                "evr4_future": base_metrics["evr4_future"],
                "evr1_used_total": base_metrics["evr1_used_total"],
                "evr4_used_total": base_metrics["evr4_used_total"],
                "evr1_used_future": base_metrics["evr1_used_future"],
                "evr4_used_future": base_metrics["evr4_used_future"],
                "effective_rank_total": base_metrics["effective_rank_total"],
                "effective_rank_future": base_metrics["effective_rank_future"],
                "effective_rank_used_total": base_metrics["effective_rank_used_total"],
                "effective_rank_used_future": base_metrics["effective_rank_used_future"],
                "spatial_r2_rank1_total": base_metrics["spatial_r2_rank1_total"],
                "spatial_r2_rank4_total": base_metrics["spatial_r2_rank4_total"],
                "spatial_r2_rank1_used_total": base_metrics["spatial_r2_rank1_used_total"],
                "spatial_r2_rank4_used_total": base_metrics["spatial_r2_rank4_used_total"],
                "spatial_r2_rank1_future": base_metrics["spatial_r2_rank1_future"],
                "spatial_r2_rank4_future": base_metrics["spatial_r2_rank4_future"],
                "spatial_r2_rank1_used_future": base_metrics["spatial_r2_rank1_used_future"],
                "spatial_r2_rank4_used_future": base_metrics["spatial_r2_rank4_used_future"],
                "lambda_self_resid": base_metrics["lambda_self_resid"],
                "source_evr1": base_metrics["source_evr1"],
                "source_effective_rank": base_metrics["source_effective_rank"],
                "oracle_alpha_rel_total": alpha_metrics["rel_total"],
                "oracle_lambda_rel_total": lambda_metrics["rel_total"],
                "oracle_both_rel_total": both_metrics["rel_total"],
                "oracle_alpha_rel_future": alpha_metrics["rel_future"],
                "oracle_lambda_rel_future": lambda_metrics["rel_future"],
                "oracle_both_rel_future": both_metrics["rel_future"],
            }
        )

    lyapunov_driver = build_lyapunov_driver_for_bundle(bundle)
    lambda_max = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
    result = {
        "task_id": bundle.task_id,
        "task_name": bundle.task_name,
        "task_type": bundle.task_type,
        "method": ckpt_ref.method,
        "checkpoint_label": ckpt_ref.label,
        "checkpoint_epoch": ckpt_ref.epoch,
        "checkpoint_path": str(ckpt_ref.path),
        "num_sequences": len(metric_rows),
        "spatial_mix": float(spatial_mix),
        "perturb_step": None if perturb_step is None else int(perturb_step),
        "perturb_lambda_scale": float(perturb_lambda_scale),
        "perturb_applied": bool(baseline.get("perturb_applied", False)),
        "effective_perturb_step": baseline.get("effective_perturb_step"),
        "lambda_max": float(lambda_max),
        "sequence_rows": metric_rows,
        "summary": aggregate_numeric_rows(metric_rows),
        "manifest_path": str(Path(manifest_path).resolve()),
        "seed": int(manifest.get("seed", bundle.run_config.get("seed", 0))),
        "eval_mode": eval_mode,
        "eval_warmup": int(eval_warmup),
        "time_steps": int(bundle.run_config.get("time_steps", 0)),
    }
    if include_task_metric:
        task_eval = evaluate_bundle_metric(
            bundle,
            model,
            max_samples=eval_max_samples,
            lm_eval_steps=lm_eval_steps,
        )
        result["task_eval"] = task_eval
        result["task_metric_label"] = str(task_eval["metric_label"])
        result["task_metric"] = float(task_eval["metric_value"])
        result["task_loss"] = float(task_eval["loss_value"])
        result["higher_is_better"] = bool(task_eval["higher_is_better"])
    return result


def analyze_checkpoint(
    manifest_path: str | Path,
    method: str,
    *,
    checkpoint_label_name: str | None,
    num_sequences: int,
    seed: int,
    spatial_mix: float = 0.0,
    perturb_step: int | None = None,
    perturb_lambda_scale: float = 1.0,
) -> dict[str, Any]:
    manifest, bundle, model, ckpt_ref = load_model_from_checkpoint(
        manifest_path,
        method,
        checkpoint_label_name=checkpoint_label_name,
    )
    if not isinstance(model, (TorchCOLARNN, TorchCOLALSTM)):
        raise TypeError(f"Replay diagnostics currently support COLA checkpoints only, got {type(model).__name__}")
    return analyze_loaded_checkpoint(
        manifest_path,
        manifest,
        bundle,
        model,
        ckpt_ref,
        num_sequences=num_sequences,
        seed=seed,
        spatial_mix=spatial_mix,
        perturb_step=perturb_step,
        perturb_lambda_scale=perturb_lambda_scale,
    )


def analyze_checkpoint_trajectory(
    manifest_path: str | Path,
    method: str,
    *,
    num_sequences: int,
    seed: int,
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    checkpoints = (manifest.get("methods") or {}).get(method, {}).get("checkpoints") or []
    labels = [checkpoint_label(float(row.get("requested_fraction", 0.0))) for row in checkpoints]
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for label in labels:
        if label in seen:
            continue
        seen.add(label)
        result = analyze_checkpoint(
            manifest_path,
            method,
            checkpoint_label_name=label,
            num_sequences=num_sequences,
            seed=seed,
        )
        summary = result["summary"]
        rows.append(
            {
                "checkpoint_label": label,
                "checkpoint_epoch": int(result["checkpoint_epoch"]),
                "lambda_max": float(result["lambda_max"]),
                "cos_total_mean": float(summary.get("cos_total", {}).get("mean", float("nan"))),
                "cos_future_mean": float(summary.get("cos_future", {}).get("mean", float("nan"))),
                "rel_total_mean": float(summary.get("rel_total", {}).get("mean", float("nan"))),
                "rel_future_mean": float(summary.get("rel_future", {}).get("mean", float("nan"))),
                "temp_ar1_r2_future_mean": float(summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
                "hidden_ar1_r2_mean": float(summary.get("hidden_ar1_r2", {}).get("mean", float("nan"))),
                "evr1_total_mean": float(summary.get("evr1_total", {}).get("mean", float("nan"))),
                "evr4_total_mean": float(summary.get("evr4_total", {}).get("mean", float("nan"))),
                "evr1_future_mean": float(summary.get("evr1_future", {}).get("mean", float("nan"))),
                "evr4_future_mean": float(summary.get("evr4_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank1_future_mean": float(summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank4_future_mean": float(summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
            }
        )
    return {
        "manifest_path": str(Path(manifest_path).resolve()),
        "method": method,
        "rows": rows,
        "summary": aggregate_numeric_rows(rows),
    }


def analyze_spatial_sweep(
    manifest_path: str | Path,
    method: str,
    *,
    checkpoint_label_name: str | None,
    num_sequences: int,
    seed: int,
    strengths: Iterable[float],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for strength in strengths:
        result = analyze_checkpoint(
            manifest_path,
            method,
            checkpoint_label_name=checkpoint_label_name,
            num_sequences=num_sequences,
            seed=seed,
            spatial_mix=float(strength),
        )
        summary = result["summary"]
        rows.append(
            {
                "spatial_mix": float(strength),
                "cos_total_mean": float(summary.get("cos_total", {}).get("mean", float("nan"))),
                "cos_future_mean": float(summary.get("cos_future", {}).get("mean", float("nan"))),
                "rel_total_mean": float(summary.get("rel_total", {}).get("mean", float("nan"))),
                "rel_future_mean": float(summary.get("rel_future", {}).get("mean", float("nan"))),
                "temp_ar1_r2_future_mean": float(summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank1_future_mean": float(summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank4_future_mean": float(summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
            }
        )
    return {
        "manifest_path": str(Path(manifest_path).resolve()),
        "method": method,
        "checkpoint_label": checkpoint_label_name or "latest",
        "rows": rows,
        "summary": aggregate_numeric_rows(rows),
    }


def analyze_perturb_recover(
    manifest_path: str | Path,
    method: str,
    *,
    checkpoint_label_name: str | None,
    num_sequences: int,
    seed: int,
    perturb_step: int,
    lambda_scale_values: Iterable[float],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for scale in lambda_scale_values:
        result = analyze_checkpoint(
            manifest_path,
            method,
            checkpoint_label_name=checkpoint_label_name,
            num_sequences=num_sequences,
            seed=seed,
            perturb_step=int(perturb_step),
            perturb_lambda_scale=float(scale),
        )
        summary = result["summary"]
        rows.append(
            {
                "lambda_scale": float(scale),
                "perturb_applied": bool(result.get("perturb_applied", False)),
                "cos_total_mean": float(summary.get("cos_total", {}).get("mean", float("nan"))),
                "cos_future_mean": float(summary.get("cos_future", {}).get("mean", float("nan"))),
                "rel_total_mean": float(summary.get("rel_total", {}).get("mean", float("nan"))),
                "rel_future_mean": float(summary.get("rel_future", {}).get("mean", float("nan"))),
                "temp_ar1_r2_future_mean": float(summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank1_future_mean": float(summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank4_future_mean": float(summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
            }
        )
    return {
        "manifest_path": str(Path(manifest_path).resolve()),
        "method": method,
        "checkpoint_label": checkpoint_label_name or "latest",
        "perturb_step": int(perturb_step),
        "rows": rows,
        "summary": aggregate_numeric_rows(rows),
    }


def analyze_validity_envelope(
    manifest_path: str | Path,
    method: str,
    *,
    checkpoint_label_name: str | None,
    num_sequences: int,
    seed: int,
    gain_scales: Iterable[float],
    readout_mixes: Iterable[float],
    eval_max_samples: int | None = None,
    lm_eval_steps: int = 64,
) -> dict[str, Any]:
    manifest, bundle, baseline_model, ckpt_ref = load_model_from_checkpoint(
        manifest_path,
        method,
        checkpoint_label_name=checkpoint_label_name,
    )
    method_name = ckpt_ref.method
    if not isinstance(baseline_model, TorchCOLARNN):
        raise TypeError(f"Robustness diagnostics currently support COLA checkpoints only, got {type(baseline_model).__name__}")
    baseline_result = analyze_loaded_checkpoint(
        manifest_path,
        manifest,
        bundle,
        baseline_model,
        ckpt_ref,
        num_sequences=num_sequences,
        seed=seed,
        include_task_metric=True,
        eval_max_samples=eval_max_samples,
        lm_eval_steps=lm_eval_steps,
    )
    baseline_summary = baseline_result["summary"]
    baseline_task_metric = float(baseline_result["task_metric"])
    baseline_lambda_max = float(baseline_result["lambda_max"])

    gain_rows: list[dict[str, Any]] = []
    for idx, scale in enumerate(gain_scales):
        _manifest, _bundle, model, _ckpt = load_model_from_checkpoint(
            manifest_path,
            method_name,
            checkpoint_label_name=ckpt_ref.label,
        )
        if not isinstance(model, TorchCOLARNN):
            raise TypeError(f"Robustness diagnostics currently support COLA checkpoints only, got {type(model).__name__}")
        apply_model_perturbations(model, recurrent_gain_scale=float(scale), perturb_seed=seed + idx * 17)
        result = analyze_loaded_checkpoint(
            manifest_path,
            manifest,
            bundle,
            model,
            ckpt_ref,
            num_sequences=num_sequences,
            seed=seed,
            include_task_metric=True,
            eval_max_samples=eval_max_samples,
            lm_eval_steps=lm_eval_steps,
        )
        summary = result["summary"]
        gain_rows.append(
            {
                "gain_scale": float(scale),
                "lambda_max": float(result["lambda_max"]),
                "lambda_delta": float(result["lambda_max"]) - baseline_lambda_max,
                "task_metric": float(result["task_metric"]),
                "task_loss": float(result["task_loss"]),
                "task_metric_delta": float(result["task_metric"]) - baseline_task_metric,
                "cos_total_mean": float(summary.get("cos_total", {}).get("mean", float("nan"))),
                "cos_future_mean": float(summary.get("cos_future", {}).get("mean", float("nan"))),
                "r2_total_mean": float(summary.get("r2_total", {}).get("mean", float("nan"))),
                "r2_future_mean": float(summary.get("r2_future", {}).get("mean", float("nan"))),
                "temp_ar1_r2_future_mean": float(summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
                "rel_total_mean": float(summary.get("rel_total", {}).get("mean", float("nan"))),
                "rel_future_mean": float(summary.get("rel_future", {}).get("mean", float("nan"))),
                "evr1_total_mean": float(summary.get("evr1_total", {}).get("mean", float("nan"))),
                "evr4_total_mean": float(summary.get("evr4_total", {}).get("mean", float("nan"))),
                "evr1_future_mean": float(summary.get("evr1_future", {}).get("mean", float("nan"))),
                "evr4_future_mean": float(summary.get("evr4_future", {}).get("mean", float("nan"))),
                "effective_rank_total_mean": float(summary.get("effective_rank_total", {}).get("mean", float("nan"))),
                "effective_rank_future_mean": float(summary.get("effective_rank_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank1_future_mean": float(summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank4_future_mean": float(summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
            }
        )

    readout_rows: list[dict[str, Any]] = []
    for idx, mix in enumerate(readout_mixes):
        _manifest, _bundle, model, _ckpt = load_model_from_checkpoint(
            manifest_path,
            method_name,
            checkpoint_label_name=ckpt_ref.label,
        )
        if not isinstance(model, TorchCOLARNN):
            raise TypeError(f"Robustness diagnostics currently support COLA checkpoints only, got {type(model).__name__}")
        apply_model_perturbations(model, readout_mix=float(mix), perturb_seed=seed + 1000 + idx * 17)
        result = analyze_loaded_checkpoint(
            manifest_path,
            manifest,
            bundle,
            model,
            ckpt_ref,
            num_sequences=num_sequences,
            seed=seed,
            include_task_metric=True,
            eval_max_samples=eval_max_samples,
            lm_eval_steps=lm_eval_steps,
        )
        summary = result["summary"]
        readout_rows.append(
            {
                "readout_mix": float(mix),
                "lambda_max": float(result["lambda_max"]),
                "lambda_delta": float(result["lambda_max"]) - baseline_lambda_max,
                "task_metric": float(result["task_metric"]),
                "task_loss": float(result["task_loss"]),
                "task_metric_delta": float(result["task_metric"]) - baseline_task_metric,
                "cos_total_mean": float(summary.get("cos_total", {}).get("mean", float("nan"))),
                "cos_future_mean": float(summary.get("cos_future", {}).get("mean", float("nan"))),
                "r2_total_mean": float(summary.get("r2_total", {}).get("mean", float("nan"))),
                "r2_future_mean": float(summary.get("r2_future", {}).get("mean", float("nan"))),
                "temp_ar1_r2_future_mean": float(summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
                "rel_total_mean": float(summary.get("rel_total", {}).get("mean", float("nan"))),
                "rel_future_mean": float(summary.get("rel_future", {}).get("mean", float("nan"))),
                "evr1_total_mean": float(summary.get("evr1_total", {}).get("mean", float("nan"))),
                "evr4_total_mean": float(summary.get("evr4_total", {}).get("mean", float("nan"))),
                "evr1_future_mean": float(summary.get("evr1_future", {}).get("mean", float("nan"))),
                "evr4_future_mean": float(summary.get("evr4_future", {}).get("mean", float("nan"))),
                "effective_rank_total_mean": float(summary.get("effective_rank_total", {}).get("mean", float("nan"))),
                "effective_rank_future_mean": float(summary.get("effective_rank_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank1_future_mean": float(summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
                "spatial_r2_rank4_future_mean": float(summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
            }
        )

    return {
        "manifest_path": str(Path(manifest_path).resolve()),
        "method": method_name,
        "checkpoint_label": ckpt_ref.label,
        "task_id": bundle.task_id,
        "task_name": bundle.task_name,
        "task_metric_label": str(baseline_result["task_metric_label"]),
        "higher_is_better": bool(baseline_result["higher_is_better"]),
        "baseline": {
            "task_metric": baseline_task_metric,
            "task_loss": float(baseline_result["task_loss"]),
            "lambda_max": baseline_lambda_max,
            "cos_total_mean": float(baseline_summary.get("cos_total", {}).get("mean", float("nan"))),
            "cos_future_mean": float(baseline_summary.get("cos_future", {}).get("mean", float("nan"))),
            "r2_total_mean": float(baseline_summary.get("r2_total", {}).get("mean", float("nan"))),
            "r2_future_mean": float(baseline_summary.get("r2_future", {}).get("mean", float("nan"))),
            "temp_ar1_r2_future_mean": float(baseline_summary.get("temp_ar1_r2_future", {}).get("mean", float("nan"))),
            "evr1_total_mean": float(baseline_summary.get("evr1_total", {}).get("mean", float("nan"))),
            "evr4_total_mean": float(baseline_summary.get("evr4_total", {}).get("mean", float("nan"))),
            "evr1_future_mean": float(baseline_summary.get("evr1_future", {}).get("mean", float("nan"))),
            "evr4_future_mean": float(baseline_summary.get("evr4_future", {}).get("mean", float("nan"))),
            "effective_rank_total_mean": float(baseline_summary.get("effective_rank_total", {}).get("mean", float("nan"))),
            "effective_rank_future_mean": float(baseline_summary.get("effective_rank_future", {}).get("mean", float("nan"))),
            "spatial_r2_rank1_future_mean": float(baseline_summary.get("spatial_r2_rank1_future", {}).get("mean", float("nan"))),
            "spatial_r2_rank4_future_mean": float(baseline_summary.get("spatial_r2_rank4_future", {}).get("mean", float("nan"))),
        },
        "gain_rows": gain_rows,
        "gain_summary": aggregate_numeric_rows(gain_rows),
        "readout_rows": readout_rows,
        "readout_summary": aggregate_numeric_rows(readout_rows),
    }

