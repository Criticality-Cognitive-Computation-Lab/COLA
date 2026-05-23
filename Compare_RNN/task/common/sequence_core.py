"""Shared data loading, scanning, training, and reporting utilities for RNN tasks."""

# [Module Guide]
# - Imports And Dependencies: line 27
# - Runtime Setup And Shared Configuration: line 54
# - Functions And Task Logic: line 121
# - Classes And Data Containers: line 615
# - Class `_RSSSampler`: line 617
# - Class `TorchCOLARNN`: line 2310
# - Class `TorchBPTTRNN`: line 2822
# - Function `evaluate_classifier_final_step`: line 3166
# - Function `evaluate_regression_mse`: line 3214
# - Function `evaluate_regression_mse_rollout`: line 3261
# - Function `evaluate_language_model`: line 3352
# - Function `train_batches`: line 5014
# - Function `train_epoch_lm`: line 5113
# - Function `scan_gains_classification`: line 5180
# - Function `scan_gains_regression`: line 5349
# - Function `scan_gains_lm`: line 5502
# - Function `run_classification_task`: line 5614
# - Function `run_regression_task`: line 6417
# - Function `run_lm_task`: line 7299
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cola.critical_gain import (
    estimate_gain_from_lyapunov_scan,
    estimate_rnn_gain_from_two_point_logfit,
    estimate_rnn_gain_from_unit_lyapunov,
)
from cola.gain_selection import select_gain_scan_candidate
from cola.monitoring import TensorBoardLogger
from compare.modes import add_operational_mode_args, resolve_gain_init_mode, resolve_run_mode
from hypothesis_validation.stage2.export_utils import (
    build_epoch_summary_record,
    build_next4_export_context,
    next4_export_requested,
)


# High-level layout:
# 1) Shared utilities, plotting, and time weighting: resolve_device / build_time_weights / plot_*.
# 2) Model definitions: TorchCOLARNN / TorchBPTTRNN / StandardEPropRNN / StrictFPTT*.
# 3) Data loading and sequence builders: load_mnist_images / load_permuted_mnist_sequences / load_sequential_cifar10_sequences.
# 4) Training, evaluation, scanning, and task entrypoints: train_batches / evaluate_* / scan_gains_* / run_*_task.

COMPARE_DIR = Path(__file__).resolve().parents[2]
if str(COMPARE_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARE_DIR))

TASK_DIR = COMPARE_DIR / "task"
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

# Import the shared baseline implementations once so all task entrypoints use
# the same training logic and hyperparameter semantics.
from cola.models.rnn import build_rnn_cola_rule
from cola.task_models import TorchAutoDiffCOLALSTM, TorchAutoDiffCOLARNN
from common.lstm_cells import TorchBPTTLSTM, TorchCOLALSTM
from methods.snap import TorchSnApRNN
from methods.strict_fptt import (
    OracleBufferStore,
    StrictFPTTClassifier,
    StrictFPTTRegressor,
    build_chunk_schedule,
)
from methods.standard_eprop import StandardEPropRNN
from methods.uoro import TorchUORORNN

FPTT_PARTS = 10
FPTT_ORACLE_MOMENTUM = 1.0
FPTT_LAMBDA = 1.0
EPROP_FEEDBACK = "symmetric"
EPROP_SEED = 1234
UORO_EPSILON_PERTURBATION = 1e-7
UORO_EPSILON_STABILITY = 1e-7
SNAP_LEVEL = 1
LYAPUNOV_MIN_STEPS = 50


DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT_ENV_KEYS = ("COLA_DATA_ROOT", "AUTODL_DATA_ROOT", "DATA_ROOT")
DEFAULT_NEXT4_EXPERIMENT = "next4_rnn"
DEFAULT_NEXT4_VARIANT = "baseline"
DEFAULT_NEXT4_PHASE = "training"


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def cola_only_requested(args: Any | None = None) -> bool:
    if args is not None and bool(getattr(args, "only_cola", False)):
        return True
    value = str(os.environ.get("COLA_ONLY", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def normalize_method_name(name: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "", str(name).lower())
    if token in {"cola", "colafptt"}:
        return "cola"
    if token == "bptt" or token.startswith("bptt"):
        return "bptt"
    if token == "eprop" or token.startswith("eprop"):
        return "eprop"
    if token == "fptt" or token.startswith("fptt"):
        return "fptt"
    if token == "uoro" or token.startswith("uoro"):
        return "uoro"
    if token in {"snap", "snap1"} or token.startswith("snap"):
        return "snap1"
    return token


def requested_method_filter() -> set[str] | None:
    raw = str(os.environ.get("COLA_METHODS", "")).strip()
    if not raw:
        return None
    normalized = {
        normalize_method_name(token)
        for token in raw.split(",")
        if str(token).strip()
    }
    return {token for token in normalized if token}


def filter_models_by_request(models: Dict[str, Any], requested: set[str] | None) -> Dict[str, Any]:
    if requested is None:
        return models
    filtered = {name: model for name, model in models.items() if normalize_method_name(name) in requested}
    if not filtered:
        available = ", ".join(sorted(models.keys()))
        asked = ", ".join(sorted(requested))
        raise RuntimeError(f"Requested methods '{asked}' are unavailable. Available: {available}")
    missing = sorted(requested.difference(normalize_method_name(name) for name in filtered))
    if missing:
        available = ", ".join(sorted(models.keys()))
        missing_joined = ", ".join(missing)
        raise RuntimeError(f"Missing requested methods '{missing_joined}'. Available: {available}")
    return filtered


def _normalize_data_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _matches_data_alias(name: str, aliases: Iterable[str]) -> bool:
    norm_name = _normalize_data_name(name)
    for alias in aliases:
        norm_alias = _normalize_data_name(alias)
        if norm_alias and (norm_name == norm_alias or norm_name.startswith(norm_alias) or norm_alias in norm_name):
            return True
    return False


def _candidate_data_roots() -> List[Path]:
    candidates: List[Path] = []
    for env_name in DATA_ROOT_ENV_KEYS:
        raw = str(os.environ.get(env_name, "")).strip()
        if raw:
            candidates.append(Path(raw).expanduser())
    candidates.extend([Path("/autodl-tmp/data"), PROJECT_ROOT / "data", Path.cwd() / "data"])

    unique: List[Path] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            key = str(path.resolve(strict=False))
        except Exception:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _resolve_data_root(default_subdir: str, aliases: Iterable[str]) -> Path:
    fallback = PROJECT_ROOT / "data" / default_subdir
    for base in _candidate_data_roots():
        if base.exists() and base.is_dir() and _matches_data_alias(base.name, aliases):
            return base
        direct = base / default_subdir
        if direct.exists():
            return direct
        if not base.exists() or not base.is_dir():
            continue
        for child in base.iterdir():
            if not _matches_data_alias(child.name, aliases):
                continue
            if child.is_dir():
                return child
            return base
    return fallback


def resolve_data_root(default_subdir: str, aliases: Iterable[str]) -> Path:
    return _resolve_data_root(default_subdir, aliases)


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is None:
        return DEFAULT_DEVICE
    return torch.device(device)


def get_model_state_size(model: Any) -> int:
    return int(getattr(model, "recurrent_state_size", getattr(model, "hidden_size")))


def get_zero_model_state(model: Any, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
    builder = getattr(model, "get_zero_recurrent_state", None)
    if callable(builder):
        return builder(int(batch_size))
    builder = getattr(model, "get_zero_hidden_state", None)
    if callable(builder):
        return builder(int(batch_size))
    target_device = resolve_device(device if device is not None else getattr(model, "device", None))
    return torch.zeros((get_model_state_size(model), int(batch_size)), dtype=torch.float32, device=target_device)


def is_local_rule_model(model: Any) -> bool:
    return callable(getattr(model, "run_one_cycle_and_update_directly_noloss", None))


def supports_fptt_surrogates(model: Any) -> bool:
    return (
        callable(getattr(model, "enable_fptt_surrogates", None))
        and callable(getattr(model, "reset_fptt_epoch_accumulators", None))
        and callable(getattr(model, "finalize_fptt_epoch", None))
    )


def to_tensor(
    array: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(array, dtype=dtype, device=device)


def softmax(logits: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if torch.is_tensor(logits):
        return torch.softmax(logits, dim=0)
    logits_shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    return exp_logits / (np.sum(exp_logits, axis=0, keepdims=True) + 1e-12)


def iterate_minibatches(
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    batch_size: int,
    rng: np.random.Generator,
) -> Iterable[Tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]]:
    if torch.is_tensor(inputs):
        if inputs.device.type == "cuda":
            seed = int(rng.integers(0, np.iinfo(np.int64).max, dtype=np.int64))
            gen = torch.Generator(device=inputs.device)
            gen.manual_seed(seed)
            indices_t = torch.randperm(inputs.shape[0], generator=gen, device=inputs.device)
        else:
            indices = rng.permutation(inputs.shape[0])
            indices_t = torch.as_tensor(indices, device=inputs.device)
        for start_idx in range(0, inputs.shape[0], batch_size):
            batch_indices = indices_t[start_idx : start_idx + batch_size]
            yield inputs[batch_indices], targets[batch_indices]
        return
    # Build the ordered index list [0, 1, 2, ..., N-1].
    indices = np.arange(inputs.shape[0])

    # Shuffle the indices in place to create a random minibatch order.
    rng.shuffle(indices)

    # Walk through the shuffled indices in `batch_size` chunks.
    for start_idx in range(0, inputs.shape[0], batch_size):
        # Slice out the indices for the current minibatch.
        batch_indices = indices[start_idx : start_idx + batch_size]

        # Yield the selected input/target batch with NumPy indexing.
        yield inputs[batch_indices], targets[batch_indices]


def split_train_val(
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    val_fraction: float,
    rng: np.random.Generator,
) -> Tuple[
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
]:
    total = inputs.shape[0]
    val_size = max(1, int(total * val_fraction))
    indices = rng.permutation(total)
    if torch.is_tensor(inputs):
        device = inputs.device
        val_idx = torch.as_tensor(indices[:val_size], device=device)
        train_idx = torch.as_tensor(indices[val_size:], device=device)
        return (
            inputs[train_idx],
            targets[train_idx],
            labels[train_idx],
            inputs[val_idx],
            targets[val_idx],
            labels[val_idx],
        )
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return (
        inputs[train_idx],
        targets[train_idx],
        labels[train_idx],
        inputs[val_idx],
        targets[val_idx],
        labels[val_idx],
    )


def split_train_val_grouped(
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    groups: np.ndarray | torch.Tensor,
    val_fraction: float,
    rng: np.random.Generator,
) -> Tuple[
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
]:
    if inputs.shape[0] != groups.shape[0]:
        raise ValueError(f"inputs and groups must align: {inputs.shape[0]} vs {groups.shape[0]}")

    groups_np = groups.detach().cpu().numpy() if torch.is_tensor(groups) else np.asarray(groups)
    unique_groups = np.unique(groups_np)
    if unique_groups.size < 2:
        return split_train_val(inputs, targets, labels, val_fraction, rng)

    val_group_count = max(1, int(unique_groups.size * val_fraction))
    val_group_count = min(val_group_count, unique_groups.size - 1)
    val_groups = rng.choice(unique_groups, size=val_group_count, replace=False)
    val_mask_np = np.isin(groups_np, val_groups)
    if not np.any(val_mask_np) or np.all(val_mask_np):
        return split_train_val(inputs, targets, labels, val_fraction, rng)

    if torch.is_tensor(inputs):
        device = inputs.device
        val_mask = torch.as_tensor(val_mask_np, device=device)
        train_idx = torch.where(~val_mask)[0]
        val_idx = torch.where(val_mask)[0]
        return (
            inputs[train_idx],
            targets[train_idx],
            labels[train_idx],
            inputs[val_idx],
            targets[val_idx],
            labels[val_idx],
        )

    train_idx = np.nonzero(~val_mask_np)[0]
    val_idx = np.nonzero(val_mask_np)[0]
    return (
        inputs[train_idx],
        targets[train_idx],
        labels[train_idx],
        inputs[val_idx],
        targets[val_idx],
        labels[val_idx],
    )


def build_repeated_targets(
    labels: np.ndarray | torch.Tensor,
    num_classes: int,
    time_steps: int,
) -> np.ndarray | torch.Tensor:
    if torch.is_tensor(labels):
        labels = labels.to(dtype=torch.long)
        onehot = torch.zeros(
            (labels.shape[0], num_classes),
            dtype=torch.float32,
            device=labels.device,
        )
        onehot.scatter_(1, labels.view(-1, 1), 1.0)
        return onehot.unsqueeze(2).repeat(1, 1, time_steps)
    onehot = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    onehot[np.arange(labels.shape[0]), labels] = 1.0
    return np.repeat(onehot[:, :, None], time_steps, axis=2)


def normalize_train_test(
    train_data: np.ndarray | torch.Tensor,
    test_data: np.ndarray | torch.Tensor,
) -> Tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
    if torch.is_tensor(train_data):
        mean = train_data.mean()
        std = train_data.std() + 1e-7
        return (train_data - mean) / std, (test_data - mean) / std
    mean = float(np.mean(train_data))
    std = float(np.std(train_data)) + 1e-7
    return (train_data - mean) / std, (test_data - mean) / std


def build_time_weights(time_steps: int, mode: str | None, min_weight: float = 0.05) -> np.ndarray | None:
    if mode is None:
        return None
    mode = mode.lower()
    if mode == "none":
        return None
    time_steps = max(1, int(time_steps))
    min_weight = float(max(min_weight, 1e-4))
    if mode in {"final", "last"}:
        weights = np.full(time_steps, min_weight, dtype=np.float32)
        weights[-1] = 1.0
        return weights
    if mode in {"late", "linear"}:
        return np.linspace(min_weight, 1.0, time_steps, dtype=np.float32)
    raise ValueError(f"Unknown time-weighting mode: {mode}")


def clip_gradients(grads: List[np.ndarray | torch.Tensor], max_norm: float) -> List[np.ndarray | torch.Tensor]:
    if max_norm <= 0:
        return grads
    if grads and torch.is_tensor(grads[0]):
        total_norm_sq = torch.zeros((), device=grads[0].device)
        for g in grads:
            total_norm_sq = total_norm_sq + torch.sum(g ** 2)
        total_norm = torch.sqrt(total_norm_sq)
        finite = torch.isfinite(total_norm)
        over_limit = total_norm > max_norm
        scale = torch.where(finite & over_limit, max_norm / (total_norm + 1e-8), torch.ones_like(total_norm))
        for g in grads:
            g.mul_(scale)
        return grads
    total_norm_sq = 0.0
    for g in grads:
        total_norm_sq += float(np.sum(g**2))
    total_norm = float(np.sqrt(total_norm_sq))
    if not np.isfinite(total_norm) or total_norm <= max_norm:
        return grads
    scale = max_norm / (total_norm + 1e-8)
    return [g * scale for g in grads]


def _count_elements(value: Any) -> int:
    if value is None:
        return 0
    if torch.is_tensor(value):
        return int(value.numel())
    return int(np.asarray(value).size)


def count_model_parameters(model: Any) -> int:
    if isinstance(model, torch.nn.Module):
        return int(sum(p.numel() for p in model.parameters()))
    total = 0
    for name in ("W_hh", "W_xh", "b_h", "W_hy", "b_y"):
        if hasattr(model, name):
            total += _count_elements(getattr(model, name))
    return total


def count_persistent_state(model: Any) -> int:
    custom_counter = getattr(model, "count_persistent_state_elems", None)
    if callable(custom_counter):
        try:
            return int(custom_counter())
        except Exception:
            pass
    total = 0
    for name in ("alpha_num", "alpha_den", "alpha_hat", "S_A2", "S_AB", "lambda_vals"):
        if hasattr(model, name):
            total += _count_elements(getattr(model, name))
    for name in ("fptt_Q_prev", "fptt_Q_sum", "fptt_Q_count"):
        if hasattr(model, name):
            total += _count_elements(getattr(model, name))
    if hasattr(model, "B_fb"):
        total += _count_elements(getattr(model, "B_fb"))
    regularizer = getattr(model, "_regularizer", None)
    if regularizer is not None and hasattr(regularizer, "_state"):
        for state in regularizer._state.values():
            total += _count_elements(state.get("sm"))
            total += _count_elements(state.get("lm"))
    return total


def estimate_model_complexity(model: Any) -> Dict[str, int]:
    params = count_model_parameters(model)
    state = count_persistent_state(model)
    return {"params": params, "state": state, "total": params + state}


def estimate_update_factor(model: Any, time_steps: int) -> int:
    time_steps = max(1, int(time_steps))
    if bool(getattr(model, "online_updates_per_step", False)):
        return time_steps
    if isinstance(model, (TorchCOLARNN, StandardEPropRNN, TorchUORORNN, TorchSnApRNN)):
        return time_steps
    if isinstance(model, (StrictFPTTClassifier, StrictFPTTRegressor)):
        parts = getattr(model, "parts", FPTT_PARTS)
        return len(build_chunk_schedule(time_steps, parts))
    if isinstance(model, TorchBPTTRNN):
        tbptt_steps = getattr(model, "tbptt_steps", None)
        if tbptt_steps is not None:
            tbptt_steps = int(tbptt_steps)
            if 0 < tbptt_steps < time_steps:
                return int(math.ceil(time_steps / tbptt_steps))
    return 1


def estimate_training_counts(
    model: Any,
    time_steps: int,
    batches_per_epoch: int,
    epochs: int,
) -> Dict[str, int]:
    batches = max(1, int(batches_per_epoch))
    epochs = max(1, int(epochs))
    time_steps = max(1, int(time_steps))
    update_factor = estimate_update_factor(model, time_steps)
    updates_per_epoch = update_factor * batches
    updates_total = updates_per_epoch * epochs
    steps_total = batches * epochs * time_steps
    return {
        "batches_per_epoch": batches,
        "time_steps": time_steps,
        "update_factor": update_factor,
        "updates_per_epoch": updates_per_epoch,
        "updates_total": updates_total,
        "steps_total": steps_total,
    }


def _current_grad_norm(model: Any) -> float | None:
    parameters_fn = getattr(model, "parameters", None)
    if parameters_fn is None or not callable(parameters_fn):
        return None
    total_norm_sq = 0.0
    has_grad = False
    try:
        for param in parameters_fn():
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            grad_t = grad.detach()
            if grad_t.is_sparse:
                grad_t = grad_t.coalesce().values()
            total_norm_sq += float(torch.sum(grad_t.float() ** 2).item())
            has_grad = True
    except Exception:
        return None
    if not has_grad:
        return None
    grad_norm = math.sqrt(max(total_norm_sq, 0.0))
    if not math.isfinite(grad_norm):
        return None
    return grad_norm


def _get_process_rss_bytes() -> int:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return 0
            return int(counters.WorkingSetSize)
        except Exception:
            return 0
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            parts = handle.read().strip().split()
        rss_pages = int(parts[1]) if len(parts) > 1 else 0
        return int(rss_pages * os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 0


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class _RSSSampler:
    def __init__(self, interval_sec: float = 0.001) -> None:
        self.interval_sec = max(1e-4, float(interval_sec))
        self.baseline_bytes = 0
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = _get_process_rss_bytes()
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval_sec)

    def __enter__(self) -> "_RSSSampler":
        self.baseline_bytes = _get_process_rss_bytes()
        self.peak_bytes = self.baseline_bytes
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._stop.set()
        self._thread.join(timeout=1.0)
        return False


def profile_update_cost(
    model: Any,
    inputs_batch: np.ndarray | torch.Tensor,
    targets_batch: np.ndarray | torch.Tensor,
    *,
    use_surrogates: bool,
    step_weights: np.ndarray | torch.Tensor | None,
) -> Dict[str, float]:
    flag = str(os.getenv("OLL_PROFILE_UPDATE_COST", "1")).strip().lower()
    if flag in {"0", "false", "no"}:
        return {}
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:
        print(f"[PROFILE] Skipping FLOPs/memory profiling: torch.profiler unavailable ({exc}).")
        return {}

    device = resolve_device(getattr(model, "device", None))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    inputs = to_tensor(inputs_batch, device=device, dtype=torch.float32)
    targets = to_tensor(targets_batch, device=device, dtype=torch.float32)
    batch_size = int(inputs.shape[0])
    time_steps = int(targets.shape[2])
    output_size = int(targets.shape[1])

    if hasattr(model, "step_weights"):
        model.step_weights = (
            to_tensor(step_weights, device=device, dtype=torch.float32) if step_weights is not None else None
        )

    if use_surrogates and hasattr(model, "enable_fptt_surrogates"):
        if getattr(model, "fptt_Q_prev", None) is None:
            Q0 = torch.full(
                (output_size, time_steps),
                1.0 / float(output_size),
                dtype=torch.float32,
                device=device,
            )
            model.enable_fptt_surrogates(time_steps, output_size, Q0)
        if hasattr(model, "reset_fptt_epoch_accumulators"):
            model.reset_fptt_epoch_accumulators(time_steps, output_size)

    update_factor = estimate_update_factor(model, time_steps)

    def _run_step() -> None:
        if is_local_rule_model(model):
            h_prev = get_zero_model_state(model, int(inputs.shape[0]), device)
            model.run_one_cycle_and_update_directly_noloss(inputs, targets, h_prev)
            return
        h_prev = get_zero_model_state(model, int(inputs.shape[0]), device)
        model.train_batch(inputs, targets, h_prev)

    use_cuda = bool(torch.cuda.is_available()) and getattr(device, "type", "") == "cuda"
    activities: List[Any] = [ProfilerActivity.CPU]
    if use_cuda:
        activities.append(ProfilerActivity.CUDA)

    sampler: _RSSSampler | None = None
    peak_cuda_bytes = 0
    delta_cuda_bytes = 0
    peak_cuda_reserved_bytes = 0
    delta_cuda_reserved_bytes = 0
    peak_cpu_alloc_delta_bytes = 0
    prof = None
    if use_cuda:
        torch.cuda.synchronize(device)
        baseline_cuda_alloc = int(torch.cuda.memory_allocated(device))
        baseline_cuda_reserved = int(torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
        with profile(
            activities=activities,
            with_flops=True,
            profile_memory=False,
            record_shapes=False,
        ) as prof:
            _run_step()
        torch.cuda.synchronize(device)
        peak_cuda_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_cuda_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
        delta_cuda_bytes = max(0, peak_cuda_bytes - baseline_cuda_alloc)
        delta_cuda_reserved_bytes = max(0, peak_cuda_reserved_bytes - baseline_cuda_reserved)
    else:
        sampler = _RSSSampler()
        with sampler:
            with profile(
                activities=activities,
                with_flops=True,
                profile_memory=True,
                record_shapes=False,
            ) as prof:
                _run_step()
        running = 0
        peak = 0
        for evt in prof.events():
            mem = getattr(evt, "self_cpu_memory_usage", 0)
            if not mem:
                continue
            running += int(mem)
            if running > peak:
                peak = running
        peak_cpu_alloc_delta_bytes = max(0, int(peak))

    if prof is None:
        return {}

    total_flops = 0.0
    for event in prof.key_averages():
        flops = getattr(event, "flops", None)
        if flops:
            total_flops += float(flops)

    peak_rss_bytes = int(sampler.peak_bytes) if sampler is not None else 0
    baseline_rss_bytes = int(sampler.baseline_bytes) if sampler is not None else 0
    delta_rss_bytes = max(0, peak_rss_bytes - baseline_rss_bytes)

    flops_per_step = total_flops / max(1, time_steps)
    flops_per_update = total_flops / max(1, update_factor)

    return {
        "update_profile_batch_size": float(batch_size),
        "update_flops": float(total_flops),
        "update_flops_per_step": float(flops_per_step),
        "update_flops_per_update": float(flops_per_update),
        "update_peak_rss_bytes": float(peak_rss_bytes),
        "update_peak_rss_delta_bytes": float(delta_rss_bytes),
        "update_peak_cpu_alloc_delta_bytes": float(peak_cpu_alloc_delta_bytes),
        "update_peak_cuda_bytes": float(peak_cuda_bytes),
        "update_peak_cuda_delta_bytes": float(delta_cuda_bytes),
        "update_peak_cuda_reserved_bytes": float(peak_cuda_reserved_bytes),
        "update_peak_cuda_reserved_delta_bytes": float(delta_cuda_reserved_bytes),
    }


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "task"


def resolve_plot_context(
    args: argparse.Namespace,
    task_label: str,
) -> Tuple[Path, str]:
    plot_path = getattr(args, "plot_path", None)
    plot_dir = getattr(args, "plot_dir", None)
    plot_tag = getattr(args, "plot_tag", None)
    task_slug = _slugify(task_label)

    if plot_path:
        base = Path(plot_path)
        plot_dir = base.parent
        plot_tag = base.stem or task_slug
    else:
        if plot_dir is None:
            plot_dir = Path("plots") / task_slug
        else:
            plot_dir = Path(plot_dir)
        if not plot_tag:
            plot_tag = time.strftime("%Y%m%d_%H%M%S")

    plot_dir.mkdir(parents=True, exist_ok=True)
    return plot_dir, plot_tag


def build_plot_path(plot_dir: Path, plot_tag: str, suffix: str) -> str:
    safe_suffix = _slugify(suffix)
    return str(plot_dir / f"{plot_tag}_{safe_suffix}.png")


def add_plot_output_args(parser: argparse.ArgumentParser) -> None:
    add_operational_mode_args(parser)
    parser.add_argument("--plot-path", type=str, default=None)
    parser.add_argument("--plot-dir", type=str, default=None)
    parser.add_argument("--plot-tag", type=str, default=None)
    parser.add_argument("--wandb-dir", "--tensorboard-dir", dest="wandb_dir", type=str, default=None)
    parser.add_argument("--no-wandb", "--no-tensorboard", dest="no_wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-job-type", type=str, default=None)
    parser.add_argument("--wandb-tags", type=str, default=None)
    parser.add_argument("--wandb-notes", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None)
    parser.add_argument("--no-wandb-save-code", action="store_true")
    parser.add_argument(
        "--cola-impl",
        type=str,
        choices=["autodiff", "manual"],
        default=None,
        help="Select the COLA implementation path. Defaults to COLA_IMPL env or autodiff.",
    )


def resolve_wandb_dir(
    args: argparse.Namespace,
    *,
    plot_dir: Path | None,
    plot_tag: str | None,
) -> Path | None:
    if bool(getattr(args, "no_wandb", False)) or bool(getattr(args, "no_tensorboard", False)):
        return None
    explicit = getattr(args, "wandb_dir", None) or getattr(args, "tensorboard_dir", None)
    if explicit:
        path = Path(explicit)
        path.mkdir(parents=True, exist_ok=True)
        return path
    if plot_dir is None or plot_tag is None:
        return None
    path = plot_dir / f"{plot_tag}_wandb"
    path.mkdir(parents=True, exist_ok=True)
    return path


resolve_tensorboard_dir = resolve_wandb_dir


def add_next4_export_args(
    parser: argparse.ArgumentParser,
    *,
    default_experiment: str = DEFAULT_NEXT4_EXPERIMENT,
    default_variant: str = DEFAULT_NEXT4_VARIANT,
    default_phase: str = DEFAULT_NEXT4_PHASE,
) -> None:
    parser.add_argument(
        "--next4-root",
        type=str,
        default=None,
        help="Root directory for Next_4 unified exports. Disabled when omitted.",
    )
    parser.add_argument(
        "--next4-experiment",
        type=str,
        default=default_experiment,
        help="Experiment id used under the Next_4 export root.",
    )
    parser.add_argument(
        "--next4-variant",
        type=str,
        default=default_variant,
        help="Variant id used under the Next_4 export root.",
    )
    parser.add_argument(
        "--next4-phase",
        type=str,
        default=default_phase,
        help="Phase label stored in the Next_4 manifest.",
    )
    parser.add_argument(
        "--next4-checkpoints",
        type=str,
        default=None,
        help="Comma-separated checkpoint fractions or percentages. Default: 0,10,25,50,75,100.",
    )
    parser.add_argument(
        "--next4-notes",
        type=str,
        default=None,
        help="Optional free-form note stored in the Next_4 manifest.",
    )


def parse_gain_grid(gains_spec: str | None, default_values: Iterable[float]) -> np.ndarray:
    gains_default = np.asarray(list(default_values), dtype=np.float32)
    if gains_spec:
        gains = np.array([float(x) for x in str(gains_spec).split(",") if str(x).strip()], dtype=np.float32)
        if gains.size != 0:
            return gains
    return gains_default


def set_global_seed(seed: int, deterministic_cudnn: bool = True) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def configure_runtime_backend(args: Any | None = None) -> str:
    runtime_opt = "none"
    if args is not None:
        runtime_opt = str(getattr(args, "runtime_opt", runtime_opt) or runtime_opt)
    env_opt = str(os.environ.get("COLA_RUNTIME_OPT", "")).strip()
    if env_opt:
        runtime_opt = env_opt
    runtime_opt = runtime_opt.strip().lower()
    if not runtime_opt:
        runtime_opt = "none"
    if runtime_opt == "none":
        return runtime_opt
    if runtime_opt == "compile":
        return runtime_opt
    if runtime_opt == "cuda_graph":
        return runtime_opt
    if runtime_opt != "tf32":
        raise ValueError(f"Unsupported runtime_opt: {runtime_opt}")
    if torch.cuda.is_available():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    return runtime_opt


def _find_git_root(start: Path) -> Path | None:
    for cand in (start, *start.parents):
        if (cand / ".git").exists():
            return cand
    return None


def collect_environment_info() -> Dict[str, Any]:
    git_commit = None
    git_dirty = None
    git_root = _find_git_root(Path(__file__).resolve())
    if git_root is not None:
        try:
            git_commit = (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=str(git_root),
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                .strip()
            )
            git_dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=str(git_root),
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except Exception:
            git_commit = None
            git_dirty = None

    cudnn_version = None
    try:
        cudnn_version = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    except Exception:
        cudnn_version = None

    deterministic_algos = None
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        deterministic_algos = bool(torch.are_deterministic_algorithms_enabled())

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_version,
        "cudnn_deterministic": getattr(torch.backends.cudnn, "deterministic", None)
        if hasattr(torch.backends, "cudnn")
        else None,
        "cudnn_benchmark": getattr(torch.backends.cudnn, "benchmark", None)
        if hasattr(torch.backends, "cudnn")
        else None,
        "torch_deterministic_algorithms": deterministic_algos,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def save_results_summary(
    task_label: str,
    metric_label: str,
    results: Dict[str, Dict[str, Any]],
    plot_dir: Path,
    plot_tag: str,
    *,
    run_config: Dict[str, Any] | None = None,
    env_info: Dict[str, Any] | None = None,
) -> None:
    if not plot_dir:
        return

    run_config = run_config or {}
    env_info = env_info or collect_environment_info()

    def _csv_value(value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, (str, int, float, bool)):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            return str(value)

    rows: List[Dict[str, Any]] = []
    for name, data in results.items():
        row: Dict[str, Any] = {
            "task": task_label,
            "metric_label": metric_label,
            "method": name,
        }
        for k, v in run_config.items():
            row[f"cfg_{k}"] = _csv_value(v)
        for k, v in env_info.items():
            row[f"env_{k}"] = _csv_value(v)

        row.update(
            {
                "method": name,
                "metric": data.get("metric"),
                "val_metric": data.get("val_metric"),
                "val_loss": data.get("val_loss"),
                "best_epoch": data.get("best_epoch"),
                "best_test_acc": data.get("best_test_acc"),
                "best_test_epoch": data.get("best_test_epoch"),
                "lyap_pre": data.get("lyap_pre"),
                "lyap_post": data.get("lyap_post"),
                "runtime_sec": data.get("runtime_sec"),
                "train_runtime_sec": data.get("train_runtime_sec"),
                "eval_runtime_sec": data.get("eval_runtime_sec"),
                "runtime_per_update_sec": data.get("runtime_per_update_sec"),
                "runtime_per_step_sec": data.get("runtime_per_step_sec"),
                "batches_per_epoch": data.get("batches_per_epoch"),
                "time_steps": data.get("time_steps"),
                "update_factor": data.get("update_factor"),
                "updates_per_epoch": data.get("updates_per_epoch"),
                "updates_total": data.get("updates_total"),
                "steps_total": data.get("steps_total"),
                "complexity_params": data.get("complexity_params"),
                "complexity_state": data.get("complexity_state"),
                "complexity_total": data.get("complexity_total"),
                "update_profile_batch_size": data.get("update_profile_batch_size"),
                "update_flops": data.get("update_flops"),
                "update_flops_per_step": data.get("update_flops_per_step"),
                "update_flops_per_update": data.get("update_flops_per_update"),
                "update_peak_rss_bytes": data.get("update_peak_rss_bytes"),
                "update_peak_rss_delta_bytes": data.get("update_peak_rss_delta_bytes"),
                "update_peak_cpu_alloc_delta_bytes": data.get("update_peak_cpu_alloc_delta_bytes"),
                "update_peak_cuda_bytes": data.get("update_peak_cuda_bytes"),
                "update_peak_cuda_delta_bytes": data.get("update_peak_cuda_delta_bytes"),
                "update_peak_cuda_reserved_bytes": data.get("update_peak_cuda_reserved_bytes"),
                "update_peak_cuda_reserved_delta_bytes": data.get("update_peak_cuda_reserved_delta_bytes"),
                "history_len": len(data.get("history", [])),
            }
        )
        hparams = data.get("hparams")
        if isinstance(hparams, dict):
            for k, v in hparams.items():
                row[f"hp_{k}"] = _csv_value(v)

        rows.append(row)

    csv_path = plot_dir / f"{plot_tag}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            preferred = [
                "task",
                "metric_label",
                "method",
                "metric",
                "val_metric",
                "val_loss",
                "best_epoch",
                "best_test_acc",
                "best_test_epoch",
                "lyap_pre",
                "lyap_post",
                "runtime_sec",
                "train_runtime_sec",
                "eval_runtime_sec",
                "runtime_per_update_sec",
                "runtime_per_step_sec",
                "batches_per_epoch",
                "time_steps",
                "update_factor",
                "updates_per_epoch",
                "updates_total",
                "steps_total",
                "complexity_params",
                "complexity_state",
                "complexity_total",
                "update_profile_batch_size",
                "update_flops",
                "update_flops_per_step",
                "update_flops_per_update",
                "update_peak_rss_bytes",
                "update_peak_rss_delta_bytes",
                "update_peak_cpu_alloc_delta_bytes",
                "update_peak_cuda_bytes",
                "update_peak_cuda_delta_bytes",
                "update_peak_cuda_reserved_bytes",
                "update_peak_cuda_reserved_delta_bytes",
                "history_len",
            ]
            all_keys = set().union(*(row.keys() for row in rows))
            fieldnames: List[str] = []
            for key in preferred:
                if key in all_keys:
                    fieldnames.append(key)
                    all_keys.remove(key)
            fieldnames.extend(sorted(all_keys))
        else:
            fieldnames = []
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    json_path = plot_dir / f"{plot_tag}_summary.json"
    payload = {
        "schema_version": 2,
        "task": task_label,
        "metric_label": metric_label,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_config": run_config,
        "environment": env_info,
        "results": results,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _maybe_build_next4_context(
    args: argparse.Namespace,
    run_config: Dict[str, Any],
    metric_label: str,
    methods: Iterable[str],
) -> Any | None:
    if not next4_export_requested(args):
        return None
    experiment = str(getattr(args, "next4_experiment", DEFAULT_NEXT4_EXPERIMENT)).strip() or DEFAULT_NEXT4_EXPERIMENT
    variant = str(getattr(args, "next4_variant", DEFAULT_NEXT4_VARIANT)).strip() or DEFAULT_NEXT4_VARIANT
    phase = str(getattr(args, "next4_phase", DEFAULT_NEXT4_PHASE)).strip() or DEFAULT_NEXT4_PHASE
    checkpoint_spec = getattr(args, "next4_checkpoints", None)
    notes = getattr(args, "next4_notes", None)
    task_id = str(run_config.get("task_id") or getattr(args, "task", "task"))
    task_name = str(run_config.get("task_name") or task_id)
    run_config["next4_export"] = {
        "enabled": True,
        "experiment": experiment,
        "variant": variant,
        "phase": phase,
        "checkpoint_spec": checkpoint_spec,
    }
    context = build_next4_export_context(
        root=str(getattr(args, "next4_root")),
        experiment=experiment,
        variant=variant,
        phase=phase,
        task_id=task_id,
        task_name=task_name,
        seed=int(getattr(args, "seed", 0)),
        metric_label=metric_label,
        run_config=run_config,
        methods=list(methods),
        checkpoint_fraction_spec=checkpoint_spec,
        notes=notes,
    )
    run_config["next4_export"]["root_dir"] = str(context.root_dir)
    run_config["next4_export"]["manifest_path"] = str(context.manifest_path)
    context.manifest["run_config"] = run_config
    context.write_manifest()
    return context


def _append_next4_epoch_artifact(
    export_ctx: Any | None,
    method_name: str,
    *,
    model: Any,
    epoch: int,
    total_epochs: int,
    train_runtime_sec_cum: float,
    eval_runtime_sec_cum: float,
    val_metric: float | None,
    val_loss: float | None,
    best_epoch: int | None,
    best_val_metric: float | None,
    lambda_epoch: float | None,
    note: str,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any] | None:
    if export_ctx is None:
        return None
    record = build_epoch_summary_record(
        epoch=epoch,
        total_epochs=total_epochs,
        train_runtime_sec_cum=train_runtime_sec_cum,
        eval_runtime_sec_cum=eval_runtime_sec_cum,
        val_metric=val_metric,
        val_loss=val_loss,
        best_epoch=best_epoch,
        best_val_metric=best_val_metric,
        lambda_epoch=lambda_epoch,
        extra=extra,
    )
    export_ctx.append_epoch_summary(method_name, record)
    metric_snapshot = {
        "val_metric": _finite_float_or_none(val_metric),
        "val_loss": _finite_float_or_none(val_loss),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_val_metric": _finite_float_or_none(best_val_metric),
        "lambda_max": _finite_float_or_none(lambda_epoch),
    }
    if extra:
        for key, value in extra.items():
            if key.startswith("test_") or key.endswith("_metric") or key.endswith("_loss"):
                metric_snapshot[str(key)] = value
    export_ctx.maybe_save_checkpoint(
        method_name,
        model=model,
        epoch=epoch,
        total_epochs=total_epochs,
        note=note,
        metric_snapshot=metric_snapshot,
    )
    return record


def _build_next4_final_summary(
    *,
    method_name: str,
    metric_label: str,
    result: Dict[str, Any],
    run_config: Dict[str, Any],
    env_info: Dict[str, Any],
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    summary = {
        "schema_version": 1,
        "record_type": "final_summary",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": method_name,
        "metric_label": metric_label,
        "metric": _finite_float_or_none(result.get("metric")),
        "val_metric": _finite_float_or_none(result.get("val_metric")),
        "val_loss": _finite_float_or_none(result.get("val_loss")),
        "best_epoch": None if result.get("best_epoch") is None else int(result.get("best_epoch")),
        "lyap_pre": _finite_float_or_none(result.get("lyap_pre")),
        "lyap_post": _finite_float_or_none(result.get("lyap_post")),
        "result": result,
        "run_config": run_config,
        "environment": env_info,
    }
    if extra:
        summary["extra"] = extra
    return summary


def _register_next4_artifacts(export_ctx: Any | None, artifacts: Dict[str, Any] | None) -> None:
    if export_ctx is None or not artifacts:
        return
    for key, value in artifacts.items():
        export_ctx.update_manifest_artifact(str(key), value)


def ensure_python_package(import_name: str, package_name: str | None = None) -> bool:
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        pass

    pkg = package_name or import_name
    try:
        print(f"[SETUP] Installing missing package: {pkg}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
        importlib.import_module(import_name)
        return True
    except Exception as exc:
        print(f"[SETUP] Failed to install {pkg}: {exc}")
        return False


def calculate_lyapunov_exponent_numpy(
    model: Any,
    driver_input: np.ndarray | torch.Tensor,
) -> float:
    custom_lyapunov = getattr(model, "calculate_lyapunov_exponent", None)
    if callable(custom_lyapunov):
        return float(custom_lyapunov(driver_input))

    n_hidden = int(model.hidden_size)
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    for attr in ("W_hh", "_W_hh"):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if torch.is_tensor(value):
                device = value.device
                break

    W_hh = to_tensor(getattr(model, "W_hh"), device, dtype=torch.float64)
    W_xh = to_tensor(getattr(model, "W_xh"), device, dtype=torch.float64)
    b_h = to_tensor(getattr(model, "b_h"), device, dtype=torch.float64).reshape(-1, 1)

    h = torch.zeros((n_hidden, 1), dtype=torch.float64, device=device)
    Q = torch.eye(n_hidden, dtype=torch.float64, device=device)
    log_r_diag_sum = torch.zeros(n_hidden, dtype=torch.float64, device=device)
    log_floor = 1e-12

    driver = to_tensor(driver_input, device, dtype=torch.float64)
    if driver.ndim == 1:
        driver = driver[:, None]
    time_steps = int(driver.shape[1])
    if time_steps < LYAPUNOV_MIN_STEPS:
        reps = int(math.ceil(LYAPUNOV_MIN_STEPS / max(time_steps, 1)))
        driver = driver.repeat(1, reps)
        time_steps = int(driver.shape[1])
    for t in range(time_steps):
        I_t = driver[:, t].reshape(-1, 1)
        x_t = W_hh @ h + W_xh @ I_t + b_h
        h_next = torch.tanh(x_t)

        phi_prime = (1.0 - h_next**2).flatten()
        jacobian = phi_prime[:, None] * W_hh

        Z = jacobian @ Q
        try:
            Q, R = torch.linalg.qr(Z)
        except RuntimeError:
            return float("nan")

        r_diag_abs = torch.abs(torch.diag(R))
        log_r_diag_sum = log_r_diag_sum + torch.log(torch.clamp(r_diag_abs, min=log_floor))
        h = h_next

    lyaps = log_r_diag_sum / max(time_steps, 1)
    return float(torch.max(lyaps).item())


def build_lyapunov_driver(
    inputs: np.ndarray | torch.Tensor, max_samples: int = 32
) -> np.ndarray | torch.Tensor:
    """Pick a representative sequence for Lyapunov scans using the median norm."""
    sample_count = min(max_samples, inputs.shape[0])
    if torch.is_tensor(inputs):
        samples = inputs[:sample_count]
        if sample_count <= 1:
            return samples[0]
        flat = samples.reshape(sample_count, -1)
        norms = torch.norm(flat, dim=1)
        median_idx = torch.argsort(norms)[sample_count // 2]
        return samples[median_idx]
    samples_np = inputs[:sample_count]
    if sample_count <= 1:
        return samples_np[0]
    flat = samples_np.reshape(sample_count, -1)
    norms = np.linalg.norm(flat, axis=1)
    median_idx = np.argsort(norms)[sample_count // 2]
    return samples_np[median_idx]


def build_lm_lyapunov_driver(
    data: np.ndarray | torch.Tensor,
    vocab_size: int,
    block_size: int,
    seed: int,
) -> np.ndarray | torch.Tensor:
    rng = np.random.default_rng(seed)
    driver_inputs = None
    for inputs, _ in batch_iterator(data, vocab_size, block_size, batch_size=8, steps=1, rng=rng):
        if torch.is_tensor(inputs):
            flat = inputs.reshape(inputs.shape[0], -1)
            norms = torch.norm(flat, dim=1)
            median_idx = torch.argsort(norms)[inputs.shape[0] // 2]
            driver_inputs = inputs[median_idx]
        else:
            flat = inputs.reshape(inputs.shape[0], -1)
            norms = np.linalg.norm(flat, axis=1)
            median_idx = np.argsort(norms)[inputs.shape[0] // 2]
            driver_inputs = inputs[median_idx]
        break
    if driver_inputs is None:
        if torch.is_tensor(data):
            driver_inputs = torch.zeros((vocab_size, block_size), dtype=torch.float32, device=data.device)
        else:
            driver_inputs = np.zeros((vocab_size, block_size), dtype=np.float32)
    return driver_inputs


def _apply_icml_plot_style() -> None:
    try:
        import matplotlib as mpl
    except Exception:
        return

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.weight": "normal",
            "axes.labelsize": 11,
            "axes.labelweight": "normal",
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.titlesize": 14,
            "figure.titleweight": "normal",
            "legend.fontsize": 9,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )


def _lyapunov_plot_enabled() -> bool:
    flag = str(os.getenv("OLL_PHYSICAL_PROBE_NO_LYAPUNOV", "")).strip().lower()
    return flag not in {"1", "true", "yes"}


def _method_palette(count: int) -> List[str]:
    base = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#F0E442",
        "#999999",
    ]
    return [base[idx % len(base)] for idx in range(max(0, count))]


def _save_figure(fig: Any, path: str | Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.2)


def plot_comparison_results(
    task_label: str,
    results: Dict[str, Dict[str, Any]],
    metric_label: str,
    history_label: str | None,
    higher_is_better: bool,
    plot_dir: Path,
    plot_tag: str,
    show: bool,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping plot: matplotlib unavailable ({exc}).")
        return
    _apply_icml_plot_style()

    names = list(results.keys())
    if not names:
        return

    colors = _method_palette(len(names))
    x = np.arange(len(names))

    metric_values = [results[name]["metric"] for name in names]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
    bars = ax.bar(x, metric_values, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
    better_note = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(f"{task_label}: Final Performance ({better_note})", fontsize=12, fontweight="normal")
    ax.set_ylabel(metric_label, fontsize=12, fontweight="normal")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
    for bar, val in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    metric_path = build_plot_path(plot_dir, plot_tag, "metric")
    _save_figure(fig, metric_path)
    print(f"[PLOT] Saved metric plot to {metric_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    if _lyapunov_plot_enabled():
        lyap_pre = [results[name].get("lyap_pre", float("nan")) for name in names]
        lyap_post = [results[name].get("lyap_post", float("nan")) for name in names]
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        width = 0.32
        ax.bar(x - width / 2.0, lyap_pre, width, label="Pre", color=colors, alpha=0.4, zorder=3)
        ax.bar(x + width / 2.0, lyap_post, width, label="Post", color=colors, alpha=0.9, zorder=3)
        ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.0, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_title(f"{task_label}: Lyapunov (pre/post)", fontsize=12, fontweight="normal")
        ax.set_ylabel("Lyap max", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        ax.legend(fontsize=9)
        lyap_path = build_plot_path(plot_dir, plot_tag, "lyapunov")
        _save_figure(fig, lyap_path)
        print(f"[PLOT] Saved lyapunov plot to {lyap_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
    else:
        print("[PLOT] Lyapunov plot disabled by OLL_PHYSICAL_PROBE_NO_LYAPUNOV.")

    histories = [results[name].get("history", []) for name in names]
    has_history = any(len(h) > 0 for h in histories)
    if has_history:
        markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
        fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
        for idx, (name, history, color) in enumerate(zip(names, histories, colors)):
            if not history:
                continue
            epochs = np.arange(1, len(history) + 1)
            mark_every = max(1, len(history) // 10)
            ax.plot(
                epochs,
                history,
                label=name,
                color=color,
                linewidth=2.0,
                marker=markers[idx % len(markers)],
                markersize=4,
                markevery=mark_every,
            )
        ax.set_xlabel("Epoch", fontsize=12, fontweight="normal")
        ax.set_ylabel(history_label or metric_label, fontsize=12, fontweight="normal")
        ax.set_title(f"{task_label}: Learning Curve", fontsize=12, fontweight="normal")
        ax.grid(True, linestyle=":", linewidth=0.7)
        ax.tick_params(axis="x", labelsize=10)
        ax.tick_params(axis="y", labelsize=10)
        ncol = min(3, max(1, len(names)))
        ax.legend(fontsize=9, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 1.22))
        curve_path = build_plot_path(plot_dir, plot_tag, "curve")
        _save_figure(fig, curve_path)
        print(f"[PLOT] Saved learning-curve plot to {curve_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


def plot_scan_results(
    task_label: str,
    gains: Iterable[float],
    metric_values: Iterable[float],
    metric_label: str,
    lyap_pre: Iterable[float] | None,
    lyap_post: Iterable[float] | None,
    plot_dir: Path,
    plot_tag: str,
    show: bool,
    best_g: float | None = None,
    higher_is_better: bool = True,
    aux_values: Iterable[float] | None = None,
    aux_label: str | None = None,
    suffix: str = "scan_lyapunov",
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping scan plot: matplotlib unavailable ({exc}).")
        return
    if plot_dir is None:
        return
    _apply_icml_plot_style()

    gains_arr = np.asarray(list(gains), dtype=float)
    metric_arr = np.asarray(list(metric_values), dtype=float)
    if gains_arr.size == 0 or metric_arr.size == 0:
        return
    count = min(gains_arr.size, metric_arr.size)
    gains_arr = gains_arr[:count]
    metric_arr = metric_arr[:count]

    order = np.argsort(gains_arr)
    gains_arr = gains_arr[order]
    metric_arr = metric_arr[order]

    aux_arr = None
    if aux_values is not None:
        aux_arr = np.asarray(list(aux_values), dtype=float)[:count][order]
    lyap_pre_arr = None
    if lyap_pre is not None:
        lyap_pre_arr = np.asarray(list(lyap_pre), dtype=float)[:count][order]
    lyap_post_arr = None
    if lyap_post is not None:
        lyap_post_arr = np.asarray(list(lyap_post), dtype=float)[:count][order]

    lyap_enabled = _lyapunov_plot_enabled()
    if lyap_enabled:
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), constrained_layout=True)
        ax_metric = axes[0]
    else:
        fig, ax_metric = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    ax_metric.plot(gains_arr, metric_arr, color="#0072B2", marker="o", label=metric_label)
    if best_g is not None and np.isfinite(best_g):
        ax_metric.axvline(
            float(best_g),
            color="crimson",
            linestyle="--",
            linewidth=1.0,
            label=f"best g={best_g:.3f}",
        )
    ax_metric.set_ylabel(metric_label)
    note = "higher is better" if higher_is_better else "lower is better"
    ax_metric.set_title(f"{task_label}: Scan ({note})", fontsize=12, fontweight="normal")
    ax_metric.grid(True, axis="y", linestyle=":", linewidth=0.7)
    handles, labels = ax_metric.get_legend_handles_labels()
    if aux_arr is not None and aux_label:
        ax_aux = ax_metric.twinx()
        ax_aux.plot(gains_arr, aux_arr, color="#D55E00", marker="s", label=aux_label)
        ax_aux.set_ylabel(aux_label)
        handles2, labels2 = ax_aux.get_legend_handles_labels()
        handles += handles2
        labels += labels2
    if handles:
        ax_metric.legend(handles, labels, fontsize=9, loc="best")

    if lyap_enabled:
        ax_lyap = axes[1]
        has_lyap = False
        if lyap_pre_arr is not None and np.any(np.isfinite(lyap_pre_arr)):
            ax_lyap.plot(gains_arr, lyap_pre_arr, color="#56B4E9", marker="o", label="Lyap pre")
            has_lyap = True
        if lyap_post_arr is not None and np.any(np.isfinite(lyap_post_arr)):
            ax_lyap.plot(gains_arr, lyap_post_arr, color="#009E73", marker="s", label="Lyap post")
            has_lyap = True
        ax_lyap.axhline(0.0, color="crimson", linestyle="--", linewidth=1.0)
        if best_g is not None and np.isfinite(best_g):
            ax_lyap.axvline(float(best_g), color="crimson", linestyle="--", linewidth=1.0)
        ax_lyap.set_xlabel("Gain g")
        ax_lyap.set_ylabel("Lyapunov (max)")
        ax_lyap.grid(True, axis="y", linestyle=":", linewidth=0.7)
        if has_lyap:
            ax_lyap.legend(fontsize=9, loc="best")

    scan_suffix = suffix if lyap_enabled else suffix.replace("lyapunov", "metric")
    scan_path = build_plot_path(plot_dir, plot_tag, scan_suffix)
    _save_figure(fig, scan_path)
    if lyap_enabled:
        print(f"[PLOT] Saved scan plot to {scan_path}")
    else:
        print(f"[PLOT] Saved metric-only scan plot to {scan_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_cost_profile(
    task_label: str,
    results: Dict[str, Dict[str, Any]],
    plot_dir: Path,
    plot_tag: str,
    show: bool,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping cost plot: matplotlib unavailable ({exc}).")
        return
    _apply_icml_plot_style()

    names = list(results.keys())
    if not names:
        return

    params = [results[name].get("complexity_params") for name in names]
    state = [results[name].get("complexity_state") for name in names]
    runtime = [results[name].get("runtime_sec") for name in names]
    train_runtime = [results[name].get("train_runtime_sec") for name in names]
    eval_runtime = [results[name].get("eval_runtime_sec") for name in names]
    runtime_per_update = [results[name].get("runtime_per_update_sec") for name in names]
    runtime_per_step = [results[name].get("runtime_per_step_sec") for name in names]

    has_complexity = any(v is not None for v in params) or any(v is not None for v in state)
    has_runtime = any(v is not None for v in runtime) or any(v is not None for v in train_runtime)
    has_runtime_per_update = any(v is not None for v in runtime_per_update)
    has_runtime_per_step = any(v is not None for v in runtime_per_step)
    if not has_complexity and not has_runtime and not has_runtime_per_update and not has_runtime_per_step:
        return

    colors = _method_palette(len(names))
    x = np.arange(len(names))

    def _scale_time(values: np.ndarray) -> Tuple[np.ndarray, str]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return values, "s"
        max_val = float(np.max(finite))
        if max_val < 1e-3:
            return values * 1e6, "us"
        if max_val < 1.0:
            return values * 1e3, "ms"
        return values, "s"

    if has_complexity:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        params_arr = np.array([float(v) if v is not None else 0.0 for v in params])
        state_arr = np.array([float(v) if v is not None else 0.0 for v in state])
        params_m = params_arr / 1e6
        state_m = state_arr / 1e6
        ax.bar(x, params_m, color=colors, edgecolor="black", linewidth=0.3, label="Params", zorder=3)
        if np.any(state_m > 0):
            ax.bar(
                x,
                state_m,
                bottom=params_m,
                color="0.7",
                edgecolor="black",
                linewidth=0.3,
                label="State",
                zorder=3,
            )
        totals = params_m + state_m
        for xi, total in zip(x, totals):
            ax.text(xi, total, f"{total:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel("Elements (M)")
        ax.set_title(f"{task_label}: Model Size (params + persistent state)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        if np.any(state_m > 0):
            ax.legend(fontsize=9)
        complexity_path = build_plot_path(plot_dir, plot_tag, "complexity")
        _save_figure(fig, complexity_path)
        print(f"[PLOT] Saved complexity plot to {complexity_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_runtime:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        use_train_runtime = any(v is not None for v in train_runtime)
        runtime_source = train_runtime if use_train_runtime else runtime
        runtime_arr = np.array([float(v) if v is not None else float("nan") for v in runtime_source])
        runtime_clean = np.nan_to_num(runtime_arr, nan=0.0)
        if use_train_runtime:
            eval_arr = np.array([float(v) if v is not None else 0.0 for v in eval_runtime])
            has_eval = np.any(eval_arr > 0)
        else:
            eval_arr = np.zeros_like(runtime_clean)
            has_eval = False

        if use_train_runtime:
            ax.bar(x, runtime_clean, color=colors, edgecolor="black", linewidth=0.3, zorder=3, label="Train")
        else:
            ax.bar(x, runtime_clean, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        if has_eval:
            ax.bar(
                x,
                eval_arr,
                bottom=runtime_clean,
                color="0.85",
                edgecolor="black",
                linewidth=0.3,
                zorder=3,
                label="Eval",
            )
        totals = runtime_clean + (eval_arr if has_eval else 0.0)
        for xi, base, total in zip(x, runtime_arr, totals):
            label = "n/a" if not np.isfinite(base) else f"{total:.2f}s"
            y = 0.0 if not np.isfinite(base) else total
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel("Seconds")
        if use_train_runtime:
            title = (
                f"{task_label}: Runtime (train + eval, fixed epochs)"
                if has_eval
                else f"{task_label}: Runtime (train, fixed epochs)"
            )
        else:
            title = f"{task_label}: Runtime"
        ax.set_title(title, fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        if has_eval:
            ax.legend(fontsize=9)
        runtime_path = build_plot_path(plot_dir, plot_tag, "runtime")
        _save_figure(fig, runtime_path)
        print(f"[PLOT] Saved runtime plot to {runtime_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_runtime_per_update:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        per_update_arr = np.array([float(v) if v is not None else float("nan") for v in runtime_per_update])
        scaled_vals, unit = _scale_time(per_update_arr)
        scaled_vals = np.nan_to_num(scaled_vals, nan=0.0)
        ax.bar(x, scaled_vals, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        for xi, raw, scaled in zip(x, per_update_arr, scaled_vals):
            label = "n/a" if not np.isfinite(raw) else f"{scaled:.2f}{unit}"
            y = 0.0 if not np.isfinite(raw) else scaled
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(f"Time per update ({unit})")
        ax.set_title(f"{task_label}: Runtime per Update (method-specific)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        per_update_path = build_plot_path(plot_dir, plot_tag, "runtime_per_update")
        _save_figure(fig, per_update_path)
        print(f"[PLOT] Saved per-update runtime plot to {per_update_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_runtime_per_step:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        per_step_arr = np.array([float(v) if v is not None else float("nan") for v in runtime_per_step])
        scaled_vals, unit = _scale_time(per_step_arr)
        scaled_vals = np.nan_to_num(scaled_vals, nan=0.0)
        ax.bar(x, scaled_vals, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        for xi, raw, scaled in zip(x, per_step_arr, scaled_vals):
            label = "n/a" if not np.isfinite(raw) else f"{scaled:.2f}{unit}"
            y = 0.0 if not np.isfinite(raw) else scaled
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(f"Time per step ({unit})")
        ax.set_title(f"{task_label}: Runtime per Step (normalized)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        per_step_path = build_plot_path(plot_dir, plot_tag, "runtime_per_step")
        _save_figure(fig, per_step_path)
        print(f"[PLOT] Saved per-step runtime plot to {per_step_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


def _default_time_indices(seq_len: int) -> List[int]:
    if seq_len <= 0:
        return [0]
    candidates = [0, seq_len // 2, seq_len - 1]
    unique: List[int] = []
    for idx in candidates:
        if 0 <= idx < seq_len and idx not in unique:
            unique.append(idx)
    return unique


def predict_sequence_outputs_batch(
    model: Any,
    input_seq: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    inputs_t = to_tensor(input_seq, device=device, dtype=torch.float32)
    if inputs_t.dim() == 2:
        inputs_t = inputs_t.unsqueeze(0)
    batch_size = int(inputs_t.shape[0])
    h_prev = get_zero_model_state(model, batch_size, device)
    outputs_seq, _ = model.forward_cycle(inputs_t, h_prev)
    outputs_stack = torch.stack(outputs_seq, dim=2)
    return outputs_stack


def predict_sequence_outputs(model: Any, input_seq: np.ndarray | torch.Tensor) -> np.ndarray:
    outputs_stack = predict_sequence_outputs_batch(model, input_seq)
    outputs = outputs_stack[:, 0, :]
    return outputs.detach().cpu().numpy()


def predict_sequence_rollout_batch(
    model: Any,
    input_seq: np.ndarray | torch.Tensor,
    warmup_steps: int = 1,
) -> torch.Tensor:
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device

    inputs_t = to_tensor(input_seq, device=device, dtype=torch.float32)
    if inputs_t.dim() == 2:
        inputs_t = inputs_t.unsqueeze(0)
    batch_size = int(inputs_t.shape[0])
    time_steps = int(inputs_t.shape[2])
    input_size = int(inputs_t.shape[1])
    output_size = int(getattr(model, "output_size", input_size))
    if output_size != input_size:
        return predict_sequence_outputs_batch(model, inputs_t)

    warmup_steps = max(1, min(int(warmup_steps), time_steps))
    outputs: List[torch.Tensor] = []
    prev_output = None

    with torch.no_grad():
        step_fn = getattr(model, "forward_step", None)
        if callable(step_fn):
            state = get_zero_model_state(model, batch_size, device)
            for t in range(time_steps):
                if t < warmup_steps:
                    input_t = inputs_t[:, :, t].T
                else:
                    input_t = prev_output
                y_hat_t, state = step_fn(input_t, state)
                outputs.append(y_hat_t)
                prev_output = y_hat_t
        else:
            W_hh = to_tensor(getattr(model, "W_hh"), device=device, dtype=torch.float32)
            W_xh = to_tensor(getattr(model, "W_xh"), device=device, dtype=torch.float32)
            b_h = to_tensor(getattr(model, "b_h"), device=device, dtype=torch.float32).reshape(-1, 1)
            W_hy = to_tensor(getattr(model, "W_hy"), device=device, dtype=torch.float32)
            b_y = to_tensor(getattr(model, "b_y"), device=device, dtype=torch.float32).reshape(-1, 1)
            hidden_size = int(getattr(model, "hidden_size", W_hh.shape[0]))
            h_prev = torch.zeros((hidden_size, batch_size), device=device, dtype=torch.float32)
            for t in range(time_steps):
                if t < warmup_steps:
                    input_t = inputs_t[:, :, t].T
                else:
                    input_t = prev_output
                x_t = W_hh @ h_prev + W_xh @ input_t + b_h
                h_prev = torch.tanh(x_t)
                y_hat_t = W_hy @ h_prev + b_y
                outputs.append(y_hat_t)
                prev_output = y_hat_t

    outputs_stack = torch.stack(outputs, dim=2)
    return outputs_stack


def predict_sequence_rollout(
    model: Any,
    input_seq: np.ndarray | torch.Tensor,
    warmup_steps: int = 1,
) -> np.ndarray:
    outputs_stack = predict_sequence_rollout_batch(model, input_seq, warmup_steps=warmup_steps)
    outputs = outputs_stack[:, 0, :]
    return outputs.detach().cpu().numpy()


def plot_image_sequence_predictions(
    task_label: str,
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    frame_h: int,
    frame_w: int,
    frame_channels: int | None,
    time_indices: List[int] | None,
    frame_index: int | None,
    plot_dir: Path,
    plot_tag: str,
    show: bool,
    inputs: np.ndarray | None = None,
    mode_label: str | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping prediction plot: matplotlib unavailable ({exc}).")
        return
    _apply_icml_plot_style()

    if not predictions:
        return
    if frame_h <= 0 or frame_w <= 0:
        print("[PLOT] Skipping prediction plot: invalid frame size.")
        return

    frame_size = frame_h * frame_w
    if frame_size <= 0:
        print("[PLOT] Skipping prediction plot: invalid frame size.")
        return
    frame_channels = max(1, int(frame_channels or 1))
    frame_depth = frame_size * frame_channels

    if targets.shape[0] == frame_depth:
        frame_slice = slice(0, frame_depth)
    elif targets.shape[0] % frame_depth == 0:
        total_frames = targets.shape[0] // frame_depth
        idx = int(frame_index or 0)
        if idx < 0 or idx >= total_frames:
            print("[PLOT] Skipping prediction plot: frame index out of range.")
            return
        start = idx * frame_depth
        frame_slice = slice(start, start + frame_depth)
    else:
        print("[PLOT] Skipping prediction plot: frame size mismatch.")
        return

    valid_predictions: Dict[str, np.ndarray] = {}
    for name, pred in predictions.items():
        if pred.shape[0] < frame_slice.stop:
            print(f"[PLOT] Skipping prediction plot: {name} frame size mismatch.")
            continue
        valid_predictions[name] = pred
    if not valid_predictions:
        print("[PLOT] Skipping prediction plot: no predictions with matching frame size.")
        return

    seq_len = targets.shape[1]
    time_indices = time_indices or _default_time_indices(seq_len)
    time_indices = [t for t in time_indices if 0 <= t < seq_len]
    if not time_indices:
        time_indices = _default_time_indices(seq_len)

    def render_strip(frames: np.ndarray, title: str, suffix: str) -> None:
        n_cols = len(time_indices)
        fig, axes = plt.subplots(
            1,
            n_cols,
            figsize=(2.8 * n_cols, 2.6),
            gridspec_kw={"wspace": 0.02},
        )
        fig.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.12)
        if n_cols == 1:
            axes = [axes]
        fig.suptitle(title, fontsize=13, fontweight="normal", y=0.98)

        for col, t in enumerate(time_indices):
            frame = frames[:, t]
            ax = axes[col]
            if frame_channels == 1:
                frame_img = frame.reshape(frame_h, frame_w)
                ax.imshow(frame_img, cmap="viridis", vmin=0.0, vmax=1.0)
            else:
                frame_img = frame.reshape(frame_h, frame_w, frame_channels)
                frame_img = np.clip(frame_img, 0.0, 1.0)
                if frame_channels == 3:
                    ax.imshow(frame_img)
                else:
                    frame_img = np.mean(frame_img, axis=2)
                    ax.imshow(frame_img, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_xlabel(f"t={t}", fontsize=10, fontweight="normal", labelpad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(left=False, bottom=False)
            for spine in ax.spines.values():
                spine.set_visible(False)

        plot_path = build_plot_path(plot_dir, plot_tag, suffix)
        _save_figure(fig, plot_path)
        print(f"[PLOT] Saved prediction frames to {plot_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if (
        inputs is not None
        and inputs.ndim == 2
        and inputs.shape[0] >= frame_slice.stop
        and inputs.shape[1] == targets.shape[1]
    ):
        input_frames = np.clip(inputs[frame_slice], 0.0, 1.0)
        render_strip(input_frames, f"{task_label}: Input (t)", "pred_input")

    target_frames = np.clip(targets[frame_slice], 0.0, 1.0)
    render_strip(target_frames, f"{task_label}: Target", "pred_target")

    for name, pred in valid_predictions.items():
        pred_frames = np.clip(pred[frame_slice], 0.0, 1.0)
        suffix = f" ({mode_label})" if mode_label else ""
        render_strip(pred_frames, f"{task_label}: {name}{suffix}", f"pred_{_slugify(name)}")


def plot_timeseries_predictions(
    task_label: str,
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    dims: List[int] | None,
    plot_path: str | None,
    show: bool,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping prediction plot: matplotlib unavailable ({exc}).")
        return
    _apply_icml_plot_style()

    if not predictions:
        return
    if targets.ndim != 2 or targets.shape[0] == 0:
        print("[PLOT] Skipping prediction plot: invalid target shape.")
        return

    output_size, seq_len = targets.shape
    if dims is None:
        dims = list(range(min(output_size, 3)))
    dims = [int(d) for d in dims if 0 <= int(d) < output_size]
    if not dims:
        dims = [0]

    t = np.arange(seq_len)
    n_rows = len(dims)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(8.5, 2.4 * n_rows),
        sharex=True,
        gridspec_kw={"hspace": 0.28},
    )
    fig.subplots_adjust(top=0.88, bottom=0.1)
    if n_rows == 1:
        axes = [axes]

    fig.suptitle(f"{task_label}: Prediction vs Target", fontsize=14, fontweight="normal")

    pred_colors = _method_palette(len(predictions))
    pred_items = list(predictions.items())

    for idx, dim in enumerate(dims):
        ax = axes[idx]
        ax.plot(t, targets[dim], color="black", linewidth=2.2, label="Target")
        for (name, pred), color in zip(pred_items, pred_colors):
            if pred.shape[0] <= dim:
                continue
            ax.plot(t, pred[dim], linewidth=1.7, alpha=0.85, label=name, color=color)
        ax.set_ylabel(f"Dim {dim}", fontsize=12, fontweight="normal")
        ax.grid(True, linestyle=":", linewidth=0.7)
        ax.tick_params(axis="x", labelsize=10)
        ax.tick_params(axis="y", labelsize=10)
        ax.margins(x=0)
        if idx == n_rows - 1:
            ax.set_xlabel("Time", fontsize=12, fontweight="normal")
        if idx == 0:
            ncol = min(3, max(1, len(predictions) + 1))
            ax.legend(
                fontsize=9,
                ncol=ncol,
                loc="upper left",
                frameon=True,
                framealpha=0.9,
            )

    if plot_path:
        _save_figure(fig, plot_path)
        print(f"[PLOT] Saved prediction plot to {plot_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_trajectory_predictions(
    task_label: str,
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    dims: List[int] | None,
    plot_path: str | None,
    show: bool,
    skip_steps: int = 0,
) -> None:
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception as exc:
        print(f"[PLOT] Skipping prediction plot: matplotlib unavailable ({exc}).")
        return
    _apply_icml_plot_style()

    if not predictions:
        return
    if targets.ndim != 2 or targets.shape[0] < 3:
        print("[PLOT] Skipping prediction plot: invalid target shape.")
        return

    output_size = targets.shape[0]
    if dims is None:
        dims = [0, 1, 2]
    dims = [int(d) for d in dims]
    if len(dims) < 3 or any(d < 0 or d >= output_size for d in dims[:3]):
        print("[PLOT] Skipping prediction plot: invalid trajectory dims.")
        return

    skip_steps = max(0, int(skip_steps))
    if targets.shape[1] <= skip_steps:
        print("[PLOT] Skipping prediction plot: skip_steps exceeds trajectory length.")
        return
    time_slice = slice(skip_steps, None)

    x_t, y_t, z_t = targets[dims[0], time_slice], targets[dims[1], time_slice], targets[dims[2], time_slice]
    fig = plt.figure(figsize=(7.6, 6.2), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x_t, y_t, z_t, color="black", linewidth=2.2, label="Target")

    x_min, x_max = float(np.min(x_t)), float(np.max(x_t))
    y_min, y_max = float(np.min(y_t)), float(np.max(y_t))
    z_min, z_max = float(np.min(z_t)), float(np.max(z_t))

    colors = _method_palette(len(predictions))
    for idx, (name, pred) in enumerate(predictions.items()):
        if pred.shape[0] <= max(dims[:3]):
            continue
        if pred.ndim != 2 or pred.shape[1] <= skip_steps:
            continue
        x_p, y_p, z_p = pred[dims[0], time_slice], pred[dims[1], time_slice], pred[dims[2], time_slice]
        ax.plot(x_p, y_p, z_p, linewidth=1.5, alpha=0.9, label=name, color=colors[idx % len(colors)])

        x_min = min(x_min, float(np.min(x_p)))
        x_max = max(x_max, float(np.max(x_p)))
        y_min = min(y_min, float(np.min(y_p)))
        y_max = max(y_max, float(np.max(y_p)))
        z_min = min(z_min, float(np.min(z_p)))
        z_max = max(z_max, float(np.max(z_p)))

    try:
        ax.view_init(elev=25, azim=-60)
    except Exception:
        pass

    ranges = np.array([x_max - x_min, y_max - y_min, z_max - z_min], dtype=np.float64)
    max_range = float(np.max(ranges))
    if max_range <= 0.0 or not np.isfinite(max_range):
        max_range = 1.0
    margin = 0.05 * max_range
    half = 0.5 * max_range + margin
    x_mid = 0.5 * (x_max + x_min)
    y_mid = 0.5 * (y_max + y_min)
    z_mid = 0.5 * (z_max + z_min)
    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_zlim(z_mid - half, z_mid + half)

    ax.set_xlabel("x", fontsize=12, fontweight="normal")
    ax.set_ylabel("y", fontsize=12, fontweight="normal")
    ax.set_zlabel("z", fontsize=12, fontweight="normal")
    ax.set_title(f"{task_label}: 3D Trajectory", fontsize=12, fontweight="normal")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    if plot_path:
        _save_figure(fig, plot_path)
        print(f"[PLOT] Saved prediction plot to {plot_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# Local-rule RNN (online updates + optional FPTT surrogates)

# Local-rule RNN with optional FPTT surrogate targets.
def _rnn_step(
    h_prev: torch.Tensor,
    I_t: torch.Tensor,
    W_hh: torch.Tensor,
    W_xh: torch.Tensor,
    b_h: torch.Tensor,
) -> torch.Tensor:
    x_t = torch.addmm(b_h, W_hh, h_prev)
    x_t = torch.addmm(x_t, W_xh, I_t)
    return torch.tanh(x_t)


def _rnn_readout(h_t: torch.Tensor, W_hy: torch.Tensor, b_y: torch.Tensor) -> torch.Tensor:
    return torch.addmm(b_y, W_hy, h_t)


class TorchCOLARNN:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.output_size = output_size
        self.eta = float(eta)
        self.epsilon = 1e-8
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.step_weights: torch.Tensor | None = None
        self.runtime_opt = str(runtime_opt).strip().lower()
        if self.runtime_opt == "cuda_graph":
            if self.device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
                self.runtime_opt = "none"
        self._hidden_step = _rnn_step
        self._readout = _rnn_readout
        if self.runtime_opt == "compile" and hasattr(torch, "compile"):
            try:
                self._hidden_step = torch.compile(_rnn_step, mode="reduce-overhead", fullgraph=False)
                self._readout = torch.compile(_rnn_readout, mode="reduce-overhead", fullgraph=False)
            except Exception:
                self.runtime_opt = "none"
                self._hidden_step = _rnn_step
                self._readout = _rnn_readout

        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        self.W_xh = to_tensor(
            rng.standard_normal((hidden_size, input_size)).astype(np.float32) * input_scale,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((hidden_size, hidden_size)).astype(np.float32),
            self.device,
        )
        self.b_h = torch.zeros((hidden_size, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_size)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size, 1), dtype=torch.float32, device=self.device)

        self._alpha_rho = float(alpha_rho)
        self.alpha_clip_min = -0.99
        self.alpha_clip_max = 0.99

        self._lambda_window = max(2, int(lambda_window))
        self._lambda_rho = (self._lambda_window - 1) / self._lambda_window
        self._lambda_cap = 0.99
        self._denom_floor = 1e-3
        self.eps_lambda = 1e-8
        self.cola_rule = build_rnn_cola_rule(
            lambda_window=self.lambda_window,
            alpha_rho=self.alpha_rho,
            alpha_clip_min=self.alpha_clip_min,
            alpha_clip_max=self.alpha_clip_max,
            lambda_cap=self.lambda_cap,
            denom_floor=self.denom_floor,
            epsilon=self.eps_lambda,
        )

        self.use_fptt_surrogates = False
        self.beta_schedule = "linear"
        self.fptt_Q_prev: torch.Tensor | None = None
        self.fptt_Q_sum: torch.Tensor | None = None
        self.fptt_Q_count: torch.Tensor | None = None
        self._zero_hidden_cache: Dict[int, torch.Tensor] = {}
        self._cuda_graph_cache: Dict[str, Any] | None = None
        self.spatial_h2_mix = 0.0
        self.spatial_h2_renorm = True
        self._spatial_h2_perm: torch.Tensor | None = None

        self.reset_learning_state()

    def _sync_cola_rule_hyperparams(self) -> None:
        self.cola_rule.alpha_rho = float(self.alpha_rho)
        self.cola_rule.loop_rho = float(self.lambda_rho)
        self.cola_rule.loop_cap = float(self.lambda_cap)
        self.cola_rule.denom_floor = float(self.denom_floor)

    @property
    def alpha_rho(self) -> float:
        return self._alpha_rho

    @alpha_rho.setter
    def alpha_rho(self, value: float) -> None:
        self._alpha_rho = float(value)
        if hasattr(self, "cola_rule"):
            self.cola_rule.alpha_rho = self._alpha_rho

    @property
    def lambda_window(self) -> int:
        return self._lambda_window

    @lambda_window.setter
    def lambda_window(self, value: int) -> None:
        window = max(2, int(value))
        self._lambda_window = window
        self._lambda_rho = (window - 1) / window
        if hasattr(self, "cola_rule"):
            self.cola_rule.loop_rho = float(self._lambda_rho)

    @property
    def lambda_rho(self) -> float:
        return self._lambda_rho

    @property
    def lambda_cap(self) -> float:
        return self._lambda_cap

    @lambda_cap.setter
    def lambda_cap(self, value: float) -> None:
        self._lambda_cap = float(value)
        if hasattr(self, "cola_rule"):
            self.cola_rule.loop_cap = self._lambda_cap

    @property
    def denom_floor(self) -> float:
        return self._denom_floor

    @denom_floor.setter
    def denom_floor(self, value: float) -> None:
        self._denom_floor = float(value)
        if hasattr(self, "cola_rule"):
            self.cola_rule.denom_floor = self._denom_floor

    def reset_learning_state(self) -> None:
        self._sync_cola_rule_hyperparams()
        self.cola_state = self.cola_rule.build_state((self.hidden_size, 1), device=self.device)
        self.alpha_num = self.cola_state.alpha_num
        self.alpha_den = self.cola_state.alpha_den
        self.alpha_hat = self.cola_state.alpha_hat
        self.S_A2 = self.cola_state.loop_a2
        self.S_AB = self.cola_state.loop_ab
        self.lambda_vals = self.cola_state.loop_gain
        self.reset_state_buffers()

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self._cuda_graph_cache = None

    def clear_spatial_h2_perturbation(self) -> None:
        self.spatial_h2_mix = 0.0
        self.spatial_h2_renorm = True
        self._spatial_h2_perm = None

    def set_spatial_h2_perturbation(
        self,
        mix: float,
        *,
        seed: int,
        renorm: bool = True,
    ) -> None:
        mix = float(max(0.0, min(1.0, mix)))
        if mix <= 0.0:
            self.clear_spatial_h2_perturbation()
            return
        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(int(seed))
        perm = torch.randperm(self.hidden_size, generator=cpu_gen, device="cpu").to(device=self.device)
        self.spatial_h2_mix = mix
        self.spatial_h2_renorm = bool(renorm)
        self._spatial_h2_perm = perm

    def _apply_spatial_h2_perturbation(self, source_t: torch.Tensor) -> torch.Tensor:
        mix = float(getattr(self, "spatial_h2_mix", 0.0))
        perm = getattr(self, "_spatial_h2_perm", None)
        if mix <= 0.0 or perm is None:
            return source_t
        shuffled = source_t.index_select(0, perm)
        mixed = (1.0 - mix) * source_t + mix * shuffled
        if bool(getattr(self, "spatial_h2_renorm", True)):
            source_norm = torch.linalg.vector_norm(source_t, dim=0, keepdim=True)
            mixed_norm = torch.linalg.vector_norm(mixed, dim=0, keepdim=True).clamp_min(1e-12)
            mixed = mixed * (source_norm / mixed_norm)
        return mixed

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        batch_size = int(batch_size)
        hidden = self._zero_hidden_cache.get(batch_size)
        if hidden is None or hidden.device != self.device:
            hidden = torch.zeros((self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
            self._zero_hidden_cache[batch_size] = hidden
        else:
            hidden.zero_()
        return hidden

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        return {
            "W_hh": self.W_hh.detach().clone(),
            "W_xh": self.W_xh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
            "alpha_num": self.alpha_num.detach().clone(),
            "alpha_den": self.alpha_den.detach().clone(),
            "alpha_hat": self.alpha_hat.detach().clone(),
            "loop_a2": self.S_A2.detach().clone(),
            "loop_ab": self.S_AB.detach().clone(),
            "loop_gain": self.lambda_vals.detach().clone(),
        }

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_hh.copy_(snapshot["W_hh"])
            self.W_xh.copy_(snapshot["W_xh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])
            self.alpha_num.copy_(snapshot["alpha_num"])
            self.alpha_den.copy_(snapshot["alpha_den"])
            self.alpha_hat.copy_(snapshot["alpha_hat"])
            self.S_A2.copy_(snapshot["loop_a2"])
            self.S_AB.copy_(snapshot["loop_ab"])
            self.lambda_vals.copy_(snapshot["loop_gain"])

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = g / math.sqrt(self.hidden_size)
        self.W_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )

    def enable_fptt_surrogates(
        self,
        time_steps: int,
        output_size: int,
        Q_init: np.ndarray | torch.Tensor | None = None,
        beta_schedule: str = "linear",
    ) -> None:
        # Use a uniform distribution when no initial surrogate target matrix is provided.
        if Q_init is None:
            Q_init = np.full((output_size, time_steps), 1.0 / output_size, dtype=np.float32)
        self.use_fptt_surrogates = True
        self.beta_schedule = beta_schedule
        self.fptt_Q_prev = to_tensor(Q_init, self.device, dtype=torch.float32).clone()
        self.reset_fptt_epoch_accumulators(time_steps, output_size)

    def reset_fptt_epoch_accumulators(
        self,
        time_steps: int | None = None,
        output_size: int | None = None,
    ) -> None:
        if self.fptt_Q_prev is None and (time_steps is None or output_size is None):
            raise ValueError("Call enable_fptt_surrogates first.")
        if time_steps is None or output_size is None:
            time_steps = int(self.fptt_Q_prev.shape[1])
            output_size = int(self.fptt_Q_prev.shape[0])
        self.fptt_Q_sum = torch.zeros(
            (output_size, time_steps),
            dtype=torch.float64,
            device=self.device,
        )
        self.fptt_Q_count = torch.zeros((time_steps,), dtype=torch.int64, device=self.device)

    def finalize_fptt_epoch(self) -> None:
        if self.fptt_Q_sum is None or self.fptt_Q_count is None:
            return
        counts = torch.clamp(self.fptt_Q_count.to(dtype=torch.float64), min=1.0)
        Q_new = (self.fptt_Q_sum / counts[None, :]).to(dtype=torch.float32)
        self.fptt_Q_prev = Q_new

    def _run_one_cycle_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        return_loss: bool,
    ) -> Tuple[torch.Tensor | None, torch.Tensor]:
        total_cycle_loss = torch.zeros((), device=self.device) if return_loss else None
        track_loss = total_cycle_loss is not None
        batch_size = int(inputs.shape[0])
        time_steps = int(inputs.shape[2])
        eps = 1e-12
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        if return_loss:
            weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
            weight_norm = max(weight_norm, 1.0)
        else:
            weight_norm = 1.0

        prev_g: torch.Tensor | None = None
        prev_u: torch.Tensor | None = None
        prev_delta: torch.Tensor | None = None
        inv_batch = 1.0 / float(batch_size)
        inputs_time_major = inputs.permute(2, 1, 0).contiguous()
        targets_time_major = targets.permute(2, 1, 0).contiguous()

        step_fn = self._hidden_step if self.runtime_opt == "compile" else None
        readout_fn = self._readout if self.runtime_opt == "compile" else None
        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                I_t = inputs_time_major[t]
                y_target_t = targets_time_major[t]

                if step_fn is None:
                    h_t = _rnn_step(h_prev, I_t, self.W_hh, self.W_xh, self.b_h)
                    y_hat_t = _rnn_readout(h_t, self.W_hy, self.b_y)
                else:
                    h_t = step_fn(h_prev, I_t, self.W_hh, self.W_xh, self.b_h)
                    y_hat_t = readout_fn(h_t, self.W_hy, self.b_y)

                if self.loss_mode == "ce" and self.use_fptt_surrogates and self.fptt_Q_prev is not None:
                    # Blend the current label with the historical surrogate target Q_t and accumulate probabilities for the next epoch.
                    beta_t = float(t + 1) / float(time_steps) if self.beta_schedule == "linear" else 1.0
                    P_t = softmax(y_hat_t)
                    Q_t = self.fptt_Q_prev[:, t].reshape(-1, 1)
                    Q_t_batch = Q_t.repeat(1, y_hat_t.shape[1])
                    Y_tilde = beta_t * y_target_t + (1.0 - beta_t) * Q_t_batch

                    dL_dyhat = P_t - Y_tilde
                    if track_loss:
                        CE_true = -torch.sum(y_target_t * torch.log(P_t + eps), dim=0)
                        CE_div = -torch.sum(Q_t_batch * torch.log(P_t + eps), dim=0)
                        loss_t = torch.mean(beta_t * CE_true + (1.0 - beta_t) * CE_div)

                    if self.fptt_Q_sum is not None and self.fptt_Q_count is not None:
                        self.fptt_Q_sum[:, t] += torch.sum(P_t, dim=1).to(self.fptt_Q_sum.dtype)
                        self.fptt_Q_count[t] += batch_size
                elif self.loss_mode == "ce":
                    P_t = softmax(y_hat_t)
                    dL_dyhat = P_t - y_target_t
                    if track_loss:
                        loss_t = -torch.mean(torch.sum(y_target_t * torch.log(P_t + eps), dim=0))
                else:
                    error = y_hat_t - y_target_t
                    dL_dyhat = error
                    if track_loss:
                        loss_t = 0.5 * torch.mean(torch.sum(error**2, dim=0))

                if step_weights is not None:
                    if track_loss:
                        loss_t = loss_t * step_weight
                    dL_dyhat = dL_dyhat * step_weight

                if track_loss:
                    total_cycle_loss = total_cycle_loss + loss_t

                g_t = self.W_hy.T @ dL_dyhat
                u_t = 1.0 - h_t**2

                local_source_t = u_t * g_t
                local_source_t = self._apply_spatial_h2_perturbation(local_source_t)
                delta_t = self.cola_rule.closed_form_delta(local_source_t, u_t, self.lambda_vals)

                # Estimate alpha_hat from the teaching signal itself:
                # \widetilde{\delta}_t \approx \alpha \widetilde{\delta}_{t-1}.
                self.cola_rule.update_alpha(self.cola_state, delta_t, prev_delta)

                dW_hh = (delta_t @ h_prev.T) * inv_batch
                dW_xh = (delta_t @ I_t.T) * inv_batch
                db_h = torch.mean(delta_t, dim=1, keepdim=True)
                dW_hy = (dL_dyhat @ h_t.T) * inv_batch
                db_y = torch.mean(dL_dyhat, dim=1, keepdim=True)

                dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(
                    [dW_hh, dW_xh, db_h, dW_hy, db_y],
                    self.max_grad_norm,
                )

                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

                self.cola_rule.update_loop_gain_standard(
                    self.cola_state,
                    g_t,
                    u_t,
                    prev_g,
                    prev_u,
                )

                prev_g = g_t
                prev_u = u_t
                h_prev = h_t
                prev_delta = delta_t

        loss_out = None if total_cycle_loss is None else (total_cycle_loss / weight_norm)
        return loss_out, h_prev

    def _prepare_cuda_graph(self, inputs: torch.Tensor, targets: torch.Tensor) -> bool:
        if self.runtime_opt != "cuda_graph" or self.device.type != "cuda" or self.use_fptt_surrogates:
            return False
        shape_key = (tuple(int(dim) for dim in inputs.shape), tuple(int(dim) for dim in targets.shape))
        cache = self._cuda_graph_cache
        if cache is not None and cache.get("shape_key") == shape_key:
            return True
        try:
            static_inputs = torch.empty_like(inputs)
            static_targets = torch.empty_like(targets)
            static_h0 = self.get_zero_hidden_state(int(inputs.shape[0])).clone()
            static_inputs.copy_(inputs)
            static_targets.copy_(targets)
            snapshot = self._snapshot_exact_state()
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(2):
                    self._run_one_cycle_core(static_inputs, static_targets, static_h0, return_loss=False)
            torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
            self._restore_exact_state(snapshot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_one_cycle_core(static_inputs, static_targets, static_h0, return_loss=False)
            self._restore_exact_state(snapshot)
            self._cuda_graph_cache = {
                "shape_key": shape_key,
                "inputs": static_inputs,
                "targets": static_targets,
                "h0": static_h0,
                "graph": graph,
            }
            return True
        except Exception:
            self._cuda_graph_cache = None
            self.runtime_opt = "none"
            return False

    def run_one_cycle_and_update_directly_cuda_graph(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
    ) -> None:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        targets = to_tensor(targets_cycle, self.device, dtype=torch.float32)
        if not self._prepare_cuda_graph(inputs, targets):
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            self.run_one_cycle_and_update_directly_noloss(inputs, targets, h_prev)
            return
        cache = self._cuda_graph_cache
        if cache is None:
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            self.run_one_cycle_and_update_directly_noloss(inputs, targets, h_prev)
            return
        cache["inputs"].copy_(inputs)
        cache["targets"].copy_(targets)
        cache["h0"].zero_()
        cache["graph"].replay()

    def run_one_cycle_and_update_directly(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        targets = to_tensor(targets_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        loss_out, h_prev = self._run_one_cycle_core(inputs, targets, h_prev, return_loss=True)
        if loss_out is None:
            return 0.0, h_prev
        return float(loss_out.item()), h_prev

    def run_one_cycle_and_update_directly_noloss(
        self,
        inputs_cycle: np.ndarray | torch.Tensor,
        targets_cycle: np.ndarray | torch.Tensor,
        h_prev_cycle: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        targets = to_tensor(targets_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        _, h_prev = self._run_one_cycle_core(inputs, targets, h_prev, return_loss=False)
        return h_prev

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        step_fn = self._hidden_step if self.runtime_opt == "compile" else None
        readout_fn = self._readout if self.runtime_opt == "compile" else None
        inputs_time_major = inputs.permute(2, 1, 0).contiguous()
        with torch.no_grad():
            for t in range(inputs.shape[2]):
                I_t = inputs_time_major[t]
                if step_fn is None:
                    h_prev = _rnn_step(h_prev, I_t, self.W_hh, self.W_xh, self.b_h)
                    outputs.append(_rnn_readout(h_prev, self.W_hy, self.b_y))
                else:
                    h_prev = step_fn(h_prev, I_t, self.W_hh, self.W_xh, self.b_h)
                    outputs.append(readout_fn(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


NumpyCOLARNN = TorchCOLARNN
TorchLocalRuleRNN = TorchCOLARNN
NumpyLocalRuleRNN = NumpyCOLARNN


class TorchBPTTRNN(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        tbptt_steps: int | None = None,
        time_normalization: bool = True,
        seed: int | None = None,
        device: torch.device | str | None = None,
        runtime_opt: str = "none",
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.eta = float(eta)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.step_weights: torch.Tensor | None = None
        self.tbptt_steps = None if tbptt_steps is None else int(tbptt_steps)
        self.time_normalization = bool(time_normalization)
        self.runtime_opt = str(runtime_opt).strip().lower()
        if self.runtime_opt == "cuda_graph":
            if self.device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
                self.runtime_opt = "none"
        elif self.runtime_opt not in {"none", "tf32", "compile"}:
            self.runtime_opt = "none"

        input_scale = min(0.1, 1.0 / math.sqrt(max(1, input_size)))
        self.W_xh = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((hidden_size, input_size)).astype(np.float32) * input_scale,
                self.device,
            )
        )
        self.W_hh = torch.nn.Parameter(
            to_tensor(rng.standard_normal((hidden_size, hidden_size)).astype(np.float32), self.device)
        )
        self.b_h = torch.nn.Parameter(torch.zeros((hidden_size, 1), dtype=torch.float32, device=self.device))
        self.W_hy = torch.nn.Parameter(
            to_tensor(rng.standard_normal((output_size, hidden_size)).astype(np.float32) * 0.1, self.device)
        )
        self.b_y = torch.nn.Parameter(torch.zeros((output_size, 1), dtype=torch.float32, device=self.device))
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)
        self._zero_hidden_cache: Dict[int, torch.Tensor] = {}
        self._cuda_graph_cache: Dict[str, Any] | None = None

    def reset_optimizer(self) -> None:
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)

    def reset_state_buffers(self) -> None:
        self._zero_hidden_cache = {}
        self._cuda_graph_cache = None

    def get_zero_hidden_state(self, batch_size: int) -> torch.Tensor:
        batch_size = int(batch_size)
        hidden = self._zero_hidden_cache.get(batch_size)
        if hidden is None or hidden.device != self.device:
            hidden = torch.zeros((self.hidden_size, batch_size), dtype=torch.float32, device=self.device)
            self._zero_hidden_cache[batch_size] = hidden
        else:
            hidden.zero_()
        return hidden

    def _snapshot_exact_state(self) -> Dict[str, torch.Tensor]:
        return {
            "W_hh": self.W_hh.detach().clone(),
            "W_xh": self.W_xh.detach().clone(),
            "b_h": self.b_h.detach().clone(),
            "W_hy": self.W_hy.detach().clone(),
            "b_y": self.b_y.detach().clone(),
        }

    def _restore_exact_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.W_hh.copy_(snapshot["W_hh"])
            self.W_xh.copy_(snapshot["W_xh"])
            self.b_h.copy_(snapshot["b_h"])
            self.W_hy.copy_(snapshot["W_hy"])
            self.b_y.copy_(snapshot["b_y"])
        self.reset_optimizer()

    def _clip_parameter_grads_(self, max_norm: float) -> None:
        if max_norm <= 0:
            return
        grads = [param.grad for param in self.parameters() if param.grad is not None]
        if not grads:
            return
        total_norm_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for grad in grads:
            total_norm_sq = total_norm_sq + torch.sum(grad.detach() ** 2)
        total_norm = torch.sqrt(total_norm_sq)
        scale = torch.clamp(float(max_norm) / (total_norm + 1e-8), max=1.0)
        for grad in grads:
            grad.mul_(scale)

    def _train_batch_full_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time_steps = int(inputs.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        self.optimizer.zero_grad(set_to_none=False)
        total_loss = torch.zeros((), device=self.device)
        h_state = h_prev

        for t in range(time_steps):
            step_weight = step_weights[t] if step_weights is not None else 1.0
            I_t = inputs[:, :, t].T
            x_t = self.W_hh @ h_state + self.W_xh @ I_t + self.b_h
            h_state = torch.tanh(x_t)
            y_hat_t = self.W_hy @ h_state + self.b_y
            y_true_t = targets[:, :, t].T

            if self.loss_mode == "ce":
                log_probs = torch.log_softmax(y_hat_t, dim=0)
                loss_t = -(y_true_t * log_probs).sum(dim=0).mean()
            else:
                error = y_hat_t - y_true_t
                loss_t = 0.5 * torch.sum(error**2, dim=0).mean()

            if step_weights is not None:
                loss_t = loss_t * step_weight
            total_loss = total_loss + loss_t

        loss_scale = weight_norm if self.time_normalization else 1.0
        scaled_loss = total_loss / max(loss_scale, 1.0)
        scaled_loss.backward()
        if self.max_grad_norm > 0:
            clip_norm = self.max_grad_norm
            if not self.time_normalization:
                clip_norm = self.max_grad_norm * math.sqrt(weight_norm)
            self._clip_parameter_grads_(clip_norm)
        self.optimizer.step()
        return scaled_loss.detach(), h_state.detach()

    def _train_batch_tbptt_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time_steps = int(inputs.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        tbptt_steps = int(self.tbptt_steps or 0)
        total_loss = torch.zeros((), device=self.device)
        h_state = h_prev
        for start in range(0, time_steps, tbptt_steps):
            self.optimizer.zero_grad(set_to_none=False)
            chunk_loss = torch.zeros((), device=self.device)
            end = min(time_steps, start + tbptt_steps)
            for t in range(start, end):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                I_t = inputs[:, :, t].T
                x_t = self.W_hh @ h_state + self.W_xh @ I_t + self.b_h
                h_state = torch.tanh(x_t)
                y_hat_t = self.W_hy @ h_state + self.b_y
                y_true_t = targets[:, :, t].T

                if self.loss_mode == "ce":
                    log_probs = torch.log_softmax(y_hat_t, dim=0)
                    loss_t = -(y_true_t * log_probs).sum(dim=0).mean()
                else:
                    error = y_hat_t - y_true_t
                    loss_t = 0.5 * torch.sum(error**2, dim=0).mean()

                if step_weights is not None:
                    loss_t = loss_t * step_weight
                chunk_loss = chunk_loss + loss_t

            if self.time_normalization:
                if step_weights is not None:
                    chunk_scale = float(step_weights[start:end].sum().item())
                else:
                    chunk_scale = float(end - start)
                chunk_scale = max(chunk_scale, 1.0)
                chunk_loss_scale = chunk_scale
                chunk_clip_scale = chunk_scale
            else:
                chunk_loss_scale = 1.0
                if step_weights is not None:
                    chunk_clip_scale = float(step_weights[start:end].sum().item())
                else:
                    chunk_clip_scale = float(end - start)
                chunk_clip_scale = max(chunk_clip_scale, 1.0)
            scaled_chunk_loss = chunk_loss / max(chunk_loss_scale, 1.0)
            scaled_chunk_loss.backward()
            if self.max_grad_norm > 0:
                clip_norm = self.max_grad_norm
                if not self.time_normalization:
                    clip_norm = self.max_grad_norm * math.sqrt(chunk_clip_scale)
                self._clip_parameter_grads_(clip_norm)
            self.optimizer.step()

            total_loss = total_loss + chunk_loss.detach()
            h_state = h_state.detach()

        avg_loss_scale = weight_norm if self.time_normalization else 1.0
        avg_loss = total_loss / max(avg_loss_scale, 1.0)
        return avg_loss, h_state.detach()

    def _train_batch_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        time_steps = int(inputs.shape[2])
        tbptt_steps = 0 if self.tbptt_steps is None else int(self.tbptt_steps)
        use_tbptt = 0 < tbptt_steps < time_steps
        if use_tbptt:
            return self._train_batch_tbptt_core(inputs, targets, h_prev)
        return self._train_batch_full_core(inputs, targets, h_prev)

    def _prepare_cuda_graph(self, inputs: torch.Tensor, targets: torch.Tensor) -> bool:
        if self.runtime_opt != "cuda_graph" or self.device.type != "cuda":
            return False
        shape_key = (tuple(int(dim) for dim in inputs.shape), tuple(int(dim) for dim in targets.shape))
        cache = self._cuda_graph_cache
        if cache is not None and cache.get("shape_key") == shape_key:
            return True
        try:
            static_inputs = torch.empty_like(inputs)
            static_targets = torch.empty_like(targets)
            static_h0 = self.get_zero_hidden_state(int(inputs.shape[0])).clone()
            static_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            static_h_last = torch.zeros_like(static_h0)
            static_inputs.copy_(inputs)
            static_targets.copy_(targets)
            snapshot = self._snapshot_exact_state()

            def _captured_step() -> None:
                loss_t, h_last_t = self._train_batch_core(static_inputs, static_targets, static_h0)
                static_loss.copy_(loss_t)
                static_h_last.copy_(h_last_t)

            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(2):
                    _captured_step()
            torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
            self._restore_exact_state(snapshot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _captured_step()
            self._restore_exact_state(snapshot)
            self._cuda_graph_cache = {
                "shape_key": shape_key,
                "inputs": static_inputs,
                "targets": static_targets,
                "h0": static_h0,
                "loss": static_loss,
                "h_last": static_h_last,
                "graph": graph,
            }
            return True
        except Exception:
            self._cuda_graph_cache = None
            self.runtime_opt = "none"
            return False

    def train_batch_cuda_graph(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        if not self._prepare_cuda_graph(inputs, targets):
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        cache = self._cuda_graph_cache
        if cache is None:
            h_prev = self.get_zero_hidden_state(int(inputs.shape[0]))
            return self.train_batch(inputs, targets, h_prev)
        cache["inputs"].copy_(inputs)
        cache["targets"].copy_(targets)
        cache["h0"].zero_()
        cache["graph"].replay()
        return float(cache["loss"].item()), cache["h_last"].detach()

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        std_dev = g / math.sqrt(self.hidden_size)
        new_w_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )
        with torch.no_grad():
            self.W_hh.copy_(new_w_hh)

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)
        avg_loss, h_state = self._train_batch_core(inputs, targets, h_prev)
        return float(avg_loss.item()), h_state

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for t in range(inputs.shape[2]):
                I_t = inputs[:, :, t].T
                x_t = self.W_hh @ h_prev + self.W_xh @ I_t + self.b_h
                h_prev = torch.tanh(x_t)
                outputs.append(self.W_hy @ h_prev + self.b_y)
        return outputs, h_prev


BPTTRNN = TorchBPTTRNN


# Evaluation helpers

def evaluate_classifier_final_step(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int,
) -> Tuple[float, float]:
    total_loss = 0.0
    total_samples = 0
    correct = 0
    eps = 1e-12

    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    labels_t = to_tensor(labels, device=device, dtype=torch.long)

    for start_idx in range(0, inputs_t.shape[0], batch_size):
        end_idx = min(start_idx + batch_size, inputs_t.shape[0])
        input_batch = inputs_t[start_idx:end_idx]
        target_batch = targets_t[start_idx:end_idx]
        label_batch = labels_t[start_idx:end_idx]
        current_batch = int(input_batch.shape[0])

        h_prev_eval = get_zero_model_state(model, current_batch, device)
        outputs_seq, _ = model.forward_cycle(input_batch, h_prev_eval)
        outputs_stack = torch.stack(outputs_seq, dim=2)
        outputs_batch = outputs_stack.permute(1, 0, 2)

        final_logits = outputs_batch[:, :, -1]
        probs = torch.softmax(final_logits, dim=1)
        y_final = target_batch[:, :, -1]
        ce = -torch.sum(y_final * torch.log(probs + eps), dim=1)
        total_loss += float(ce.mean().item()) * current_batch

        preds = torch.argmax(final_logits, dim=1)
        correct += int((preds == label_batch).sum().item())
        total_samples += current_batch

    avg_loss = total_loss / max(total_samples, 1)
    acc = correct / max(total_samples, 1)
    return avg_loss, acc


def evaluate_regression_mse(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    batch_size: int,
    step_weights: np.ndarray | torch.Tensor | None = None,
) -> float:
    total_loss = 0.0
    total_samples = 0
    weights_t = None
    weight_norm = 1.0
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    if step_weights is not None:
        weights_t = to_tensor(step_weights, device=device, dtype=torch.float32)
        weight_norm = float(weights_t.sum().item())
        weight_norm = max(weight_norm, 1.0)

    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    for start_idx in range(0, inputs_t.shape[0], batch_size):
        end_idx = min(start_idx + batch_size, inputs_t.shape[0])
        input_batch = inputs_t[start_idx:end_idx]
        target_batch = targets_t[start_idx:end_idx]
        current_batch = int(input_batch.shape[0])
        h_prev_eval = get_zero_model_state(model, current_batch, device)
        outputs_seq, _ = model.forward_cycle(input_batch, h_prev_eval)
        outputs_stack = torch.stack(outputs_seq, dim=2)
        targets_stack = target_batch.permute(1, 0, 2)
        error_sq = (outputs_stack - targets_stack) ** 2
        if weights_t is None:
            mse = float(error_sq.mean().item())
        else:
            if weights_t.shape[0] != error_sq.shape[2]:
                raise ValueError("step_weights length must match the sequence length.")
            mse = float(
                torch.sum(error_sq * weights_t.view(1, 1, -1))
                / (error_sq.shape[0] * error_sq.shape[1] * weight_norm)
            )
        total_loss += mse * current_batch
        total_samples += current_batch
    return total_loss / max(total_samples, 1)


def evaluate_regression_mse_rollout(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    batch_size: int,
    warmup_steps: int = 1,
    step_weights: np.ndarray | torch.Tensor | None = None,
) -> float:
    total_loss = 0.0
    total_samples = 0
    weights_t = None
    weight_norm = 1.0
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    if step_weights is not None:
        weights_t = to_tensor(step_weights, device=device, dtype=torch.float32)
        weight_norm = float(weights_t.sum().item())
        weight_norm = max(weight_norm, 1.0)

    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    time_steps = int(inputs_t.shape[2])
    warmup_steps = max(1, min(int(warmup_steps), time_steps))
    for start_idx in range(0, inputs_t.shape[0], batch_size):
        end_idx = min(start_idx + batch_size, inputs_t.shape[0])
        input_batch = inputs_t[start_idx:end_idx]
        target_batch = targets_t[start_idx:end_idx]
        current_batch = int(input_batch.shape[0])
        outputs_stack = predict_sequence_rollout_batch(
            model,
            input_batch,
            warmup_steps=warmup_steps,
        )
        targets_stack = target_batch.permute(1, 0, 2)
        error_sq = (outputs_stack - targets_stack) ** 2
        if weights_t is None:
            mse = float(error_sq.mean().item())
        else:
            if weights_t.shape[0] != error_sq.shape[2]:
                raise ValueError("step_weights length must match the sequence length.")
            mse = float(
                torch.sum(error_sq * weights_t.view(1, 1, -1))
                / (error_sq.shape[0] * error_sq.shape[1] * weight_norm)
            )
        total_loss += mse * current_batch
        total_samples += current_batch
    return total_loss / max(total_samples, 1)


def batch_iterator(
    data: np.ndarray | torch.Tensor,
    vocab_size: int,
    block_size: int,
    batch_size: int,
    steps: int,
    rng: np.random.Generator,
) -> Iterable[Tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]]:
    N = data.shape[0]
    min_len = block_size + 1
    if N < min_len:
        raise ValueError(
            f"LM data too short for block_size={block_size}: got {N} tokens, need >= {min_len}. "
            "Check the dataset or reduce --ptb-block-size."
        )
    for _ in range(steps):
        starts = rng.integers(0, max(1, N - block_size - 1), size=(batch_size,), dtype=np.int64)
        if torch.is_tensor(data):
            device = data.device
            starts_t = torch.as_tensor(starts, device=device)
            offsets = torch.arange(block_size + 1, device=device)
            idx = starts_t[:, None] + offsets[None, :]
            seq = data[idx]
            x_tokens = seq[:, :-1]
            y_tokens = seq[:, 1:]
            x = torch.nn.functional.one_hot(x_tokens, num_classes=vocab_size).to(dtype=torch.float32)
            y = torch.nn.functional.one_hot(y_tokens, num_classes=vocab_size).to(dtype=torch.float32)
            yield x.permute(0, 2, 1), y.permute(0, 2, 1)
        else:
            idx = starts[:, None] + np.arange(block_size + 1)[None, :]
            seq = data[idx]
            x_tokens = seq[:, :-1]
            y_tokens = seq[:, 1:]
            eye = np.eye(vocab_size, dtype=np.float32)
            x = eye[x_tokens]
            y = eye[y_tokens]
            yield np.transpose(x, (0, 2, 1)), np.transpose(y, (0, 2, 1))


def evaluate_language_model(
    model: Any,
    data: np.ndarray | torch.Tensor,
    vocab_size: int,
    block_size: int,
    batch_size: int,
    steps: int,
) -> float:
    total_loss = 0.0
    total_tokens = 0
    eps = 1e-12
    rng = np.random.default_rng(12345)

    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device

    for inputs, targets in batch_iterator(data, vocab_size, block_size, batch_size, steps, rng):
        inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
        targets_t = to_tensor(targets, device=device, dtype=torch.float32)
        current_batch = int(inputs_t.shape[0])
        h_prev = get_zero_model_state(model, current_batch, device)
        outputs_seq, _ = model.forward_cycle(inputs_t, h_prev)
        outputs_stack = torch.stack(outputs_seq, dim=2)
        outputs_batch = outputs_stack.permute(1, 0, 2)

        log_probs = torch.log_softmax(outputs_batch, dim=1)
        loss = -(targets_t * log_probs).sum(dim=1)
        batch_loss = float(loss.mean().item())

        total_loss += batch_loss * current_batch * outputs_batch.shape[2]
        total_tokens += current_batch * outputs_batch.shape[2]

    return total_loss / max(total_tokens, 1)


MNIST_NPZ = "mnist.npz"
PTB_URL_BASES = (
    "https://raw.githubusercontent.com/wojzaremba/lstm/master/data",
    "https://raw.githubusercontent.com/tomsercu/lstm/master/data",
)
PTB_FILES = ("ptb.train.txt", "ptb.valid.txt", "ptb.test.txt")


def load_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    npz_path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_paths: List[Path] = []
    if npz_path is not None:
        candidate_paths.append(Path(npz_path))
    try:
        mnist_root = _resolve_data_root("mnist", ["mnist"])
        candidate_paths.append(mnist_root / MNIST_NPZ)
        candidate_paths.append(mnist_root.parent / MNIST_NPZ)
    except Exception:
        pass
    candidate_paths.append(Path(MNIST_NPZ))
    candidate_paths.append(Path.home() / ".keras" / "datasets" / MNIST_NPZ)

    dataset = None
    for path in candidate_paths:
        if path.exists():
            with np.load(path) as npz_data:
                x_train = npz_data["x_train"]
                y_train = npz_data["y_train"]
                x_test = npz_data["x_test"]
                y_test = npz_data["y_test"]
            dataset = ((x_train, y_train), (x_test, y_test))
            print(f"Loaded MNIST data from '{path}'.")
            break

    if dataset is None:
        try:
            from torchvision.datasets import MNIST  # type: ignore
            train_set = MNIST(root="./data", train=True, download=True)
            test_set = MNIST(root="./data", train=False, download=True)
            dataset = (
                (np.array(train_set.data), np.array(train_set.targets)),
                (np.array(test_set.data), np.array(test_set.targets)),
            )
            print("Loaded MNIST data via torchvision.datasets.MNIST.")
        except Exception:
            try:
                from tensorflow.keras.datasets import mnist  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "MNIST dataset not found locally and TensorFlow is unavailable. "
                    "Place 'mnist.npz' next to this script or install tensorflow."
                ) from exc
            dataset = mnist.load_data()
            print("Loaded MNIST data via tensorflow.keras.datasets.mnist.")

    (train_images, train_labels), (test_images, test_labels) = dataset

    if train_limit is not None:
        train_images = train_images[:train_limit]
        train_labels = train_labels[:train_limit]
    if test_limit is not None:
        test_images = test_images[:test_limit]
        test_labels = test_labels[:test_limit]

    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0
    train_images, test_images = normalize_train_test(train_images, test_images)

    return train_images, train_labels.astype(np.int64), test_images, test_labels.astype(np.int64)


def load_permuted_mnist_sequences(
    train_limit: int | None = None,
    test_limit: int | None = None,
    permute_seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_images, train_labels, test_images, test_labels = load_mnist_images(
        train_limit=train_limit, test_limit=test_limit
    )

    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(28 * 28)
    train_flat = train_images.reshape(train_images.shape[0], -1)[:, perm]
    test_flat = test_images.reshape(test_images.shape[0], -1)[:, perm]

    train_inputs = train_flat[:, None, :].astype(np.float32)
    test_inputs = test_flat[:, None, :].astype(np.float32)
    time_steps = train_inputs.shape[2]
    train_targets = build_repeated_targets(train_labels, 10, time_steps)
    test_targets = build_repeated_targets(test_labels, 10, time_steps)

    return train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels


def load_row_cifar10_sequences(
    train_limit: int | None = None,
    test_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_images, train_labels, test_images, test_labels = load_cifar10_images(
        train_limit=train_limit,
        test_limit=test_limit,
    )

    if train_images.ndim != 4:
        raise RuntimeError(f"Unexpected CIFAR-10 image shape: {train_images.shape}")

    # torchvision: (N, H, W, C). Fallback: (N, C, H, W).
    if train_images.shape[-1] == 3:
        n_train, height, width, channels = train_images.shape
        n_test = test_images.shape[0]
        train_rows = train_images.reshape(n_train, height, width * channels)
        test_rows = test_images.reshape(n_test, height, width * channels)
    else:
        n_train, channels, height, width = train_images.shape
        n_test = test_images.shape[0]
        train_rows = np.transpose(train_images, (0, 2, 1, 3)).reshape(n_train, height, width * channels)
        test_rows = np.transpose(test_images, (0, 2, 1, 3)).reshape(n_test, height, width * channels)

    train_inputs = np.transpose(train_rows, (0, 2, 1)).astype(np.float32)
    test_inputs = np.transpose(test_rows, (0, 2, 1)).astype(np.float32)
    time_steps = int(train_inputs.shape[2])
    train_targets = build_repeated_targets(train_labels, 10, time_steps)
    test_targets = build_repeated_targets(test_labels, 10, time_steps)
    return train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels


def load_cifar10_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = None
    try:
        from torchvision.datasets import CIFAR10  # type: ignore
        candidate_roots: List[Path] = []
        try:
            candidate_roots.append(_resolve_data_root("cifar10", ["cifar10", "cifar-10", "cifar"]))
        except Exception:
            pass
        for env_name in DATA_ROOT_ENV_KEYS:
            raw = str(os.environ.get(env_name, "")).strip()
            if raw:
                candidate_roots.append(Path(raw))
        candidate_roots.append(Path("./data"))

        seen_roots: set[str] = set()
        for root_path in candidate_roots:
            key = os.path.normcase(str(root_path.resolve(strict=False)))
            if key in seen_roots:
                continue
            seen_roots.add(key)
            try:
                train_set = CIFAR10(root=str(root_path), train=True, download=True)
                test_set = CIFAR10(root=str(root_path), train=False, download=True)
                dataset = (train_set.data, np.array(train_set.targets), test_set.data, np.array(test_set.targets))
                print(f"Loaded CIFAR-10 data via torchvision.datasets.CIFAR10 from '{root_path}'.")
                break
            except Exception:
                continue
    except Exception:
        try:
            from tensorflow.keras.datasets import cifar10  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "CIFAR-10 dataset not available. Install torchvision or tensorflow."
            ) from exc
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        dataset = (x_train, y_train.squeeze(), x_test, y_test.squeeze())

    x_train, y_train, x_test, y_test = dataset

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    x_train, x_test = normalize_train_test(x_train, x_test)

    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def load_sequential_cifar10_sequences(
    train_limit: int | None = None,
    test_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_images, train_labels, test_images, test_labels = load_cifar10_images(
        train_limit=train_limit, test_limit=test_limit
    )

    train_seq = train_images.reshape(train_images.shape[0], -1, 3)
    test_seq = test_images.reshape(test_images.shape[0], -1, 3)

    train_inputs = np.transpose(train_seq, (0, 2, 1)).astype(np.float32)
    test_inputs = np.transpose(test_seq, (0, 2, 1)).astype(np.float32)
    time_steps = train_inputs.shape[2]
    train_targets = build_repeated_targets(train_labels, 10, time_steps)
    test_targets = build_repeated_targets(test_labels, 10, time_steps)

    return train_inputs, train_targets, train_labels, test_inputs, test_targets, test_labels


def prepare_uci_har_npz(
    npz_path: str,
    root: str | None = None,
    compress: bool = True,
) -> str:
    root_dir = root or str(_resolve_data_root("uci_har", ["uci_har", "ucihar"]))
    os.makedirs(root_dir, exist_ok=True)
    out_dir = os.path.dirname(npz_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
    zip_path = os.path.join(root_dir, "UCI_HAR_Dataset.zip")
    dataset_dir = os.path.join(root_dir, "UCI HAR Dataset")

    def safe_extract(zf: zipfile.ZipFile, dest: str) -> None:
        dest_path = Path(dest).resolve()
        for member in zf.infolist():
            member_path = (dest_path / member.filename).resolve()
            try:
                member_path.relative_to(dest_path)
            except ValueError as exc:
                raise RuntimeError(f"Unsafe path in zip: {member.filename}") from exc
        zf.extractall(dest_path)

    def download_with_retry(url: str, out_path: str, retries: int = 3, timeout: int = 60) -> None:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as response, open(out_path, "wb") as f:
                    f.write(response.read())
                return
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1:
                    wait = 2**attempt
                    print(f"[HAR] Download failed ({exc}). Retrying in {wait}s...")
                    time.sleep(wait)
        if last_exc is not None:
            raise last_exc

    if not os.path.isdir(dataset_dir):
        if not os.path.exists(zip_path) or os.path.getsize(zip_path) <= 0:
            print(f"[HAR] Downloading {url}")
            download_with_retry(url, zip_path)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                safe_extract(zf, root_dir)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(
                f"Downloaded UCI HAR zip is corrupted: {zip_path}. Delete it and retry."
            ) from exc

    signal_names = [
        "body_acc_x",
        "body_acc_y",
        "body_acc_z",
        "body_gyro_x",
        "body_gyro_y",
        "body_gyro_z",
        "total_acc_x",
        "total_acc_y",
        "total_acc_z",
    ]

    def load_signals(split: str) -> np.ndarray:
        base = os.path.join(dataset_dir, split, "Inertial Signals")
        signals = []
        for name in signal_names:
            path = os.path.join(base, f"{name}_{split}.txt")
            if not os.path.exists(path):
                raise RuntimeError(f"UCI HAR missing file: {path}")
            signals.append(np.loadtxt(path, dtype=np.float32))
        return np.stack(signals, axis=1).astype(np.float32)

    def load_labels(split: str) -> np.ndarray:
        path = os.path.join(dataset_dir, split, f"y_{split}.txt")
        if not os.path.exists(path):
            raise RuntimeError(f"UCI HAR missing labels: {path}")
        labels = np.loadtxt(path, dtype=np.int64).reshape(-1)
        return (labels - 1).astype(np.int64)

    def load_subjects(split: str) -> np.ndarray:
        path = os.path.join(dataset_dir, split, f"subject_{split}.txt")
        if not os.path.exists(path):
            raise RuntimeError(f"UCI HAR missing subject ids: {path}")
        return np.loadtxt(path, dtype=np.int64).reshape(-1).astype(np.int64)

    x_train = load_signals("train")
    y_train = load_labels("train")
    subject_train = load_subjects("train")
    x_test = load_signals("test")
    y_test = load_labels("test")
    subject_test = load_subjects("test")

    if compress:
        np.savez_compressed(
            npz_path,
            x_train=x_train,
            y_train=y_train,
            subject_train=subject_train,
            x_test=x_test,
            y_test=y_test,
            subject_test=subject_test,
        )
    else:
        np.savez(
            npz_path,
            x_train=x_train,
            y_train=y_train,
            subject_train=subject_train,
            x_test=x_test,
            y_test=y_test,
            subject_test=subject_test,
        )
    print(f"[HAR] Saved prepared dataset to {npz_path}")
    return npz_path


def load_uci_har_subject_ids(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    default_root = root or str(_resolve_data_root("uci_har", ["uci_har", "ucihar"]))
    candidate = npz_path or os.path.join(default_root, "uci_har.npz")
    if not os.path.exists(candidate):
        if auto_download:
            prepare_uci_har_npz(candidate, root=root)
        else:
            raise RuntimeError("UCI HAR npz not found. Provide a file via --har-npz, or enable auto-download.")

    data = np.load(candidate)
    subject_train = data.get("subject_train")
    subject_test = data.get("subject_test")
    if subject_train is None or subject_test is None:
        dataset_dir = os.path.join(default_root, "UCI HAR Dataset")
        train_path = os.path.join(dataset_dir, "train", "subject_train.txt")
        test_path = os.path.join(dataset_dir, "test", "subject_test.txt")
        if not (os.path.exists(train_path) and os.path.exists(test_path)):
            raise RuntimeError(
                "UCI HAR subject ids are missing. Delete the existing npz and rerun to regenerate, "
                "or keep the extracted dataset under data/uci_har/."
            )
        subject_train = np.loadtxt(train_path, dtype=np.int64).reshape(-1)
        subject_test = np.loadtxt(test_path, dtype=np.int64).reshape(-1)

    if train_limit is not None:
        subject_train = subject_train[:train_limit]
    if test_limit is not None:
        subject_test = subject_test[:test_limit]

    return subject_train.astype(np.int64), subject_test.astype(np.int64)


def load_uci_har_sequences(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    default_root = root or str(_resolve_data_root("uci_har", ["uci_har", "ucihar"]))
    candidate = npz_path or os.path.join(default_root, "uci_har.npz")
    if not os.path.exists(candidate):
        if auto_download:
            prepare_uci_har_npz(candidate, root=root)
        else:
            raise RuntimeError(
                "UCI HAR npz not found. Provide a preprocessed file via --har-npz, or enable auto-download."
            )

    data = np.load(candidate)
    x_train = data.get("x_train")
    y_train = data.get("y_train")
    x_test = data.get("x_test")
    y_test = data.get("y_test")
    if x_train is None or y_train is None or x_test is None or y_test is None:
        raise RuntimeError("UCI HAR npz missing required arrays: x_train/y_train/x_test/y_test.")

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    x_train, x_test = normalize_train_test(x_train.astype(np.float32), x_test.astype(np.float32))
    time_steps = int(x_train.shape[2])
    num_classes = int(max(np.max(y_train), np.max(y_test))) + 1
    train_targets = build_repeated_targets(y_train.astype(np.int64), num_classes, time_steps)
    test_targets = build_repeated_targets(y_test.astype(np.int64), num_classes, time_steps)
    return x_train, train_targets, y_train.astype(np.int64), x_test, test_targets, y_test.astype(np.int64)


def try_load_ptb_text(data_path: str | None) -> Tuple[str, str, str]:
    def read_file(p: str) -> str:
        with open(p, "r", encoding="utf-8") as f:
            return f.read()

    def is_nonempty_file(p: str) -> bool:
        try:
            return os.path.getsize(p) > 0
        except OSError:
            return False

    def try_local(dirpath: str | None) -> Tuple[str, str, str] | None:
        if dirpath is None:
            return None
        train_p = os.path.join(dirpath, "ptb.train.txt")
        valid_p = os.path.join(dirpath, "ptb.valid.txt")
        test_p = os.path.join(dirpath, "ptb.test.txt")
        if os.path.exists(train_p) and os.path.exists(valid_p) and os.path.exists(test_p):
            if not (is_nonempty_file(train_p) and is_nonempty_file(valid_p) and is_nonempty_file(test_p)):
                print(f"[PTB] Found empty PTB file(s) under '{dirpath}/'. Ignoring.")
                return None
            print(f"Loaded PTB from '{dirpath}/'.")
            return read_file(train_p), read_file(valid_p), read_file(test_p)
        return None

    candidates: List[str | None] = [data_path]
    for base in _candidate_data_roots():
        candidates.extend(
            [
                str(base / "ptb"),
                str(base / "penn"),
                str(base),
            ]
        )
    candidates.extend(["data/penn", "data/ptb", "ptb", "penn", "./data", "./"])

    seen_candidates: set[str] = set()
    for cand in candidates:
        if cand is None:
            continue
        key = os.path.normcase(os.path.abspath(cand))
        if key in seen_candidates:
            continue
        seen_candidates.add(key)
        got = try_local(cand)
        if got is not None:
            return got

    def download_with_retry(url: str, out_path: str, retries: int = 3, timeout: int = 30) -> None:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as response, open(out_path, "wb") as f:
                    f.write(response.read())
                return
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1:
                    wait = 2**attempt
                    print(f"[PTB] Download failed ({exc}). Retrying in {wait}s...")
                    time.sleep(wait)
        if last_exc is not None:
            raise last_exc

    def download_ptb_files(target_dir: str) -> Tuple[str, str, str]:
        os.makedirs(target_dir, exist_ok=True)
        for fname in PTB_FILES:
            out_path = os.path.join(target_dir, fname)
            if is_nonempty_file(out_path):
                continue
            last_exc: Exception | None = None
            for base in PTB_URL_BASES:
                url = f"{base}/{fname}"
                print(f"[PTB] Downloading {url}")
                try:
                    download_with_retry(url, out_path)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    continue
            if last_exc is not None:
                raise last_exc
        return (
            read_file(os.path.join(target_dir, "ptb.train.txt")),
            read_file(os.path.join(target_dir, "ptb.valid.txt")),
            read_file(os.path.join(target_dir, "ptb.test.txt")),
        )

    if ensure_python_package("datasets"):
        try:
            from datasets import load_dataset  # type: ignore
            ds = load_dataset("ptb_text_only")

            field = None
            for candidate in ("sentence", "text"):
                if candidate in ds["train"].column_names:
                    field = candidate
                    break
            if field is None:
                raise RuntimeError(f"Unexpected PTB dataset schema: {ds['train'].column_names}")

            train_text = "\n".join(ds["train"][field])
            valid_text = "\n".join(ds["validation"][field])
            test_text = "\n".join(ds["test"][field])
            print("Loaded PTB from HuggingFace datasets (ptb_text_only).")
            return train_text, valid_text, test_text
        except Exception as exc:
            print(f"[PTB] HuggingFace datasets failed ({exc}). Falling back to direct download.")

    target_dir = data_path or str(_resolve_data_root("ptb", ["ptb", "penn"]))
    try:
        train_text, valid_text, test_text = download_ptb_files(target_dir)
        print(f"Loaded PTB via direct download into '{target_dir}'.")
        return train_text, valid_text, test_text
    except Exception as exc:
        raise RuntimeError(
            "PTB files not found locally and auto-download failed.\n"
            "Provide ptb.train.txt/ptb.valid.txt/ptb.test.txt under a folder (use --ptb-path),\n"
            "or install datasets: pip install datasets"
        ) from exc


def build_char_vocab(text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode_text(text: str, stoi: Dict[str, int]) -> np.ndarray:
    return np.fromiter((stoi[ch] for ch in text if ch in stoi), dtype=np.int64)


def to_sequence_features(data: np.ndarray) -> np.ndarray:
    if data.ndim == 3:
        if data.shape[1] < data.shape[2]:
            return data.astype(np.float32)
        return np.transpose(data, (0, 2, 1)).astype(np.float32)
    if data.ndim == 4:
        n, t, h, w = data.shape
        return data.reshape(n, t, h * w).transpose(0, 2, 1).astype(np.float32)
    if data.ndim == 5:
        # Support both (N, T, H, W, C) and (N, T, C, H, W).
        n, t, a, b, c = data.shape
        if c <= 4 and a > 4 and b > 4:
            # (N, T, H, W, C)
            return data.reshape(n, t, a * b * c).transpose(0, 2, 1).astype(np.float32)
        if a <= 4 and b > 4 and c > 4:
            # (N, T, C, H, W)
            return data.reshape(n, t, a * b * c).transpose(0, 2, 1).astype(np.float32)
        if a in (1, 2, 3, 4):
            return data.reshape(n, t, a * b * c).transpose(0, 2, 1).astype(np.float32)
        if c in (1, 2, 3, 4):
            return data.reshape(n, t, a * b * c).transpose(0, 2, 1).astype(np.float32)
        return data.reshape(n, t, a * b * c).transpose(0, 2, 1).astype(np.float32)
    raise ValueError(f"Unsupported DVS data shape: {data.shape}")


def prepare_dvs_cifar10_npz(
    npz_path: str,
    root: str | None = None,
    time_bins: int = 10,
    spatial_downsample: int = 1,
    use_polarity: bool = True,
    train_limit: int | None = None,
    test_limit: int | None = None,
    compress: bool = True,
) -> str:
    time_bins = max(1, int(time_bins))
    spatial_downsample = max(1, int(spatial_downsample))
    archive_aliases = ["dvs_cifar10", "dvscifar10", "dvs_cifar", "dvscifar", "cifar10dvs"]
    import shutil
    if not ensure_python_package("tonic"):
        raise RuntimeError(
            "Auto-download for DVS-CIFAR10 requires the tonic package.\n"
            "Install it with: pip install tonic"
        )
    if not ensure_python_package("aedat"):
        raise RuntimeError(
            "DVS-CIFAR10 .aedat4 parsing requires the aedat package.\n"
            "Install it with: pip install aedat"
        )

    import tonic.datasets as tonic_datasets  # type: ignore
    from tonic.io import read_aedat4, read_dvs_128  # type: ignore
    from tonic.download_utils import extract_archive  # type: ignore
    from tonic.transforms import ToFrame  # type: ignore

    root_dir = root or str(
        _resolve_data_root(
            "dvs_cifar10",
            archive_aliases,
        )
    )
    os.makedirs(root_dir, exist_ok=True)
    out_dir = os.path.dirname(npz_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dataset_cls = None
    for name in ("DVSCIFAR10", "CIFAR10DVS", "DVSCifar10", "cifar10dvs"):
        candidate = getattr(tonic_datasets, name, None)
        if candidate is None or not callable(candidate):
            continue
        dataset_cls = candidate
        break
    if dataset_cls is None:
        raise RuntimeError(
            "Could not find DVS-CIFAR10 dataset in tonic.datasets. "
            "Try upgrading tonic: pip install -U tonic"
        )
    dataset_name = getattr(dataset_cls, "__name__", "CIFAR10DVS")
    dataset_archive_name = str(getattr(dataset_cls, "filename", f"{dataset_name}.zip"))
    class_archives = [str(x) for x in getattr(dataset_cls, "data_filename", [])]
    class_dirs = [Path(name).stem for name in class_archives]

    root_path = Path(root_dir).expanduser()

    def _looks_like_dataset_dir(path: Path) -> bool:
        if not path.exists() or not path.is_dir():
            return False
        if (path / dataset_archive_name).exists():
            return True
        for name in class_archives:
            if (path / name).exists():
                return True
        for name in class_dirs:
            if (path / name).exists():
                return True
        try:
            next(path.rglob("*.aedat4"))
            return True
        except StopIteration:
            pass
        except Exception:
            return False
        try:
            next(path.rglob("*.aedat"))
            return True
        except StopIteration:
            return False
        except Exception:
            return False

    if _matches_data_alias(root_path.name, [dataset_name, *archive_aliases]) and _looks_like_dataset_dir(root_path):
        storage_root = root_path.parent
        dataset_dir = root_path
    else:
        storage_root = root_path
        dataset_dir = storage_root / dataset_name
    root_dir = str(storage_root)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    def _strip_archive_suffix(name: str) -> str:
        lower = str(name).lower()
        for suffix in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz", ".zip", ".tar", ".gz"):
            if lower.endswith(suffix):
                return str(name)[: -len(suffix)]
        return Path(name).stem

    def _search_roots() -> List[Path]:
        candidates = [dataset_dir, root_path, storage_root]
        unique: List[Path] = []
        seen: set[str] = set()
        for path in candidates:
            try:
                key = str(path.resolve(strict=False))
            except Exception:
                key = str(path)
            if key in seen:
                continue
            seen.add(key)
            unique.append(path)
        return unique

    def _stage_path(src: Path, dst: Path) -> None:
        try:
            if src.resolve(strict=False) == dst.resolve(strict=False):
                return
        except Exception:
            if str(src) == str(dst):
                return
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            try:
                os.symlink(str(src), str(dst), target_is_directory=True)
                return
            except Exception:
                shutil.copytree(src, dst)
                return
        try:
            os.link(src, dst)
            return
        except Exception:
            pass
        try:
            os.symlink(str(src), str(dst))
            return
        except Exception:
            pass
        shutil.copy2(src, dst)

    def _extract_local_archive(src: Path, dst_dir: Path) -> None:
        try:
            print(f"[DVS] Extracting local archive '{src}' into '{dst_dir}'.")
            extract_archive(str(src), str(dst_dir))
        except Exception as exc:
            print(f"[DVS] Local archive extract skipped for '{src}': {exc}")

    def _iter_exact_matches(name: str) -> Iterable[Path]:
        seen: set[str] = set()
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            direct = base / name
            if direct.exists():
                try:
                    key = str(direct.resolve(strict=False))
                except Exception:
                    key = str(direct)
                if key not in seen:
                    seen.add(key)
                    yield direct
            try:
                matches = base.rglob(name)
            except Exception:
                matches = []
            for match in matches:
                try:
                    key = str(match.resolve(strict=False))
                except Exception:
                    key = str(match)
                if key in seen:
                    continue
                seen.add(key)
                yield match

    def _stage_local_cifar_assets() -> None:
        archive_dst = dataset_dir / dataset_archive_name
        if not archive_dst.exists():
            for match in _iter_exact_matches(dataset_archive_name):
                if match.is_file():
                    _stage_path(match, archive_dst)
                    break

        if not archive_dst.exists():
            fallback_archives: List[Path] = []
            for base in _search_roots():
                if not base.exists() or not base.is_dir():
                    continue
                for child in base.iterdir():
                    if not child.is_file():
                        continue
                    if child.suffix.lower() != ".zip":
                        continue
                    if not _matches_data_alias(_strip_archive_suffix(child.name), archive_aliases):
                        continue
                    fallback_archives.append(child)
            for archive_path in sorted(fallback_archives):
                _stage_path(archive_path, archive_dst)
                break

        if archive_dst.exists():
            _extract_local_archive(archive_dst, dataset_dir)

        for archive_name, class_dir in zip(class_archives, class_dirs):
            class_archive_dst = dataset_dir / archive_name
            class_dir_dst = dataset_dir / class_dir

            if not class_archive_dst.exists():
                for match in _iter_exact_matches(archive_name):
                    if match.is_file():
                        _stage_path(match, class_archive_dst)
                        break

            if not class_dir_dst.exists():
                for match in _iter_exact_matches(class_dir):
                    if match.is_dir():
                        _stage_path(match, class_dir_dst)
                        break

            if class_archive_dst.exists() and not class_dir_dst.exists():
                _extract_local_archive(class_archive_dst, dataset_dir)

    _stage_local_cifar_assets()

    def _collect_local_event_files() -> List[Tuple[Path, int]]:
        class_to_label = {str(name).lower(): int(idx) for name, idx in getattr(dataset_cls, "classes", {}).items()}
        pairs: List[Tuple[Path, int]] = []
        seen: set[str] = set()
        for suffix in ("*.aedat4", "*.aedat"):
            try:
                matches = dataset_dir.rglob(suffix)
            except Exception:
                matches = []
            for match in matches:
                if not match.is_file():
                    continue
                label = None
                for parent in match.parents:
                    parent_name = parent.name.lower()
                    if parent_name in class_to_label:
                        label = class_to_label[parent_name]
                        break
                if label is None:
                    continue
                try:
                    key = str(match.resolve(strict=False))
                except Exception:
                    key = str(match)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((match, int(label)))
        pairs.sort(key=lambda item: str(item[0]))
        return pairs

    local_event_files = _collect_local_event_files()
    if local_event_files:
        ext_counts: Dict[str, int] = {}
        for path, _ in local_event_files:
            ext = path.suffix.lower()
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
        print(f"[DVS] Using local CIFAR10DVS event files: {len(local_event_files)} samples, ext_counts={ext_counts}")

    class LocalCIFAR10DVSDataset:
        sensor_size = (128, 128, 2)

        def __init__(self, items: List[Tuple[Path, int]], transform: Any = None):
            self.items = list(items)
            self.transform = transform
            self.targets = [int(label) for _, label in self.items]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> Tuple[Any, int]:
            path, target = self.items[int(index)]
            suffix = path.suffix.lower()
            if suffix == ".aedat4":
                events = read_aedat4(str(path))
            else:
                _, events = read_dvs_128(str(path))
            if self.transform is not None:
                events = self.transform(events)
            return events, int(target)

    dataset_url = getattr(dataset_cls, "url", None)
    if isinstance(dataset_url, str) and dataset_url.startswith("https://figshare.com/ndownloader/files/"):
        file_id = dataset_url.rstrip("/").split("/")[-1]
        alt_url = f"https://ndownloader.figshare.com/files/{file_id}"
        if alt_url != dataset_url:
            print(f"[DVS] Figshare URL blocked by WAF; using direct downloader: {alt_url}")
            setattr(dataset_cls, "url", alt_url)

    dataset_sig = inspect.signature(dataset_cls)
    params = dataset_sig.parameters
    root_param = None
    for key in ("root", "data_path", "path", "root_dir", "data_dir", "data_root", "save_to", "base_folder"):
        if key in params:
            root_param = key
            break
    split_param = None
    for key in ("train", "train_split", "split", "mode", "set"):
        if key in params:
            split_param = key
            break
    download_param = None
    for key in ("download", "download_and_prepare"):
        if key in params:
            download_param = key
            break
    positional_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_params = [p for p in positional_params if p.default is inspect._empty]

    def build_dataset(train: bool | None) -> Any:
        if train is None and local_event_files:
            return LocalCIFAR10DVSDataset(local_event_files)
        kwargs: Dict[str, Any] = {}
        args: List[Any] = []
        if root_param is not None:
            kwargs[root_param] = root_dir
        elif required_params:
            args.append(root_dir)
        if train is not None and split_param is not None:
            if split_param == "train":
                kwargs[split_param] = train
            else:
                kwargs[split_param] = "train" if train else "test"
        if download_param is not None:
            kwargs[download_param] = True
        try:
            return dataset_cls(*args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            exc_name = type(exc).__name__
            if (
                "File not found or corrupted" not in msg
                and "HTTP Error 403" not in msg
                and exc_name not in {"HTTPError", "URLError"}
            ):
                raise
            archive_path = dataset_dir / dataset_archive_name
            class_lines = "\n".join(
                f"- {name} -> {dataset_dir / name}" for name in class_archives
            )
            raise RuntimeError(
                "Auto-download for DVS-CIFAR10 failed (Figshare is blocked in this environment).\n"
                "The loader first checked local AutoDL-style data roots but could not stage a valid CIFAR10DVS dataset.\n"
                "Expected local assets under:\n"
                f"  {dataset_dir}\n"
                f"- {dataset_archive_name} -> {archive_path}\n"
                f"{class_lines}\n"
                "You can provide either the full official archive, the ten per-class zip files, "
                "or an already extracted CIFAR10DVS directory tree there. "
                "Alternatively, provide a preprocessed file via --dvs-npz."
            ) from exc

    def split_full_dataset(
        dataset: Any,
        train_fraction: float = 0.9,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        total = len(dataset)
        if total <= 0:
            raise RuntimeError("DVS-CIFAR10 dataset is empty.")
        targets = getattr(dataset, "targets", None)
        rng = np.random.default_rng(seed)
        if targets is None or len(targets) != total:
            indices = np.arange(total)
            rng.shuffle(indices)
            split_idx = int(total * train_fraction)
            split_idx = min(max(1, split_idx), total - 1)
            return indices[:split_idx], indices[split_idx:]

        targets = np.asarray(targets)
        train_indices: List[int] = []
        test_indices: List[int] = []
        for label in np.unique(targets):
            label_indices = np.where(targets == label)[0]
            rng.shuffle(label_indices)
            split_idx = int(len(label_indices) * train_fraction)
            split_idx = min(max(1, split_idx), len(label_indices) - 1)
            train_indices.extend(label_indices[:split_idx])
            test_indices.extend(label_indices[split_idx:])
        train_array = np.array(train_indices, dtype=np.int64)
        test_array = np.array(test_indices, dtype=np.int64)
        rng.shuffle(train_array)
        rng.shuffle(test_array)
        return train_array, test_array

    def materialize(
        dataset: Any,
        split: str,
        limit: int | None,
        indices: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if indices is None:
            indices = np.arange(len(dataset))
        indices = np.asarray(indices, dtype=np.int64)
        total = len(indices)
        count = total if limit is None else min(total, limit)
        if count <= 0:
            raise RuntimeError("Requested zero samples for DVS-CIFAR10 preparation.")

        def maybe_merge_polarity(frames: Any) -> Any:
            if use_polarity or not hasattr(frames, "ndim") or frames.ndim != 4:
                return frames
            # Handle both (T, C, H, W) and (T, H, W, C).
            if frames.shape[1] <= 4 and frames.shape[-1] > 4:
                return frames.sum(axis=1)
            if frames.shape[-1] <= 4 and frames.shape[1] > 4:
                return frames.sum(axis=-1)
            if frames.shape[1] in (1, 2, 3, 4):
                return frames.sum(axis=1)
            return frames.sum(axis=-1)

        first_frames, first_label = dataset[int(indices[0])]
        first_frames = maybe_merge_polarity(first_frames)

        def downsample_frames(frames: Any) -> np.ndarray:
            arr = np.asarray(frames)
            if spatial_downsample <= 1:
                return arr
            f = spatial_downsample

            if arr.ndim == 3:
                t, h, w = arr.shape
                if h % f != 0 or w % f != 0:
                    raise RuntimeError(f"Spatial downsample factor {f} does not divide frame size {(h, w)}.")
                reshaped = arr.reshape(t, h // f, f, w // f, f)
                summed = reshaped.sum(axis=(2, 4), dtype=np.uint32)
                return np.clip(summed, 0, np.iinfo(np.uint16).max).astype(np.uint16)

            if arr.ndim == 4:
                # Handle both (T, C, H, W) and (T, H, W, C).
                if arr.shape[1] <= 4 and arr.shape[2] > 4 and arr.shape[3] > 4:
                    t, c, h, w = arr.shape
                    if h % f != 0 or w % f != 0:
                        raise RuntimeError(f"Spatial downsample factor {f} does not divide frame size {(h, w)}.")
                    reshaped = arr.reshape(t, c, h // f, f, w // f, f)
                    summed = reshaped.sum(axis=(3, 5), dtype=np.uint32)
                    return np.clip(summed, 0, np.iinfo(np.uint16).max).astype(np.uint16)
                if arr.shape[-1] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
                    t, h, w, c = arr.shape
                    if h % f != 0 or w % f != 0:
                        raise RuntimeError(f"Spatial downsample factor {f} does not divide frame size {(h, w)}.")
                    reshaped = arr.reshape(t, h // f, f, w // f, f, c)
                    summed = reshaped.sum(axis=(2, 4), dtype=np.uint32)
                    return np.clip(summed, 0, np.iinfo(np.uint16).max).astype(np.uint16)

            raise RuntimeError(f"Unsupported frame shape for spatial downsample: {arr.shape}")

        first_frames = downsample_frames(first_frames)
        frames_shape = first_frames.shape
        x_data = np.zeros((count,) + frames_shape, dtype=np.uint16)
        y_data = np.zeros((count,), dtype=np.int64)
        x_data[0] = np.asarray(first_frames).astype(np.uint16)
        y_data[0] = int(first_label)
        for idx in range(1, count):
            frames, label = dataset[int(indices[idx])]
            frames = downsample_frames(maybe_merge_polarity(frames))
            x_data[idx] = np.asarray(frames).astype(np.uint16)
            y_data[idx] = int(label)
            if idx % 1000 == 0:
                print(f"[DVS] Processed {idx}/{count} {split} samples")
        return x_data, y_data

    print("[DVS] Preparing DVS-CIFAR10 npz. This may take a while.")
    if split_param is None:
        dataset = build_dataset(None)
        expected_total = 10000
        expected_classes = 10
        total = len(dataset)
        targets = getattr(dataset, "targets", None)
        unique_labels = set(int(x) for x in targets) if targets is not None else set()
        if total < 9000 or len(unique_labels) < expected_classes:
            print(
                f"[DVS] Detected incomplete CIFAR10-DVS dataset (samples={total}, classes={len(unique_labels)}). "
                "Attempting repair via re-extract..."
            )
            try:
                if hasattr(dataset, "download"):
                    dataset.download()
                data_filename = getattr(dataset_cls, "data_filename", None)
                base_dir = getattr(dataset, "location_on_system", None)
                if data_filename and base_dir:
                    for fname in data_filename:
                        archive_path = os.path.join(base_dir, fname)
                        if os.path.exists(archive_path):
                            extract_archive(archive_path)
            except Exception as exc:
                print(f"[DVS] Repair attempt failed: {exc}")
            dataset = build_dataset(None)
            total = len(dataset)
            targets = getattr(dataset, "targets", None)
            unique_labels = set(int(x) for x in targets) if targets is not None else set()
            if total < 9000 or len(unique_labels) < expected_classes:
                raise RuntimeError(
                    "CIFAR10-DVS download seems incomplete. "
                    f"Got {total} samples across {len(unique_labels)} classes; expected ~{expected_total}. "
                    f"Delete '{root_dir}' and retry."
                )
        transform = ToFrame(sensor_size=dataset.sensor_size, n_time_bins=time_bins)
        dataset.transform = transform
        train_idx, test_idx = split_full_dataset(dataset)
        x_train, y_train = materialize(dataset, "train", train_limit, train_idx)
        x_test, y_test = materialize(dataset, "test", test_limit, test_idx)
    else:
        train_dataset = build_dataset(True)
        train_transform = ToFrame(sensor_size=train_dataset.sensor_size, n_time_bins=time_bins)
        train_dataset.transform = train_transform
        x_train, y_train = materialize(train_dataset, "train", train_limit)

        test_dataset = build_dataset(False)
        test_transform = ToFrame(sensor_size=test_dataset.sensor_size, n_time_bins=time_bins)
        test_dataset.transform = test_transform
        x_test, y_test = materialize(test_dataset, "test", test_limit)

    meta: Dict[str, Any] = {
        "meta_version": np.asarray(1, dtype=np.int64),
        "meta_dataset": np.asarray(getattr(dataset_cls, "__name__", "unknown")),
        "meta_time_bins": np.asarray(int(time_bins), dtype=np.int64),
        "meta_spatial_downsample": np.asarray(int(spatial_downsample), dtype=np.int64),
        "meta_use_polarity": np.asarray(1 if use_polarity else 0, dtype=np.int8),
        "meta_train_limit": np.asarray(-1 if train_limit is None else int(train_limit), dtype=np.int64),
        "meta_test_limit": np.asarray(-1 if test_limit is None else int(test_limit), dtype=np.int64),
    }
    if compress:
        np.savez_compressed(npz_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, **meta)
    else:
        np.savez(npz_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, **meta)
    print(f"[DVS] Saved prepared dataset to {npz_path}")
    return npz_path


def load_dvs_cifar10_sequences(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
    time_bins: int = 10,
    spatial_downsample: int = 1,
    use_polarity: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    default_root = root or str(
        _resolve_data_root(
            "dvs_cifar10",
            ["dvs_cifar10", "dvscifar10", "dvs_cifar", "dvscifar", "cifar10dvs"],
        )
    )
    candidate = npz_path or os.path.join(default_root, "dvs_cifar10.npz")
    if not os.path.exists(candidate):
        if auto_download:
            prepare_dvs_cifar10_npz(
                candidate,
                root=root,
                time_bins=time_bins,
                spatial_downsample=spatial_downsample,
                use_polarity=use_polarity,
                train_limit=train_limit,
                test_limit=test_limit,
            )
        else:
            raise RuntimeError(
                "DVS-CIFAR10 npz not found. Provide a preprocessed file via --dvs-npz.\n"
                "Expected keys: x_train/y_train/x_test/y_test (preferred) or train_inputs/train_labels."
            )
    expected_time_bins = int(max(1, int(time_bins)))
    spatial_downsample = max(1, int(spatial_downsample))

    def _load_npz_arrays(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        data = np.load(path)
        x_train = data.get("x_train", data.get("train_inputs"))
        y_train = data.get("y_train", data.get("train_labels"))
        x_test = data.get("x_test", data.get("test_inputs"))
        y_test = data.get("y_test", data.get("test_labels"))
        if x_train is None or y_train is None or x_test is None or y_test is None:
            raise RuntimeError("DVS-CIFAR10 npz missing required arrays.")
        meta_time_bins = data.get("meta_time_bins")
        meta_use_polarity = data.get("meta_use_polarity")
        meta_spatial_downsample = data.get("meta_spatial_downsample")
        meta_train_limit = data.get("meta_train_limit")
        meta_test_limit = data.get("meta_test_limit")
        meta_dataset = data.get("meta_dataset")
        meta: Dict[str, Any] = {
            "time_bins": None if meta_time_bins is None else int(np.asarray(meta_time_bins).item()),
            "use_polarity": None
            if meta_use_polarity is None
            else bool(int(np.asarray(meta_use_polarity).item())),
            "spatial_downsample": None
            if meta_spatial_downsample is None
            else int(np.asarray(meta_spatial_downsample).item()),
            "train_limit": None
            if meta_train_limit is None
            else (
                None
                if int(np.asarray(meta_train_limit).item()) < 0
                else int(np.asarray(meta_train_limit).item())
            ),
            "test_limit": None
            if meta_test_limit is None
            else (
                None if int(np.asarray(meta_test_limit).item()) < 0 else int(np.asarray(meta_test_limit).item())
            ),
            "dataset": None if meta_dataset is None else str(np.asarray(meta_dataset).item()),
        }
        return x_train, y_train, x_test, y_test, meta

    x_train, y_train, x_test, y_test, meta = _load_npz_arrays(candidate)

    mismatch: List[str] = []
    file_time_bins = meta.get("time_bins")
    if file_time_bins is not None and int(file_time_bins) != expected_time_bins:
        mismatch.append(f"time_bins(file={file_time_bins}, req={expected_time_bins})")
    file_use_polarity = meta.get("use_polarity")
    if file_use_polarity is not None and bool(file_use_polarity) != bool(use_polarity):
        mismatch.append(f"use_polarity(file={file_use_polarity}, req={bool(use_polarity)})")
    file_spatial_downsample = meta.get("spatial_downsample")
    if file_spatial_downsample is not None and int(file_spatial_downsample) != spatial_downsample:
        mismatch.append(f"spatial_downsample(file={file_spatial_downsample}, req={spatial_downsample})")
    if file_spatial_downsample is None and spatial_downsample != 1:
        mismatch.append("spatial_downsample(file=unknown, req!=1)")

    inferred_time_bins = int(x_train.shape[1]) if x_train.ndim in (4, 5) else None
    if inferred_time_bins is not None and inferred_time_bins != expected_time_bins:
        mismatch.append(f"time_bins(file={inferred_time_bins}, req={expected_time_bins})")
    if use_polarity and x_train.ndim != 5:
        mismatch.append(f"polarity_shape(file_ndim={x_train.ndim}, req=5)")
    if not use_polarity and x_train.ndim == 5:
        mismatch.append(f"polarity_shape(file_ndim=5, req=4)")

    file_train_limit = meta.get("train_limit")
    file_test_limit = meta.get("test_limit")
    if train_limit is None and file_train_limit is not None:
        mismatch.append(f"train_limit(file={file_train_limit}, req=None)")
    if test_limit is None and file_test_limit is not None:
        mismatch.append(f"test_limit(file={file_test_limit}, req=None)")
    if train_limit is not None and file_train_limit is not None and int(file_train_limit) < int(train_limit):
        mismatch.append(f"train_limit(file={file_train_limit}, req={int(train_limit)})")
    if test_limit is not None and file_test_limit is not None and int(file_test_limit) < int(test_limit):
        mismatch.append(f"test_limit(file={file_test_limit}, req={int(test_limit)})")

    if train_limit is None and int(x_train.shape[0]) < 1000:
        mismatch.append(f"train_samples(file={int(x_train.shape[0])}, req>=1000)")
    if test_limit is None and int(x_test.shape[0]) < 100:
        mismatch.append(f"test_samples(file={int(x_test.shape[0])}, req>=100)")

    if mismatch and auto_download:
        print(f"[DVS] Cached DVS-CIFAR10 npz incompatible ({', '.join(mismatch)}). Rebuilding: {candidate}")
        prepare_dvs_cifar10_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            spatial_downsample=spatial_downsample,
            use_polarity=use_polarity,
            train_limit=train_limit,
            test_limit=test_limit,
        )
        x_train, y_train, x_test, y_test, meta = _load_npz_arrays(candidate)

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    try:
        x_train = to_sequence_features(x_train)
        x_test = to_sequence_features(x_test)
        x_train, x_test = normalize_train_test(x_train, x_test)
    except MemoryError as exc:
        n_train = int(getattr(x_train, "shape", (0,))[0])
        time_steps = expected_time_bins
        if getattr(x_train, "ndim", 0) == 3:
            input_size = int(getattr(x_train, "shape", (0, 0))[1])
            time_steps = int(getattr(x_train, "shape", (0, 0, 0))[2])
            approx_gb = (n_train * input_size * time_steps * 4) / (1024**3)
            raise RuntimeError(
                "Out of RAM while materializing DVS-CIFAR10 sequences as float32. "
                f"Requested ~{approx_gb:.1f} GiB for x_train alone. "
                "Fix: reduce memory by using --dvs-spatial-downsample 4 (32x32), "
                "or --dvs-no-polarity, or smaller --dvs-time-bins, or set --train-limit/--test-limit, "
                "or run on a machine with more RAM."
            ) from exc
        if getattr(x_train, "ndim", 0) == 4:
            h = int(getattr(x_train, "shape", (0, 0, 0, 0))[2])
            w = int(getattr(x_train, "shape", (0, 0, 0, 0))[3])
            channels = 1
        elif getattr(x_train, "ndim", 0) == 5:
            # (N, T, H, W, C) or (N, T, C, H, W)
            a, b, c = int(x_train.shape[2]), int(x_train.shape[3]), int(x_train.shape[4])
            if c <= 4 and a > 4 and b > 4:
                h, w, channels = a, b, c
            elif a <= 4 and b > 4 and c > 4:
                channels, h, w = a, b, c
            else:
                h, w, channels = a, b, c
        else:
            h, w, channels = 128, 128, 2 if use_polarity else 1

        input_size = int(h) * int(w) * int(max(1, channels))
        approx_gb = (n_train * input_size * time_steps * 4) / (1024**3)
        raise RuntimeError(
            "Out of RAM while materializing DVS-CIFAR10 sequences as float32. "
            f"Requested ~{approx_gb:.1f} GiB for x_train alone. "
            "Fix: reduce memory by using --dvs-spatial-downsample 4 (32x32), "
            "or --dvs-no-polarity, or smaller --dvs-time-bins, or set --train-limit/--test-limit, "
            "or run on a machine with more RAM."
        ) from exc

    time_steps = x_train.shape[2]
    train_targets = build_repeated_targets(y_train.astype(np.int64), 10, time_steps)
    test_targets = build_repeated_targets(y_test.astype(np.int64), 10, time_steps)
    return x_train, train_targets, y_train.astype(np.int64), x_test, test_targets, y_test.astype(np.int64)


def prepare_shd_npz(
    npz_path: str,
    root: str | None = None,
    time_bins: int = 100,
    train_limit: int | None = None,
    test_limit: int | None = None,
    compress: bool = True,
) -> str:
    time_bins = max(1, int(time_bins))
    if not ensure_python_package("tonic"):
        raise RuntimeError(
            "Auto-download for SHD requires the tonic package.\n"
            "Install it with: pip install tonic"
        )

    import inspect

    import tonic.datasets as tonic_datasets  # type: ignore
    from tonic.transforms import ToFrame  # type: ignore

    root_dir = root or os.path.join("data", "shd")
    os.makedirs(root_dir, exist_ok=True)
    out_dir = os.path.dirname(npz_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dataset_cls = getattr(tonic_datasets, "SHD", None)
    if dataset_cls is None:
        raise RuntimeError(
            "Could not find SHD dataset in tonic.datasets. Try upgrading tonic: pip install -U tonic"
        )

    params = inspect.signature(dataset_cls).parameters
    root_param = None
    for key in ("root", "save_to", "data_path", "path"):
        if key in params:
            root_param = key
            break
    split_param = None
    for key in ("train", "train_split", "split", "mode", "set"):
        if key in params:
            split_param = key
            break
    positional_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_params = [p for p in positional_params if p.default is inspect._empty]

    def build_dataset(train: bool) -> Any:
        kwargs: Dict[str, Any] = {}
        args: List[Any] = []
        if root_param is not None:
            kwargs[root_param] = root_dir
        elif required_params:
            args.append(root_dir)
        if split_param is not None:
            if split_param == "train":
                kwargs[split_param] = train
            else:
                kwargs[split_param] = "train" if train else "test"
        return dataset_cls(*args, **kwargs)

    def frames_to_sequence(frames: Any) -> np.ndarray:
        frames_np = np.asarray(frames)
        if frames_np.ndim < 2:
            raise ValueError(f"Unexpected SHD frame shape: {frames_np.shape}")
        t_steps = int(frames_np.shape[0])
        feat = int(np.prod(frames_np.shape[1:]))
        return frames_np.reshape(t_steps, feat).transpose(1, 0)

    def materialize(dataset: Any, split: str, limit: int | None) -> Tuple[np.ndarray, np.ndarray]:
        total = len(dataset)
        count = total if limit is None else min(total, limit)
        if count <= 0:
            raise RuntimeError("Requested zero samples for SHD preparation.")

        first_frames, first_label = dataset[0]
        first_seq = frames_to_sequence(first_frames)
        x_data = np.zeros((count,) + first_seq.shape, dtype=np.uint16)
        y_data = np.zeros((count,), dtype=np.int64)
        x_data[0] = first_seq.astype(np.uint16)
        y_data[0] = int(first_label)

        for idx in range(1, count):
            frames, label = dataset[idx]
            x_data[idx] = frames_to_sequence(frames).astype(np.uint16)
            y_data[idx] = int(label)
            if idx % 1000 == 0:
                print(f"[SHD] Processed {idx}/{count} {split} samples")
        return x_data, y_data

    print("[SHD] Preparing SHD npz. This may take a while.")
    train_dataset = build_dataset(True)
    train_transform = ToFrame(sensor_size=train_dataset.sensor_size, n_time_bins=time_bins)
    train_dataset.transform = train_transform
    x_train, y_train = materialize(train_dataset, "train", train_limit)

    test_dataset = build_dataset(False)
    test_transform = ToFrame(sensor_size=test_dataset.sensor_size, n_time_bins=time_bins)
    test_dataset.transform = test_transform
    x_test, y_test = materialize(test_dataset, "test", test_limit)

    if compress:
        np.savez_compressed(npz_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    else:
        np.savez(npz_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"[SHD] Saved prepared dataset to {npz_path}")
    return npz_path


def load_shd_sequences(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
    time_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    default_root = root or os.path.join("data", "shd")
    candidate = npz_path or os.path.join(default_root, "shd.npz")
    if not os.path.exists(candidate):
        if not auto_download:
            raise RuntimeError(
                "SHD npz not found. Provide a preprocessed file via --shd-npz.\n"
                "Expected keys: x_train/y_train/x_test/y_test."
            )
        prepare_shd_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            train_limit=train_limit,
            test_limit=test_limit,
        )
    data = np.load(candidate)
    x_train = data.get("x_train", data.get("train_inputs"))
    y_train = data.get("y_train", data.get("train_labels"))
    x_test = data.get("x_test", data.get("test_inputs"))
    y_test = data.get("y_test", data.get("test_labels"))
    if x_train is None or y_train is None or x_test is None or y_test is None:
        raise RuntimeError("SHD npz missing required arrays.")

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)
    x_train, x_test = normalize_train_test(x_train, x_test)

    y_train_i = y_train.astype(np.int64)
    y_test_i = y_test.astype(np.int64)
    max_train = int(np.max(y_train_i)) if y_train_i.size else -1
    max_test = int(np.max(y_test_i)) if y_test_i.size else -1
    num_classes = max(max_train, max_test) + 1
    if num_classes <= 0:
        raise RuntimeError("SHD labels are empty; cannot infer num_classes.")

    time_steps = int(x_train.shape[2])
    train_targets = build_repeated_targets(y_train_i, num_classes, time_steps)
    test_targets = build_repeated_targets(y_test_i, num_classes, time_steps)
    return x_train, train_targets, y_train_i, x_test, test_targets, y_test_i


def generate_lorenz_sequences(
    num_samples: int,
    seq_len: int,
    frame_h: int,
    frame_w: int,
    dt: float,
    sigma: float,
    rho: float,
    beta: float,
    warmup: int,
    seed: int,
    blur_sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    grid_x, grid_y = np.meshgrid(np.arange(frame_w), np.arange(frame_h))

    x_min, x_max = -30.0, 30.0
    z_min, z_max = 0.0, 50.0

    inputs = np.zeros((num_samples, frame_h * frame_w, seq_len), dtype=np.float32)
    targets = np.zeros((num_samples, frame_h * frame_w, seq_len), dtype=np.float32)

    for i in range(num_samples):
        state = rng.normal(scale=0.5, size=(3,)).astype(np.float32) + np.array([0.0, 1.0, 1.0], dtype=np.float32)
        for _ in range(warmup):
            x, y, z = state
            dx = sigma * (y - x)
            dy = x * (rho - z) - y
            dz = x * y - beta * z
            state = state + dt * np.array([dx, dy, dz], dtype=np.float32)

        frames: List[np.ndarray] = []
        for _ in range(seq_len + 1):
            x, y, z = state
            dx = sigma * (y - x)
            dy = x * (rho - z) - y
            dz = x * y - beta * z
            state = state + dt * np.array([dx, dy, dz], dtype=np.float32)

            x_norm = (x - x_min) / (x_max - x_min)
            z_norm = (z - z_min) / (z_max - z_min)
            cx = np.clip(x_norm, 0.0, 1.0) * (frame_w - 1)
            cy = np.clip(z_norm, 0.0, 1.0) * (frame_h - 1)

            dist2 = (grid_x - cx) ** 2 + (grid_y - cy) ** 2
            frame = np.exp(-dist2 / (2.0 * blur_sigma**2)).astype(np.float32)
            frames.append(frame)

        for t in range(seq_len):
            inputs[i, :, t] = frames[t].reshape(-1)
            targets[i, :, t] = frames[t + 1].reshape(-1)

    return inputs, targets


def extract_params(model: Any) -> Dict[str, np.ndarray]:
    custom_extract = getattr(model, "extract_params_np", None)
    if callable(custom_extract):
        return dict(custom_extract())
    params: Dict[str, np.ndarray] = {}
    for name in ("W_hh", "W_xh", "b_h", "W_hy", "b_y"):
        value = getattr(model, name)
        if torch.is_tensor(value):
            params[name] = value.detach().cpu().numpy().copy()
        else:
            params[name] = np.asarray(value, dtype=np.float32).copy()
    return params


def load_params(model: Any, params: Dict[str, np.ndarray]) -> None:
    custom_load = getattr(model, "load_params_np", None)
    if callable(custom_load):
        custom_load(params)
        if hasattr(model, "reset_state_buffers"):
            model.reset_state_buffers()
        if hasattr(model, "reset_optimizer"):
            model.reset_optimizer()
        elif hasattr(model, "optimizer") and hasattr(model.optimizer, "state"):
            model.optimizer.state.clear()
        return
    for name in ("W_hh", "W_xh", "b_h", "W_hy", "b_y"):
        value = params[name]
        current = getattr(model, name)
        if torch.is_tensor(current):
            tensor = to_tensor(value, device=current.device, dtype=current.dtype)
            with torch.no_grad():
                current.copy_(tensor)
        else:
            setattr(model, name, value.copy())
    oracle_id = getattr(model, "oracle_id", None)
    if oracle_id is not None:
        OracleBufferStore.reset(str(oracle_id))
    if hasattr(model, "reset_state_buffers"):
        model.reset_state_buffers()
    if hasattr(model, "reset_optimizer"):
        model.reset_optimizer()
    elif hasattr(model, "optimizer") and hasattr(model.optimizer, "state"):
        model.optimizer.state.clear()


def extract_model_hparams(model: Any) -> Dict[str, Any]:
    hparams: Dict[str, Any] = {}

    for attr in (
        "eta",
        "loss_mode",
        "max_grad_norm",
        "time_normalization",
        "tbptt_steps",
        "runtime_opt",
        "cola_variant",
        "cola_impl",
    ):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if isinstance(value, (int, float, bool, str)) or value is None:
                hparams[attr] = value
            else:
                try:
                    hparams[attr] = float(value)
                except Exception:
                    hparams[attr] = str(value)

    # E-Prop / RFLO
    if hasattr(model, "decay_lambda"):
        hparams["decay_lambda"] = float(getattr(model, "decay_lambda"))
    if hasattr(model, "feedback_type"):
        hparams["feedback_type"] = str(getattr(model, "feedback_type"))
    if hasattr(model, "epsilon_perturbation"):
        hparams["epsilon_perturbation"] = float(getattr(model, "epsilon_perturbation"))
    if hasattr(model, "epsilon_stability"):
        hparams["epsilon_stability"] = float(getattr(model, "epsilon_stability"))
    if hasattr(model, "snap_level"):
        hparams["snap_level"] = int(getattr(model, "snap_level"))

    # Strict FPTT
    for attr in ("parts", "grad_clip", "oracle_momentum", "warmup_epochs", "oracle_id", "label_mode", "use_oracle"):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if isinstance(value, (int, float, bool, str)) or value is None:
                hparams[attr] = value
            else:
                hparams[attr] = str(value)
    if hasattr(model, "_regularizer"):
        reg = getattr(model, "_regularizer")
        for attr in ("alpha", "beta", "rho", "lmbda"):
            if hasattr(reg, attr):
                hparams[f"reg_{attr}"] = float(getattr(reg, attr))

    # Local-rule specific (stability-related)
    for attr in ("lambda_window", "lambda_cap", "denom_floor", "alpha_rho", "lambda_rho"):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if isinstance(value, (int, float, bool, str)) or value is None:
                hparams[attr] = value
            else:
                try:
                    hparams[attr] = float(value)
                except Exception:
                    hparams[attr] = str(value)

    return hparams


def train_batches(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    batch_size: int,
    epochs: int,
    seed: int,
    use_surrogates: bool = False,
    step_weights: np.ndarray | torch.Tensor | None = None,
    epoch_offset: int = 0,
    progress: bool = False,
    progress_prefix: str = "[TRAIN]",
) -> Dict[str, float]:
    """Train one sequence model across all minibatches for the requested epochs."""
    rng = np.random.default_rng(seed)
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    time_steps = inputs_t.shape[2]
    output_size = targets_t.shape[1]
    batches_per_epoch = math.ceil(int(inputs_t.shape[0]) / batch_size)
    if step_weights is not None and step_weights.shape[0] != time_steps:
        raise ValueError("step_weights length must match the sequence length.")
    if hasattr(model, "step_weights"):
        model.step_weights = to_tensor(step_weights, device=device, dtype=torch.float32) if step_weights is not None else None

    metric_totals: Dict[str, float] = {}
    metric_batches = 0

    # FPTT surrogate targets are accumulated across batches and refreshed once per epoch.
    for epoch in range(epochs):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch + epoch_offset)
        epoch_label = epoch + epoch_offset + 1
        epoch_total = epoch_offset + epochs
        if progress:
            print(
                f"{progress_prefix} epoch={epoch_label:02d}/{epoch_total:02d} | "
                f"batches={batches_per_epoch} | time_steps={int(time_steps)}",
                flush=True,
            )
        if use_surrogates and supports_fptt_surrogates(model):
            if model.fptt_Q_prev is None:
                Q0 = torch.full(
                    (output_size, time_steps),
                    1.0 / output_size,
                    dtype=torch.float32,
                    device=device,
                )
                model.enable_fptt_surrogates(time_steps, output_size, Q0)
            model.reset_fptt_epoch_accumulators(time_steps, output_size)

        log_every = max(1, batches_per_epoch // 5)
        batch_idx = 0
        for inputs_batch, targets_batch in iterate_minibatches(inputs_t, targets_t, batch_size, rng):
            batch_idx += 1
            if is_local_rule_model(model):
                if model.runtime_opt == "cuda_graph" and int(inputs_batch.shape[0]) == int(batch_size):
                    model.run_one_cycle_and_update_directly_cuda_graph(inputs_batch, targets_batch)
                else:
                    h_prev = get_zero_model_state(model, int(inputs_batch.shape[0]), device)
                    model.run_one_cycle_and_update_directly_noloss(inputs_batch, targets_batch, h_prev)
            else:
                h_prev = get_zero_model_state(model, int(inputs_batch.shape[0]), device)
                if (
                    getattr(model, "runtime_opt", "none") == "cuda_graph"
                    and int(inputs_batch.shape[0]) == int(batch_size)
                    and hasattr(model, "train_batch_cuda_graph")
                ):
                    model.train_batch_cuda_graph(inputs_batch, targets_batch)
                else:
                    model.train_batch(inputs_batch, targets_batch, h_prev)
            if progress and (batch_idx % log_every == 0 or batch_idx == batches_per_epoch):
                print(
                    f"{progress_prefix} epoch={epoch_label:02d}/{epoch_total:02d} | "
                    f"batch={batch_idx:04d}/{batches_per_epoch:04d}",
                    flush=True,
                )
            batch_values: Dict[str, float] = {}
            batch_metrics = getattr(model, "last_train_metrics", None)
            if isinstance(batch_metrics, dict) and batch_metrics:
                for key, value in batch_metrics.items():
                    try:
                        scalar = float(value)
                    except Exception:
                        continue
                    if not math.isfinite(scalar):
                        continue
                    batch_values[str(key)] = scalar
            grad_norm = _current_grad_norm(model)
            if grad_norm is not None and "grad_norm" not in batch_values:
                batch_values["grad_norm"] = grad_norm
            if batch_values:
                for key, value in batch_values.items():
                    metric_totals[key] = metric_totals.get(key, 0.0) + value
                metric_batches += 1

        if use_surrogates and supports_fptt_surrogates(model):
            model.finalize_fptt_epoch()

    if metric_batches <= 0:
        return {}
    return {key: value / float(metric_batches) for key, value in metric_totals.items()}


def train_epoch_lm(
    model: Any,
    data: np.ndarray | torch.Tensor,
    vocab_size: int,
    block_size: int,
    batch_size: int,
    steps: int,
    seed: int,
    epoch: int,
    use_surrogates: bool = False,
    progress: bool = False,
    progress_prefix: str = "[TRAIN-LM]",
) -> None:
    """Train one language-model epoch using the shared sequence-model API."""
    if hasattr(model, "set_epoch"):
        model.set_epoch(epoch)
    rng = np.random.default_rng(seed)
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    # Language models can reuse the same per-step FPTT surrogate target schedule.
    if use_surrogates and supports_fptt_surrogates(model):
        if model.fptt_Q_prev is None:
            Q0 = torch.full(
                (vocab_size, block_size),
                1.0 / vocab_size,
                dtype=torch.float32,
                device=device,
            )
            model.enable_fptt_surrogates(block_size, vocab_size, Q0)
        model.reset_fptt_epoch_accumulators(block_size, vocab_size)
    if progress:
        print(
            f"{progress_prefix} lm_epoch={int(epoch)+1:02d} | steps={int(steps)} | block_size={int(block_size)}",
            flush=True,
        )
    log_every = max(1, int(steps) // 5)
    for step_idx, (inputs, targets) in enumerate(batch_iterator(data, vocab_size, block_size, batch_size, steps, rng), start=1):
        inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
        targets_t = to_tensor(targets, device=device, dtype=torch.float32)
        if is_local_rule_model(model):
            if model.runtime_opt == "cuda_graph" and int(inputs_t.shape[0]) == int(batch_size):
                model.run_one_cycle_and_update_directly_cuda_graph(inputs_t, targets_t)
            else:
                h_prev = get_zero_model_state(model, int(inputs_t.shape[0]), device)
                model.run_one_cycle_and_update_directly_noloss(inputs_t, targets_t, h_prev)
        else:
            h_prev = get_zero_model_state(model, int(inputs_t.shape[0]), device)
            if (
                getattr(model, "runtime_opt", "none") == "cuda_graph"
                and int(inputs_t.shape[0]) == int(batch_size)
                and hasattr(model, "train_batch_cuda_graph")
            ):
                model.train_batch_cuda_graph(inputs_t, targets_t)
            else:
                model.train_batch(inputs_t, targets_t, h_prev)
        if progress and (step_idx % log_every == 0 or step_idx == int(steps)):
            print(
                f"{progress_prefix} lm_epoch={int(epoch)+1:02d} | step={int(step_idx):04d}/{int(steps):04d}",
                flush=True,
            )
    if use_surrogates and supports_fptt_surrogates(model):
        model.finalize_fptt_epoch()


def scan_gains_classification(
    gains: np.ndarray,
    build_model: callable,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    train_labels: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    val_labels: np.ndarray,
    batch_size: int,
    scan_epochs: int,
    seed: int,
    lyapunov_driver: np.ndarray | None = None,
    use_surrogates: bool = False,
    step_weights: np.ndarray | None = None,
    plot_dir: Path | None = None,
    plot_tag: str | None = None,
    task_label: str | None = None,
    plot_show: bool = False,
    test_inputs: np.ndarray | torch.Tensor | None = None,
    test_targets: np.ndarray | torch.Tensor | None = None,
    test_labels: np.ndarray | torch.Tensor | None = None,
) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
    """Select the best recurrent gain from a short scan on the validation split."""
    scan_g: List[float] = []
    scan_metric: List[float] = []
    scan_loss: List[float] = []
    scan_lyap_pre: List[float] = []
    scan_lyap_post: List[float] = []
    scan_rows: List[Dict[str, Any]] = []
    has_test_split = test_inputs is not None and test_targets is not None and test_labels is not None

    num_gains = int(np.asarray(gains).size)
    batches_per_epoch = math.ceil(int(train_inputs.shape[0]) / batch_size)
    time_steps = int(train_inputs.shape[2])
    print(
        f"[SCAN] start | gains={num_gains} | scan_epochs={int(scan_epochs)} | "
        f"train={int(train_inputs.shape[0])} | batches/epoch={batches_per_epoch} | time_steps={time_steps}",
        flush=True,
    )

    for gain_idx, g in enumerate(gains, start=1):
        prefix = f"[SCAN {gain_idx}/{num_gains} g={float(g):.3f}]"
        print(f"{prefix} init", flush=True)
        model = build_model()
        model.initialize_weights_with_gain(float(g), seed=seed)
        init_params = extract_params(model)
        lambda_pre = float("nan")
        if lyapunov_driver is not None:
            print(f"{prefix} lyap=pre", flush=True)
            lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        train_start = time.perf_counter()
        train_batches(
            model,
            train_inputs,
            train_targets,
            batch_size,
            scan_epochs,
            seed + 1,
            use_surrogates=use_surrogates,
            step_weights=step_weights,
            progress=True,
            progress_prefix=prefix,
        )
        train_sec = time.perf_counter() - train_start
        val_loss, val_acc = evaluate_classifier_final_step(model, val_inputs, val_targets, val_labels, batch_size)
        test_loss = float("nan")
        test_acc = float("nan")
        if has_test_split:
            test_loss, test_acc = evaluate_classifier_final_step(
                model,
                test_inputs,
                test_targets,
                test_labels,
                batch_size,
            )
        lambda_post = float("nan")
        if lyapunov_driver is not None:
            print(f"{prefix} lyap=post", flush=True)
            lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        scan_g.append(float(g))
        scan_metric.append(float(val_acc))
        scan_loss.append(float(val_loss))
        scan_lyap_pre.append(float(lambda_pre))
        scan_lyap_post.append(float(lambda_post))
        scan_rows.append(
            {
                "g": float(g),
                "val_acc": float(val_acc),
                "val_loss": float(val_loss),
                "test_acc": float(test_acc),
                "test_loss": float(test_loss),
                "lambda_pre": float(lambda_pre),
                "lambda_post": float(lambda_post),
                "init_params": init_params,
            }
        )
        test_acc_label = f" | test_acc={test_acc:.4f}" if has_test_split else ""
        if lyapunov_driver is None:
            print(
                f"[SCAN] g={g:.3f} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f}{test_acc_label} | "
                f"train_sec={train_sec:.1f}",
                flush=True,
            )
        else:
            delta = lambda_post - lambda_pre
            print(
                f"[SCAN] g={g:.3f} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f}{test_acc_label} | "
                f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f}) | train_sec={train_sec:.1f}",
                flush=True,
            )

    selection = select_gain_scan_candidate(
        scan_rows,
        metric_key="val_acc",
        higher_is_better=True,
        tie_break_low_keys=("val_loss",),
    )
    selected = selection["selected"]
    best_g = float(selected["g"])
    best_params = selected["init_params"]
    best_stats = {
        "val_loss": float(selected["val_loss"]),
        "val_acc": float(selected["val_acc"]),
    }
    if has_test_split:
        best_stats.update(
            {
                "test_acc": float(selected["test_acc"]),
                "test_loss": float(selected["test_loss"]),
            }
        )
    if lyapunov_driver is not None:
        best_stats.update(
            {
                "lambda_pre": float(selected["lambda_pre"]),
                "lambda_post": float(selected["lambda_post"]),
            }
        )
        selection_label = "near-critical" if selection["selection_mode"] == "critical_top_k" else "metric-best"
        test_acc_label = f" | test_acc={best_stats['test_acc']:.4f}" if has_test_split else ""
        print(
            f"[SCAN] selected {selection_label} candidate | g={best_g:.3f} | "
            f"val_acc={best_stats['val_acc']:.4f} | val_loss={best_stats['val_loss']:.4f}{test_acc_label} | "
            f"lambda_pre={best_stats['lambda_pre']:.4f} | topk={len(selection['top_rows'])} | "
            f"critical={len(selection['critical_rows'])} | band={selection['critical_band']:.4f}",
            flush=True,
        )

    if plot_dir is not None and plot_tag is not None and scan_g:
        plot_scan_results(
            task_label or "Scan",
            scan_g,
            scan_metric,
            "Val Accuracy",
            scan_lyap_pre,
            scan_lyap_post,
            plot_dir,
            plot_tag,
            plot_show,
            best_g=best_g,
            higher_is_better=True,
            aux_values=scan_loss,
            aux_label="Val Loss",
        )

    return best_g, best_params, best_stats


def scan_gains_regression(
    gains: np.ndarray,
    build_model: callable,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    batch_size: int,
    scan_epochs: int,
    seed: int,
    lyapunov_driver: np.ndarray | None = None,
    use_surrogates: bool = False,
    step_weights: np.ndarray | None = None,
    eval_mode: str | None = None,
    eval_warmup: int = 1,
    plot_dir: Path | None = None,
    plot_tag: str | None = None,
    task_label: str | None = None,
    plot_show: bool = False,
) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
    scan_g: List[float] = []
    scan_metric: List[float] = []
    scan_lyap_pre: List[float] = []
    scan_lyap_post: List[float] = []
    scan_rows: List[Dict[str, Any]] = []
    eval_mode = str(eval_mode or "teacher").lower()
    if eval_mode in {"autoregressive", "ar"}:
        eval_mode = "rollout"
    use_rollout = eval_mode == "rollout"
    time_steps = int(val_inputs.shape[2])
    eval_warmup = max(1, min(int(eval_warmup), time_steps))
    val_label = "val_mse_rollout" if use_rollout else "val_mse"
    metric_label = "Val MSE (rollout)" if use_rollout else "Val MSE"

    num_gains = int(np.asarray(gains).size)
    batches_per_epoch = math.ceil(int(train_inputs.shape[0]) / batch_size)
    print(
        f"[SCAN] start | gains={num_gains} | scan_epochs={int(scan_epochs)} | "
        f"train={int(train_inputs.shape[0])} | batches/epoch={batches_per_epoch} | time_steps={time_steps} | mode={eval_mode}",
        flush=True,
    )

    for gain_idx, g in enumerate(gains, start=1):
        prefix = f"[SCAN {gain_idx}/{num_gains} g={float(g):.3f}]"
        print(f"{prefix} init", flush=True)
        model = build_model()
        model.initialize_weights_with_gain(float(g), seed=seed)
        init_params = extract_params(model)
        lambda_pre = float("nan")
        if lyapunov_driver is not None:
            print(f"{prefix} lyap=pre", flush=True)
            lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        train_start = time.perf_counter()
        train_batches(
            model,
            train_inputs,
            train_targets,
            batch_size,
            scan_epochs,
            seed + 1,
            use_surrogates=use_surrogates,
            step_weights=step_weights,
            progress=True,
            progress_prefix=prefix,
        )
        train_sec = time.perf_counter() - train_start
        if use_rollout:
            val_loss = evaluate_regression_mse_rollout(
                model,
                val_inputs,
                val_targets,
                batch_size,
                warmup_steps=eval_warmup,
                step_weights=step_weights,
            )
        else:
            val_loss = evaluate_regression_mse(
                model,
                val_inputs,
                val_targets,
                batch_size,
                step_weights=step_weights,
            )
        lambda_post = float("nan")
        if lyapunov_driver is not None:
            print(f"{prefix} lyap=post", flush=True)
            lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        scan_g.append(float(g))
        scan_metric.append(float(val_loss))
        scan_lyap_pre.append(float(lambda_pre))
        scan_lyap_post.append(float(lambda_post))
        scan_rows.append(
            {
                "g": float(g),
                "val_loss": float(val_loss),
                "lambda_pre": float(lambda_pre),
                "lambda_post": float(lambda_post),
                "init_params": init_params,
            }
        )
        if lyapunov_driver is None:
            print(f"[SCAN] g={g:.3f} | {val_label}={val_loss:.6f} | train_sec={train_sec:.1f}", flush=True)
        else:
            delta = lambda_post - lambda_pre
            print(
                f"[SCAN] g={g:.3f} | {val_label}={val_loss:.6f} | "
                f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f}) | train_sec={train_sec:.1f}",
                flush=True,
            )

    selection = select_gain_scan_candidate(
        scan_rows,
        metric_key="val_loss",
        higher_is_better=False,
    )
    selected = selection["selected"]
    best_g = float(selected["g"])
    best_params = selected["init_params"]
    best_stats = {"val_loss": float(selected["val_loss"])}
    if lyapunov_driver is not None:
        best_stats.update(
            {
                "lambda_pre": float(selected["lambda_pre"]),
                "lambda_post": float(selected["lambda_post"]),
            }
        )
        selection_label = "near-critical" if selection["selection_mode"] == "critical_top_k" else "metric-best"
        print(
            f"[SCAN] selected {selection_label} candidate | g={best_g:.3f} | "
            f"{val_label}={best_stats['val_loss']:.6f} | lambda_pre={best_stats['lambda_pre']:.4f} | "
            f"topk={len(selection['top_rows'])} | critical={len(selection['critical_rows'])} | "
            f"band={selection['critical_band']:.4f}",
            flush=True,
        )

    if plot_dir is not None and plot_tag is not None and scan_g:
        plot_scan_results(
            task_label or "Scan",
            scan_g,
            scan_metric,
            metric_label,
            scan_lyap_pre,
            scan_lyap_post,
            plot_dir,
            plot_tag,
            plot_show,
            best_g=best_g,
            higher_is_better=False,
        )

    return best_g, best_params, best_stats


def scan_gains_lm(
    gains: np.ndarray,
    build_model: callable,
    train_data: np.ndarray,
    val_data: np.ndarray,
    vocab_size: int,
    block_size: int,
    batch_size: int,
    steps_per_epoch: int,
    val_steps: int,
    scan_epochs: int,
    seed: int,
    lyapunov_driver: np.ndarray | None = None,
    use_surrogates: bool = False,
    plot_dir: Path | None = None,
    plot_tag: str | None = None,
    task_label: str | None = None,
    plot_show: bool = False,
) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
    scan_g: List[float] = []
    scan_metric: List[float] = []
    scan_lyap_pre: List[float] = []
    scan_lyap_post: List[float] = []
    scan_rows: List[Dict[str, Any]] = []

    for g in gains:
        model = build_model()
        model.initialize_weights_with_gain(float(g), seed=seed)
        init_params = extract_params(model)
        lambda_pre = float("nan")
        if lyapunov_driver is not None:
            lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        for epoch in range(scan_epochs):
            train_epoch_lm(
                model,
                train_data,
                vocab_size,
                block_size,
                batch_size,
                steps_per_epoch,
                seed + epoch + 1,
                epoch,
                use_surrogates=use_surrogates,
            )
        val_loss = evaluate_language_model(model, val_data, vocab_size, block_size, batch_size, val_steps)
        lambda_post = float("nan")
        if lyapunov_driver is not None:
            lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        scan_g.append(float(g))
        scan_metric.append(float(val_loss))
        scan_lyap_pre.append(float(lambda_pre))
        scan_lyap_post.append(float(lambda_post))
        scan_rows.append(
            {
                "g": float(g),
                "val_loss": float(val_loss),
                "lambda_pre": float(lambda_pre),
                "lambda_post": float(lambda_post),
                "init_params": init_params,
            }
        )
        if lyapunov_driver is None:
            print(f"[SCAN] g={g:.3f} | val_loss={val_loss:.4f}")
        else:
            delta = lambda_post - lambda_pre
            print(
                f"[SCAN] g={g:.3f} | val_loss={val_loss:.4f} | "
                f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f})"
            )

    selection = select_gain_scan_candidate(
        scan_rows,
        metric_key="val_loss",
        higher_is_better=False,
    )
    selected = selection["selected"]
    best_g = float(selected["g"])
    best_params = selected["init_params"]
    best_stats = {"val_loss": float(selected["val_loss"])}
    if lyapunov_driver is not None:
        best_stats.update(
            {
                "lambda_pre": float(selected["lambda_pre"]),
                "lambda_post": float(selected["lambda_post"]),
            }
        )
        selection_label = "near-critical" if selection["selection_mode"] == "critical_top_k" else "metric-best"
        print(
            f"[SCAN] selected {selection_label} candidate | g={best_g:.3f} | "
            f"val_loss={best_stats['val_loss']:.4f} | lambda_pre={best_stats['lambda_pre']:.4f} | "
            f"topk={len(selection['top_rows'])} | critical={len(selection['critical_rows'])} | "
            f"band={selection['critical_band']:.4f}"
        )

    if plot_dir is not None and plot_tag is not None and scan_g:
        plot_scan_results(
            task_label or "Scan",
            scan_g,
            scan_metric,
            "Val Loss",
            scan_lyap_pre,
            scan_lyap_post,
            plot_dir,
            plot_tag,
            plot_show,
            best_g=best_g,
            higher_is_better=False,
        )

    return best_g, best_params, best_stats


def run_classification_task(task_data: Dict[str, Any], args: argparse.Namespace, gains: np.ndarray) -> None:
    """Run the full classification pipeline: split data, scan gains, then train baselines."""
    set_global_seed(int(getattr(args, "seed", 0)))
    runtime_opt = configure_runtime_backend(args)
    cola_lambda_window = max(2, int(getattr(args, "cola_lambda_window", 50)))
    cola_alpha_rho = float(getattr(args, "cola_alpha_rho", 0.995))
    gain_refine_steps = max(0, int(getattr(args, "gain_refine_steps", 0)))
    # Step 1: prepare data, time weights, and output directories.
    train_inputs_np = task_data["train_inputs"]
    train_targets_np = task_data["train_targets"]
    train_labels_np = task_data["train_labels"]
    test_inputs_np = task_data["test_inputs"]
    test_targets_np = task_data["test_targets"]
    test_labels_np = task_data["test_labels"]
    task_label = task_data.get("task_name", getattr(args, "task", "Sequence Task"))
    plot_enabled = getattr(args, "plot", True)
    summary_output_enabled = plot_enabled or next4_export_requested(args)
    plot_dir = None
    plot_tag = None
    if summary_output_enabled:
        plot_dir, plot_tag = resolve_plot_context(args, task_label)
    scan_plot_dir = plot_dir if plot_enabled else None
    scan_plot_tag = plot_tag if plot_enabled else None
    # `step_labels=fptt` enables surrogate targets and alternative time weighting.
    step_label_mode = str(getattr(args, "step_labels", "final")).lower()
    use_surrogates = step_label_mode == "fptt"
    cola_impl = str(getattr(args, "cola_impl", None) or os.environ.get("COLA_IMPL", "autodiff")).strip().lower()
    if cola_impl not in {"manual", "autodiff"}:
        raise ValueError(f"Unsupported cola_impl={cola_impl!r}.")
    recurrent_cell = str(getattr(args, "recurrent_cell", "tanh")).strip().lower()
    if recurrent_cell not in {"tanh", "lstm"}:
        raise ValueError(f"Unsupported recurrent_cell={recurrent_cell!r}.")
    time_weighting = task_data.get("time_weighting", getattr(args, "time_weighting", None))
    step_weights = build_time_weights(train_inputs_np.shape[2], time_weighting)
    device = DEFAULT_DEVICE
    train_inputs = to_tensor(train_inputs_np, device=device, dtype=torch.float32)
    train_targets = to_tensor(train_targets_np, device=device, dtype=torch.float32)
    train_labels = to_tensor(train_labels_np, device=device, dtype=torch.long)
    train_groups_np = task_data.get("train_groups")
    train_groups = (
        to_tensor(train_groups_np, device=device, dtype=torch.long) if train_groups_np is not None else None
    )
    test_inputs = to_tensor(test_inputs_np, device=device, dtype=torch.float32)
    test_targets = to_tensor(test_targets_np, device=device, dtype=torch.float32)
    test_labels = to_tensor(test_labels_np, device=device, dtype=torch.long)
    step_weights_t = to_tensor(step_weights, device=device, dtype=torch.float32) if step_weights is not None else None
    time_steps = int(train_inputs_np.shape[2])
    tbptt_short = max(1, int(getattr(args, "tbptt_short", 1)))
    tbptt_long_default = max(2, min(10, time_steps))
    tbptt_long_value = getattr(args, "tbptt_long", None)
    tbptt_long = tbptt_long_default if tbptt_long_value is None else int(tbptt_long_value)
    requested_methods = requested_method_filter()
    if recurrent_cell == "lstm" and use_surrogates:
        print("[WARN] LSTM path does not support COLA-FPTT surrogates; using plain COLA.")
        use_surrogates = False
    if cola_impl == "autodiff" and use_surrogates:
        print("[WARN] Autodiff COLA path uses direct per-step objectives only; disabling FPTT soft labels.")
        use_surrogates = False

    rng = np.random.default_rng(args.seed)
    if train_groups is None:
        tr_inputs, tr_targets, tr_labels, val_inputs, val_targets, val_labels = split_train_val(
            train_inputs, train_targets, train_labels, 0.1, rng
        )
    else:
        tr_inputs, tr_targets, tr_labels, val_inputs, val_targets, val_labels = split_train_val_grouped(
            train_inputs, train_targets, train_labels, train_groups, 0.1, rng
        )
    train_inputs_fit = tr_inputs
    train_targets_fit = tr_targets
    train_labels_fit = tr_labels
    batches_per_epoch = math.ceil(int(train_inputs_fit.shape[0]) / args.batch_size)
    print(
        f"[DATA] train={int(train_inputs_fit.shape[0])} | val={int(val_inputs.shape[0])} | "
        f"test={int(test_inputs.shape[0])} | input_size={int(task_data['input_size'])} | "
        f"time_steps={time_steps} | device={device}",
        flush=True,
    )

    run_mode = resolve_run_mode(args)
    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_type": "classification",
        "task_name": task_label,
        "run_mode": run_mode,
        "seed": int(getattr(args, "seed", 0)),
        "epochs": int(getattr(args, "epochs", 0)),
        "scan_epochs": int(getattr(args, "scan_epochs", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "hidden": int(getattr(args, "hidden", 0)),
        "lr": float(getattr(args, "lr", 0.0)),
        "time_weighting": time_weighting,
        "step_labels": step_label_mode,
        "cola_impl": cola_impl,
        "use_surrogates": bool(use_surrogates),
        "tbptt_short": int(tbptt_short),
        "tbptt_long": int(tbptt_long),
        "recurrent_cell": recurrent_cell,
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
        "input_size": int(task_data["input_size"]),
        "output_size": int(task_data["output_size"]),
        "time_steps": int(time_steps),
        "train_size": int(train_inputs.shape[0]),
        "val_size": int(val_inputs.shape[0]),
        "test_size": int(test_inputs.shape[0]),
        "device": str(device),
        "runtime_opt": runtime_opt,
        "args": dict(vars(args)),
        "argv": list(sys.argv),
        "eprop_feedback": EPROP_FEEDBACK,
        "eprop_seed": int(EPROP_SEED),
        "fptt_parts": int(FPTT_PARTS),
        "fptt_lambda": float(FPTT_LAMBDA),
        "fptt_oracle_momentum": float(FPTT_ORACLE_MOMENTUM),
        "uoro_epsilon_perturbation": float(UORO_EPSILON_PERTURBATION),
        "uoro_epsilon_stability": float(UORO_EPSILON_STABILITY),
        "snap_level": int(SNAP_LEVEL),
        "requested_methods": sorted(requested_methods) if requested_methods is not None else None,
    }
    env_info = collect_environment_info()
    tb_dir = resolve_wandb_dir(args, plot_dir=plot_dir, plot_tag=plot_tag)
    tb_logger = TensorBoardLogger.from_args(
        tb_dir,
        args=args,
        config=run_config,
        env_info=env_info,
        default_name=plot_tag,
        default_group=_slugify(task_label),
        default_job_type="classification",
        default_tags=[
            "classification",
            _slugify(getattr(args, "task", task_label)),
            _slugify(recurrent_cell),
            _slugify(cola_impl),
        ],
    )
    if tb_logger.enabled and tb_dir is not None:
        print(f"[wandb] Logging Weights & Biases run to {tb_dir}", flush=True)
        tb_logger.add_json("run_config", run_config, step=0)
        tb_logger.add_json("environment", env_info, step=0)
    elif tb_logger.error is not None:
        print(f"[wandb] disabled: {tb_logger.error}", flush=True)

    def build_local() -> Any:
        if cola_impl == "autodiff":
            model_cls = TorchAutoDiffCOLALSTM if recurrent_cell == "lstm" else TorchAutoDiffCOLARNN
        else:
            model_cls = TorchCOLALSTM if recurrent_cell == "lstm" else TorchCOLARNN
        local_kwargs = {
            "eta": args.lr,
            "lambda_window": cola_lambda_window,
            "alpha_rho": cola_alpha_rho,
            "loss_mode": "ce",
            "seed": args.seed,
            "device": device,
            "runtime_opt": runtime_opt,
        }
        if recurrent_cell == "lstm" and cola_impl == "manual":
            local_kwargs["cola_variant"] = str(getattr(args, "lstm_cola_variant", "gate_local")).strip().lower()
        return model_cls(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            **local_kwargs,
        )

    # Step 2: choose the COLA initialization. Unit mode uses the direct
    # two-point Lyapunov estimator by default; sweep mode keeps the legacy
    # short training scan over the task-specific gain grid.
    lyapunov_driver = build_lyapunov_driver(val_inputs)
    fixed_gain_value = getattr(args, "gain", None)
    gain_init_mode = resolve_gain_init_mode(args)
    gain_target_lyap = float(getattr(args, "gain_target_lyap", 0.0))
    gain_min = None
    gain_max = None
    gain_selection_meta: Dict[str, Any] = {}
    if fixed_gain_value is not None:
        best_g = float(fixed_gain_value)
        model = build_local()
        model.initialize_weights_with_gain(best_g, seed=args.seed)
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        stats = {
            "val_acc": float("nan"),
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": "fixed",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(lambda_pre),
        }
        print(f"Fixed g={best_g:.3f} | lyap(pre:{lambda_pre:.4f})")
    elif gain_init_mode in {"unit_lyap", "two_point_logfit", "lyap_scan"}:
        model = build_local()
        if gain_init_mode == "lyap_scan":
            estimate = estimate_gain_from_lyapunov_scan(
                model,
                np.asarray(gains).ravel().tolist(),
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                seed=args.seed,
            )
        else:
            estimate_fn = (
                estimate_rnn_gain_from_two_point_logfit
                if gain_init_mode == "two_point_logfit"
                else estimate_rnn_gain_from_unit_lyapunov
            )
            estimate = estimate_fn(
                model,
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                gain_min=gain_min,
                gain_max=gain_max,
                refine_steps=gain_refine_steps,
            )
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        best_g = float(estimate["estimated_gain"])
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        stats = {
            "val_acc": float("nan"),
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": gain_init_mode,
            **{key: float(value) for key, value in estimate.items()},
            "selected_gain": float(best_g),
            "lambda_pre": float(lambda_pre),
        }
        if gain_init_mode == "lyap_scan":
            print(
                f"Lyapunov-scan g={best_g:.3f} | lambda_scan={estimate['lambda_pre']:.4f} | "
                f"critical_bracket=({estimate['critical_low_gain']:.3f}, {estimate['critical_high_gain']:.3f}) | "
                f"lyap(pre:{lambda_pre:.4f})"
            )
        else:
            print(
                f"Estimated g={best_g:.3f} | unit_op_norm={estimate['normalized_operator_norm']:.4f} | "
                f"lambda_unit={estimate['lambda_unit']:.4f} | lyap(pre:{lambda_pre:.4f})"
            )
    else:
        if gain_init_mode != "scan":
            raise ValueError(f"Unknown gain_init mode: {gain_init_mode}")
        best_g, init_params, stats = scan_gains_classification(
            gains,
            build_local,
            tr_inputs,
            tr_targets,
            tr_labels,
            val_inputs,
            val_targets,
            val_labels,
            args.batch_size,
            args.scan_epochs,
            args.seed,
            lyapunov_driver=lyapunov_driver,
            use_surrogates=use_surrogates,
            step_weights=step_weights_t,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            task_label=task_label,
            plot_show=False,
            test_inputs=test_inputs,
            test_targets=test_targets,
            test_labels=test_labels,
        )
        summary = f"Best g={best_g:.3f} | val_acc={stats['val_acc']:.4f} | val_loss={stats['val_loss']:.4f}"
        if "test_acc" in stats:
            summary += f" | test_acc={stats['test_acc']:.4f}"
        if "lambda_pre" in stats and "lambda_post" in stats:
            delta = stats["lambda_post"] - stats["lambda_pre"]
            summary += f" | lyap(pre:{stats['lambda_pre']:.4f}, post:{stats['lambda_post']:.4f}, d:{delta:.4f})"
        print(summary)
        gain_selection_meta = {
            "mode": "scan",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(stats.get("lambda_pre", float("nan"))),
            "lambda_post": float(stats.get("lambda_post", float("nan"))),
            "val_acc": float(stats.get("val_acc", float("nan"))),
            "val_loss": float(stats.get("val_loss", float("nan"))),
            "test_acc": float(stats.get("test_acc", float("nan"))),
        }
    run_config["best_g"] = float(best_g)
    run_config["scan_best"] = {k: float(v) for k, v in stats.items()}
    run_config["gain_selection"] = gain_selection_meta

    local_name = "COLA (FPTT)" if use_surrogates else "COLA"
    # Compare COLA against BPTT, E-Prop, FPTT, and TBPTT baselines.
    # Step 3: build the requested comparison models.
    skip_eprop = bool(getattr(args, "no_eprop", False))
    bptt_cls = TorchBPTTLSTM if recurrent_cell == "lstm" else BPTTRNN
    models: Dict[str, Any] = {local_name: build_local()}
    models["BPTT"] = bptt_cls(
        task_data["input_size"],
        args.hidden,
        task_data["output_size"],
        eta=args.lr,
        loss_mode="ce",
        time_normalization=False,
        seed=args.seed,
        device=device,
        runtime_opt=runtime_opt,
    )
    if recurrent_cell == "tanh":
        if not skip_eprop:
            models["E-Prop"] = StandardEPropRNN(
                task_data["input_size"],
                args.hidden,
                task_data["output_size"],
                eta=args.lr,
                feedback=EPROP_FEEDBACK,
                seed=EPROP_SEED,
                loss_mode="ce",
                device=device,
                runtime_opt=runtime_opt,
            )
        models["UORO"] = TorchUORORNN(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            loss_mode="ce",
            epsilon_perturbation=UORO_EPSILON_PERTURBATION,
            epsilon_stability=UORO_EPSILON_STABILITY,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["SnAp-1"] = TorchSnApRNN(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            loss_mode="ce",
            snap_level=SNAP_LEVEL,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["FPTT"] = StrictFPTTClassifier(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            parts=FPTT_PARTS,
            clip=5.0,
            lmbda=FPTT_LAMBDA,
            oracle_momentum=FPTT_ORACLE_MOMENTUM,
            label_mode="last",
            oracle_id=args.task,
            use_oracle=True,
            device=device,
            runtime_opt=runtime_opt,
        )
        if 0 < tbptt_short < time_steps:
            models[f"TBPTT-{tbptt_short}"] = BPTTRNN(
                task_data["input_size"],
                args.hidden,
                task_data["output_size"],
                eta=args.lr,
                loss_mode="ce",
                tbptt_steps=tbptt_short,
                time_normalization=False,
                seed=args.seed,
                device=device,
                runtime_opt=runtime_opt,
            )
        if tbptt_long != tbptt_short and 0 < tbptt_long < time_steps:
            models[f"TBPTT-{tbptt_long}"] = BPTTRNN(
                task_data["input_size"],
                args.hidden,
                task_data["output_size"],
                eta=args.lr,
                loss_mode="ce",
                tbptt_steps=tbptt_long,
                time_normalization=False,
                seed=args.seed,
                device=device,
                runtime_opt=runtime_opt,
            )
    if cola_only_requested(args):
        models = {local_name: models[local_name]}
    if requested_methods is not None:
        models = filter_models_by_request(models, requested_methods)
    export_ctx = _maybe_build_next4_context(args, run_config, "Test Accuracy", models.keys())
    if export_ctx is not None:
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_plot_dir": None if plot_dir is None else str(plot_dir),
                "legacy_plot_tag": plot_tag,
            },
        )

    print(f"[RUN] models={', '.join(models.keys())}", flush=True)

    prediction_cfg = task_data.get("prediction_plot") or {}
    prediction_bundle: Dict[str, Any] | None = None
    if plot_enabled and prediction_cfg:
        if test_inputs_np.shape[0] == 0:
            print("[PLOT] Skipping prediction plot: empty test set.")
        else:
            plot_type = str(prediction_cfg.get("type", "")).lower()
            if not plot_type and "frame_h" in prediction_cfg and "frame_w" in prediction_cfg:
                plot_type = "image"
            if plot_type not in {"image", "trajectory3d", "timeseries"}:
                print("[PLOT] Skipping prediction plot: unknown type.")
            else:
                sample_index = int(prediction_cfg.get("sample_index", 0))
                sample_index = max(0, min(sample_index, test_inputs_np.shape[0] - 1))
                prediction_bundle = {
                    "plot_type": plot_type,
                    "sample_input": test_inputs_np[sample_index],
                    "sample_target": test_targets_np[sample_index],
                    "predictions": {},
                    "model_names": prediction_cfg.get("models"),
                    "local_only": bool(prediction_cfg.get("local_only", False)),
                }
                pred_mode = str(prediction_cfg.get("mode", "teacher")).lower()
                pred_warmup = max(1, int(prediction_cfg.get("warmup_steps", 1)))
                if pred_mode in {"rollout", "autoregressive", "ar"}:
                    if task_data["input_size"] != task_data["output_size"]:
                        print(
                            "[PLOT] Autoregressive prediction requires input_size == output_size; "
                            "using teacher forcing."
                        )
                        pred_mode = "teacher"
                if pred_mode in {"rollout", "autoregressive", "ar"}:
                    mode_label = "Rollout"
                elif pred_mode in {"teacher", "teacher_forcing"}:
                    mode_label = "Teacher"
                else:
                    mode_label = pred_mode.replace("_", " ").title()
                prediction_bundle.update(
                    {
                        "prediction_mode": pred_mode,
                        "prediction_warmup": pred_warmup,
                        "show_input": bool(prediction_cfg.get("show_input", False)),
                        "mode_label": mode_label,
                    }
                )
                if plot_type == "image":
                    frame_h = int(prediction_cfg.get("frame_h", 0))
                    frame_w = int(prediction_cfg.get("frame_w", 0))
                    frame_channels = max(1, int(prediction_cfg.get("frame_channels", 1)))
                    frame_depth = frame_h * frame_w * frame_channels
                    if (
                        frame_h > 0
                        and frame_w > 0
                        and frame_depth > 0
                        and test_targets_np.shape[1] % frame_depth == 0
                    ):
                        time_indices = prediction_cfg.get("time_indices")
                        if time_indices is not None:
                            time_indices = [int(t) for t in time_indices]
                        frame_index = prediction_cfg.get("frame_index")
                        if frame_index is not None:
                            frame_index = int(frame_index)
                        prediction_bundle.update(
                            {
                                "frame_h": frame_h,
                                "frame_w": frame_w,
                                "frame_channels": frame_channels,
                                "time_indices": time_indices,
                                "frame_index": frame_index,
                            }
                        )
                    else:
                        prediction_bundle = None
                        print("[PLOT] Skipping prediction plot: frame size mismatch.")
                elif plot_type in {"trajectory3d", "timeseries"}:
                    dims = prediction_cfg.get("dims")
                    if dims is not None:
                        dims = [int(d) for d in dims]
                    prediction_bundle["dims"] = dims
    pred_mode = None
    pred_warmup = 1
    mode_label = None
    show_input = False
    if prediction_bundle is not None:
        pred_mode = str(prediction_bundle.get("prediction_mode", "teacher")).lower()
        pred_warmup = int(prediction_bundle.get("prediction_warmup", 1))
        mode_label = prediction_bundle.get("mode_label")
        show_input = bool(prediction_bundle.get("show_input", False))
    # Step 4: train, evaluate, and summarize each model.
    results: Dict[str, Dict[str, Any]] = {}
    log_every = max(1, args.epochs // 5)
    track_epoch_metrics = plot_enabled or export_ctx is not None or tb_logger.enabled

    for name, model in models.items():
        print(
            f"[{name}] start | epochs={int(args.epochs)} | batches/epoch={int(batches_per_epoch)} | time_steps={time_steps}",
            flush=True,
        )
        load_params(model, init_params)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        history: List[float] = []
        use_surrogates_local = use_surrogates and name == local_name
        complexity = estimate_model_complexity(model)
        update_stats = estimate_training_counts(model, time_steps, batches_per_epoch, args.epochs)
        profile_batch = min(int(args.batch_size), int(train_inputs_fit.shape[0]))
        update_profile = profile_update_cost(
            model,
            train_inputs_fit[:profile_batch],
            train_targets_fit[:profile_batch],
            use_surrogates=use_surrogates_local,
            step_weights=step_weights_t,
        )
        if update_profile:
            load_params(model, init_params)
            if hasattr(model, "reset_learning_state"):
                model.reset_learning_state()
            if hasattr(model, "reset_state_buffers"):
                model.reset_state_buffers()
        train_runtime_sec = 0.0
        eval_runtime_sec = 0.0
        best_epoch = 0
        best_val_metric = -float("inf")
        best_val_loss = float("inf")
        best_test_acc = -float("inf")
        best_test_epoch = 0
        best_params: Dict[str, np.ndarray] | None = None
        if export_ctx is not None or tb_logger.enabled:
            eval_start = time.perf_counter()
            initial_val_loss, initial_val_acc = evaluate_classifier_final_step(
                model, val_inputs, val_targets, val_labels, args.batch_size
            )
            initial_test_loss, initial_test_acc = evaluate_classifier_final_step(
                model, test_inputs, test_targets, test_labels, args.batch_size
            )
            eval_runtime_sec += time.perf_counter() - eval_start
            if export_ctx is not None:
                _append_next4_epoch_artifact(
                    export_ctx,
                    name,
                    model=model,
                    epoch=0,
                    total_epochs=int(args.epochs),
                    train_runtime_sec_cum=train_runtime_sec,
                    eval_runtime_sec_cum=eval_runtime_sec,
                    val_metric=float(initial_val_acc),
                    val_loss=float(initial_val_loss),
                    best_epoch=None,
                    best_val_metric=None,
                    lambda_epoch=float(lambda_pre),
                    note="pre_training",
                    extra={
                        "task_type": "classification",
                        "metric_label": "Test Accuracy",
                        "history_label": "Val Accuracy",
                        "test_metric": float(initial_test_acc),
                        "test_loss": float(initial_test_loss),
                    },
                )
            if tb_logger.enabled:
                tb_logger.add_scalars(
                    _slugify(name),
                    {
                        "val_acc": float(initial_val_acc),
                        "val_loss": float(initial_val_loss),
                        "test_acc": float(initial_test_acc),
                        "test_loss": float(initial_test_loss),
                        "lyap": float(lambda_pre),
                    },
                    0,
                )
                tb_logger.add_json(f"{_slugify(name)}/hparams", extract_model_hparams(model), step=0)
        if track_epoch_metrics:
            for epoch in range(args.epochs):
                train_start = time.perf_counter()
                train_stats = train_batches(
                    model,
                    train_inputs_fit,
                    train_targets_fit,
                    args.batch_size,
                    1,
                    args.seed + 10 + epoch,
                    use_surrogates=use_surrogates_local,
                    step_weights=step_weights_t,
                    epoch_offset=epoch,
                )
                train_runtime_sec += time.perf_counter() - train_start
                eval_start = time.perf_counter()
                val_loss, val_acc = evaluate_classifier_final_step(
                    model, val_inputs, val_targets, val_labels, args.batch_size
                )
                eval_runtime_sec += time.perf_counter() - eval_start
                history.append(float(val_acc))
                if val_acc > best_val_metric:
                    best_val_metric = float(val_acc)
                    best_val_loss = float(val_loss)
                    best_epoch = epoch + 1
                    best_params = extract_params(model)
                test_loss_epoch = None
                test_acc_epoch = None
                if (epoch + 1) % log_every == 0 or (epoch + 1) == args.epochs:
                    test_eval_start = time.perf_counter()
                    test_loss_epoch, test_acc_epoch = evaluate_classifier_final_step(
                        model,
                        test_inputs,
                        test_targets,
                        test_labels,
                        args.batch_size,
                    )
                    eval_runtime_sec += time.perf_counter() - test_eval_start
                    if float(test_acc_epoch) > best_test_acc:
                        best_test_acc = float(test_acc_epoch)
                        best_test_epoch = epoch + 1
                    print(
                        f"[{name}] epoch={epoch+1:02d} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f} | "
                        f"test_acc={test_acc_epoch:.4f} | best_test_acc={best_test_acc:.4f}"
                    )
                if tb_logger.enabled:
                    tb_scalars: Dict[str, Any] = {
                        "val_acc": float(val_acc),
                        "val_loss": float(val_loss),
                        "best_val_acc": float(best_val_metric) if best_epoch > 0 else None,
                        "train_runtime_sec_cum": float(train_runtime_sec),
                        "eval_runtime_sec_cum": float(eval_runtime_sec),
                    }
                    if test_acc_epoch is not None:
                        tb_scalars["test_acc"] = float(test_acc_epoch)
                    if test_loss_epoch is not None:
                        tb_scalars["test_loss"] = float(test_loss_epoch)
                    if isinstance(train_stats, dict):
                        for key, value in train_stats.items():
                            tb_scalars[f"train_{key}"] = float(value)
                    tb_logger.add_scalars(_slugify(name), tb_scalars, epoch + 1)
                if export_ctx is not None:
                    lambda_epoch = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
                    _append_next4_epoch_artifact(
                        export_ctx,
                        name,
                        model=model,
                        epoch=epoch + 1,
                        total_epochs=int(args.epochs),
                        train_runtime_sec_cum=train_runtime_sec,
                        eval_runtime_sec_cum=eval_runtime_sec,
                        val_metric=float(val_acc),
                        val_loss=float(val_loss),
                        best_epoch=(best_epoch if best_epoch > 0 else None),
                        best_val_metric=(best_val_metric if best_epoch > 0 else None),
                        lambda_epoch=float(lambda_epoch),
                        note=f"epoch_{epoch + 1:04d}",
                        extra={
                            "task_type": "classification",
                            "metric_label": "Test Accuracy",
                            "history_label": "Val Accuracy",
                            "test_metric": None if test_acc_epoch is None else float(test_acc_epoch),
                            "test_loss": None if test_loss_epoch is None else float(test_loss_epoch),
                        },
                    )
        else:
            train_start = time.perf_counter()
            train_batches(
                model,
                train_inputs_fit,
                train_targets_fit,
                args.batch_size,
                args.epochs,
                args.seed + 10,
                use_surrogates=use_surrogates_local,
                step_weights=step_weights_t,
                epoch_offset=0,
            )
            train_runtime_sec = time.perf_counter() - train_start
        if best_params is not None:
            load_params(model, best_params)
        eval_start = time.perf_counter()
        final_test_loss, final_test_acc = evaluate_classifier_final_step(
            model, test_inputs, test_targets, test_labels, args.batch_size
        )
        eval_runtime_sec += time.perf_counter() - eval_start
        if best_epoch == 0:
            best_epoch = int(args.epochs)
            best_val_metric = float("nan")
            best_val_loss = float("nan")
        if best_test_epoch == 0:
            best_test_acc = float(final_test_acc)
            best_test_epoch = int(best_epoch)
        runtime_sec = train_runtime_sec + eval_runtime_sec
        updates_total = update_stats["updates_total"]
        steps_total = update_stats["steps_total"]
        runtime_per_update_sec = (
            train_runtime_sec / updates_total if updates_total > 0 else float("nan")
        )
        runtime_per_step_sec = (
            train_runtime_sec / steps_total if steps_total > 0 else float("nan")
        )
        lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        delta = lambda_post - lambda_pre
        print(
            f"[{name}] test_acc={final_test_acc:.4f} | test_loss={final_test_loss:.4f} | "
            f"best_val_acc={best_val_metric:.4f} (epoch={best_epoch:02d}) | "
            f"best_test_acc={best_test_acc:.4f} (epoch={best_test_epoch:02d}) | "
            f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f})"
        )
        results[name] = {
            "metric": float(final_test_acc),
            "val_metric": float(best_val_metric),
            "val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "best_test_acc": float(best_test_acc),
            "best_test_epoch": int(best_test_epoch),
            "lyap_pre": float(lambda_pre),
            "lyap_post": float(lambda_post),
            "history": history,
            "complexity_params": float(complexity["params"]),
            "complexity_state": float(complexity["state"]),
            "complexity_total": float(complexity["total"]),
            "runtime_sec": float(runtime_sec),
            "train_runtime_sec": float(train_runtime_sec),
            "eval_runtime_sec": float(eval_runtime_sec),
            "runtime_per_update_sec": float(runtime_per_update_sec),
            "runtime_per_step_sec": float(runtime_per_step_sec),
            "batches_per_epoch": int(update_stats["batches_per_epoch"]),
            "time_steps": int(update_stats["time_steps"]),
            "update_factor": int(update_stats["update_factor"]),
            "updates_per_epoch": int(update_stats["updates_per_epoch"]),
            "updates_total": int(update_stats["updates_total"]),
            "steps_total": int(update_stats["steps_total"]),
            "hparams": extract_model_hparams(model),
        }
        if update_profile:
            results[name].update(update_profile)
        if tb_logger.enabled:
            tb_logger.add_scalars(
                _slugify(name),
                {
                    "final_test_acc": float(final_test_acc),
                    "final_test_loss": float(final_test_loss),
                    "best_test_acc": float(best_test_acc),
                    "lyap_pre": float(lambda_pre),
                    "lyap_post": float(lambda_post),
                    "runtime_sec": float(runtime_sec),
                    "runtime_per_update_sec": float(runtime_per_update_sec),
                    "runtime_per_step_sec": float(runtime_per_step_sec),
                },
                int(args.epochs),
            )
        if export_ctx is not None:
            export_ctx.write_final_summary(
                name,
                _build_next4_final_summary(
                    method_name=name,
                    metric_label="Test Accuracy",
                    result=results[name],
                    run_config=run_config,
                    env_info=env_info,
                    extra={
                        "history_label": "Val Accuracy",
                        "prediction_mode": pred_mode,
                        "prediction_warmup": pred_warmup,
                        "prediction_mode_label": mode_label,
                        "prediction_show_input": show_input,
                    },
                ),
            )

    if summary_output_enabled and plot_dir is not None and plot_tag is not None:
        save_results_summary(
            task_label,
            "Test Accuracy",
            results,
            plot_dir,
            plot_tag,
            run_config=run_config,
            env_info=env_info,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_summary_csv": str(plot_dir / f"{plot_tag}_summary.csv"),
                "legacy_summary_json": str(plot_dir / f"{plot_tag}_summary.json"),
            },
        )
    if plot_enabled and plot_dir is not None and plot_tag is not None:
        plot_comparison_results(
            task_label,
            results,
            metric_label="Test Accuracy",
            history_label="Val Accuracy",
            higher_is_better=True,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            show=False,
        )
        plot_cost_profile(
            task_label,
            results,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            show=False,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_metric_plot": build_plot_path(plot_dir, plot_tag, "metric"),
                "legacy_lyapunov_plot": build_plot_path(plot_dir, plot_tag, "lyapunov"),
                "legacy_history_plot": build_plot_path(plot_dir, plot_tag, "history"),
                "legacy_complexity_plot": build_plot_path(plot_dir, plot_tag, "complexity"),
                "legacy_runtime_plot": build_plot_path(plot_dir, plot_tag, "runtime"),
                "legacy_runtime_per_update_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_update"),
                "legacy_runtime_per_step_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_step"),
            },
        )
    tb_logger.flush()
    tb_logger.close()


def run_regression_task(task_data: Dict[str, Any], args: argparse.Namespace, gains: np.ndarray) -> None:
    set_global_seed(int(getattr(args, "seed", 0)))
    runtime_opt = configure_runtime_backend(args)
    cola_lambda_window = max(2, int(getattr(args, "cola_lambda_window", 50)))
    cola_alpha_rho = float(getattr(args, "cola_alpha_rho", 0.995))
    cola_impl = str(getattr(args, "cola_impl", None) or os.environ.get("COLA_IMPL", "autodiff")).strip().lower()
    if cola_impl not in {"manual", "autodiff"}:
        raise ValueError(f"Unsupported cola_impl={cola_impl!r}.")
    recurrent_cell = str(getattr(args, "recurrent_cell", "tanh")).strip().lower()
    if recurrent_cell not in {"tanh", "lstm"}:
        raise ValueError(f"Unsupported recurrent_cell={recurrent_cell!r}.")
    # Regression tasks support both teacher-forcing and rollout evaluation.
    # Step 1: prepare data, weights, evaluation settings, and plotting outputs.
    train_inputs_np = task_data["train_inputs"]
    train_targets_np = task_data["train_targets"]
    test_inputs_np = task_data["test_inputs"]
    test_targets_np = task_data["test_targets"]
    task_label = task_data.get("task_name", getattr(args, "task", "Sequence Task"))
    plot_enabled = getattr(args, "plot", True)
    summary_output_enabled = plot_enabled or next4_export_requested(args)
    plot_dir = None
    plot_tag = None
    if summary_output_enabled:
        plot_dir, plot_tag = resolve_plot_context(args, task_label)
    scan_plot_dir = plot_dir if plot_enabled else None
    scan_plot_tag = plot_tag if plot_enabled else None
    time_weighting = getattr(args, "time_weighting", None)
    if time_weighting is None:
        time_weighting = task_data.get("time_weighting")
    step_weights = build_time_weights(train_inputs_np.shape[2], time_weighting)
    device = DEFAULT_DEVICE
    train_inputs = to_tensor(train_inputs_np, device=device, dtype=torch.float32)
    train_targets = to_tensor(train_targets_np, device=device, dtype=torch.float32)
    test_inputs = to_tensor(test_inputs_np, device=device, dtype=torch.float32)
    test_targets = to_tensor(test_targets_np, device=device, dtype=torch.float32)
    step_weights_t = to_tensor(step_weights, device=device, dtype=torch.float32) if step_weights is not None else None
    time_steps = int(train_inputs_np.shape[2])
    tbptt_short = max(1, int(getattr(args, "tbptt_short", 1)))
    tbptt_long_default = max(2, min(10, time_steps))
    tbptt_long_value = getattr(args, "tbptt_long", None)
    tbptt_long = tbptt_long_default if tbptt_long_value is None else int(tbptt_long_value)
    requested_methods = requested_method_filter()

    prediction_cfg = task_data.get("prediction_plot") or {}
    eval_cfg = task_data.get("evaluation") or {}
    eval_mode = getattr(args, "eval_mode", None)
    # Regression evaluation can use either teacher forcing or autoregressive rollout.
    if eval_mode is None:
        eval_mode = eval_cfg.get("mode")
    if eval_mode is None:
        eval_mode = prediction_cfg.get("mode")
    if eval_mode is None:
        eval_mode = getattr(args, "pred_mode", None)
    if eval_mode is None:
        eval_mode = "teacher"
    eval_mode = str(eval_mode).lower()
    if eval_mode in {"autoregressive", "ar"}:
        eval_mode = "rollout"
    if eval_mode not in {"teacher", "rollout"}:
        print(f"[EVAL] Unknown eval mode '{eval_mode}', using teacher forcing.")
        eval_mode = "teacher"

    eval_warmup = getattr(args, "eval_warmup", None)
    if eval_warmup is None:
        eval_warmup = eval_cfg.get("warmup_steps")
    if eval_warmup is None:
        eval_warmup = prediction_cfg.get("warmup_steps")
    if eval_warmup is None:
        eval_warmup = getattr(args, "pred_warmup", None)
    if eval_warmup is None:
        eval_warmup = 1
    eval_warmup = max(1, min(int(eval_warmup), time_steps))

    if eval_mode == "rollout" and task_data["input_size"] != task_data["output_size"]:
        print("[EVAL] Autoregressive eval requires input_size == output_size; using teacher forcing.")
        eval_mode = "teacher"

    eval_label = "Rollout" if eval_mode == "rollout" else "Teacher"
    metric_label = f"Test MSE ({eval_label})"
    history_label = f"Val MSE ({eval_label})"
    val_label = "val_mse_rollout" if eval_mode == "rollout" else "val_mse"

    rng = np.random.default_rng(args.seed)
    dummy_labels = torch.zeros((train_inputs.shape[0],), dtype=torch.long, device=device)
    tr_inputs, tr_targets, _, val_inputs, val_targets, _ = split_train_val(
        train_inputs, train_targets, dummy_labels, 0.1, rng
    )
    train_inputs_fit = tr_inputs
    train_targets_fit = tr_targets
    batches_per_epoch = math.ceil(int(train_inputs_fit.shape[0]) / args.batch_size)

    run_mode = resolve_run_mode(args)
    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_type": "regression",
        "task_name": task_label,
        "run_mode": run_mode,
        "seed": int(getattr(args, "seed", 0)),
        "epochs": int(getattr(args, "epochs", 0)),
        "scan_epochs": int(getattr(args, "scan_epochs", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "hidden": int(getattr(args, "hidden", 0)),
        "lr": float(getattr(args, "lr", 0.0)),
        "cola_impl": cola_impl,
        "time_weighting": time_weighting,
        "eval_mode": str(eval_mode),
        "eval_warmup": int(eval_warmup),
        "tbptt_short": int(tbptt_short),
        "tbptt_long": int(tbptt_long),
        "recurrent_cell": recurrent_cell,
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
        "input_size": int(task_data["input_size"]),
        "output_size": int(task_data["output_size"]),
        "time_steps": int(time_steps),
        "train_size": int(train_inputs.shape[0]),
        "val_size": int(val_inputs.shape[0]),
        "test_size": int(test_inputs.shape[0]),
        "device": str(device),
        "runtime_opt": runtime_opt,
        "args": dict(vars(args)),
        "argv": list(sys.argv),
        "eprop_feedback": EPROP_FEEDBACK,
        "eprop_seed": int(EPROP_SEED),
        "fptt_parts": int(FPTT_PARTS),
        "fptt_lambda": float(FPTT_LAMBDA),
        "uoro_epsilon_perturbation": float(UORO_EPSILON_PERTURBATION),
        "uoro_epsilon_stability": float(UORO_EPSILON_STABILITY),
        "snap_level": int(SNAP_LEVEL),
        "requested_methods": sorted(requested_methods) if requested_methods is not None else None,
    }
    env_info = collect_environment_info()
    tb_dir = resolve_wandb_dir(args, plot_dir=plot_dir, plot_tag=plot_tag)
    tb_logger = TensorBoardLogger.from_args(
        tb_dir,
        args=args,
        config=run_config,
        env_info=env_info,
        default_name=plot_tag,
        default_group=_slugify(task_label),
        default_job_type="regression",
        default_tags=[
            "regression",
            _slugify(getattr(args, "task", task_label)),
            _slugify(recurrent_cell),
            _slugify(cola_impl),
        ],
    )
    if tb_logger.enabled and tb_dir is not None:
        print(f"[wandb] Logging Weights & Biases run to {tb_dir}", flush=True)
        tb_logger.add_json("run_config", run_config, step=0)
        tb_logger.add_json("environment", env_info, step=0)
    elif tb_logger.error is not None:
        print(f"[wandb] disabled: {tb_logger.error}", flush=True)

    def build_local() -> Any:
        if cola_impl == "autodiff":
            model_cls = TorchAutoDiffCOLALSTM if recurrent_cell == "lstm" else TorchAutoDiffCOLARNN
        else:
            model_cls = TorchCOLALSTM if recurrent_cell == "lstm" else TorchCOLARNN
        local_kwargs = {
            "eta": args.lr,
            "lambda_window": cola_lambda_window,
            "alpha_rho": cola_alpha_rho,
            "loss_mode": "mse",
            "seed": args.seed,
            "device": device,
            "runtime_opt": runtime_opt,
        }
        if recurrent_cell == "lstm" and cola_impl == "manual":
            local_kwargs["cola_variant"] = str(getattr(args, "lstm_cola_variant", "gate_local")).strip().lower()
        return model_cls(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            **local_kwargs,
        )

    # Step 2: choose the COLA initialization. Unit mode uses the direct
    # two-point Lyapunov estimator by default; sweep mode keeps the legacy
    # short training scan over the task-specific gain grid.
    lyapunov_driver = build_lyapunov_driver(val_inputs)
    fixed_gain_value = getattr(args, "gain", None)
    gain_init_mode = resolve_gain_init_mode(args)
    gain_target_lyap = float(getattr(args, "gain_target_lyap", 0.0))
    gain_refine_steps = max(0, int(getattr(args, "gain_refine_steps", 0)))
    gain_min = None
    gain_max = None
    gain_selection_meta: Dict[str, Any] = {}
    if fixed_gain_value is not None:
        best_g = float(fixed_gain_value)
        model = build_local()
        model.initialize_weights_with_gain(best_g, seed=args.seed)
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        stats = {
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": "fixed",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(lambda_pre),
        }
        print(f"Fixed g={best_g:.3f} | lyap(pre:{lambda_pre:.4f})")
    elif gain_init_mode in {"unit_lyap", "two_point_logfit", "lyap_scan"}:
        model = build_local()
        if gain_init_mode == "lyap_scan":
            estimate = estimate_gain_from_lyapunov_scan(
                model,
                np.asarray(gains).ravel().tolist(),
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                seed=args.seed,
            )
        else:
            estimate_fn = (
                estimate_rnn_gain_from_two_point_logfit
                if gain_init_mode == "two_point_logfit"
                else estimate_rnn_gain_from_unit_lyapunov
            )
            estimate = estimate_fn(
                model,
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                gain_min=gain_min,
                gain_max=gain_max,
                refine_steps=gain_refine_steps,
            )
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        best_g = float(estimate["estimated_gain"])
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        stats = {
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": gain_init_mode,
            **{key: float(value) for key, value in estimate.items()},
            "selected_gain": float(best_g),
            "lambda_pre": float(lambda_pre),
        }
        if gain_init_mode == "lyap_scan":
            print(
                f"Lyapunov-scan g={best_g:.3f} | lambda_scan={estimate['lambda_pre']:.4f} | "
                f"critical_bracket=({estimate['critical_low_gain']:.3f}, {estimate['critical_high_gain']:.3f}) | "
                f"lyap(pre:{lambda_pre:.4f})"
            )
        else:
            print(
                f"Estimated g={best_g:.3f} | unit_op_norm={estimate['normalized_operator_norm']:.4f} | "
                f"lambda_unit={estimate['lambda_unit']:.4f} | lyap(pre:{lambda_pre:.4f})"
            )
    else:
        if gain_init_mode != "scan":
            raise ValueError(f"Unknown gain_init mode: {gain_init_mode}")
        best_g, init_params, stats = scan_gains_regression(
            gains,
            build_local,
            tr_inputs,
            tr_targets,
            val_inputs,
            val_targets,
            args.batch_size,
            args.scan_epochs,
            args.seed,
            lyapunov_driver=lyapunov_driver,
            step_weights=step_weights_t,
            eval_mode=eval_mode,
            eval_warmup=eval_warmup,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            task_label=task_label,
            plot_show=False,
        )
        summary = f"Best g={best_g:.3f} | {val_label}={stats['val_loss']:.6f}"
        if "lambda_pre" in stats and "lambda_post" in stats:
            delta = stats["lambda_post"] - stats["lambda_pre"]
            summary += f" | lyap(pre:{stats['lambda_pre']:.4f}, post:{stats['lambda_post']:.4f}, d:{delta:.4f})"
        print(summary)
        gain_selection_meta = {
            "mode": "scan",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(stats.get("lambda_pre", float("nan"))),
            "lambda_post": float(stats.get("lambda_post", float("nan"))),
            "val_loss": float(stats.get("val_loss", float("nan"))),
        }
    run_config["best_g"] = float(best_g)
    run_config["scan_best"] = {k: float(v) for k, v in stats.items()}
    run_config["gain_selection"] = gain_selection_meta

    bptt_cfg = task_data.get("bptt_config") or {}
    bptt_mode = str(bptt_cfg.get("mode", "full")).lower()
    bptt_steps = bptt_cfg.get("tbptt_steps")
    bptt_time_norm = bool(bptt_cfg.get("time_normalization", True))
    bptt_clip = float(bptt_cfg.get("grad_clip", 5.0))
    bptt_label = bptt_cfg.get("label")

    if bptt_mode in {"tbptt", "truncated"}:
        bptt_steps = int(bptt_steps or tbptt_short)
        if bptt_label is None:
            bptt_label = f"BPTT(TBPTT-{bptt_steps})"
    else:
        bptt_steps = None
        if bptt_label is None:
            bptt_label = "BPTT"

    def build_bptt(tbptt_steps: int | None) -> Any:
        model_cls = TorchBPTTLSTM if recurrent_cell == "lstm" else BPTTRNN
        return model_cls(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            loss_mode="mse",
            max_grad_norm=bptt_clip,
            tbptt_steps=tbptt_steps,
            time_normalization=bptt_time_norm,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )

    # Step 3: build the requested comparison models.
    local_name = "COLA"
    skip_eprop = bool(getattr(args, "no_eprop", False))
    models: Dict[str, Any] = {
        local_name: build_local(),
        bptt_label: build_bptt(bptt_steps),
    }
    if recurrent_cell == "tanh":
        if not skip_eprop:
            models["E-Prop"] = StandardEPropRNN(
                task_data["input_size"],
                args.hidden,
                task_data["output_size"],
                eta=args.lr,
                feedback=EPROP_FEEDBACK,
                seed=EPROP_SEED,
                loss_mode="mse",
                device=device,
                runtime_opt=runtime_opt,
            )
        models["UORO"] = TorchUORORNN(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            loss_mode="mse",
            epsilon_perturbation=UORO_EPSILON_PERTURBATION,
            epsilon_stability=UORO_EPSILON_STABILITY,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["SnAp-1"] = TorchSnApRNN(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            loss_mode="mse",
            snap_level=SNAP_LEVEL,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["FPTT"] = StrictFPTTRegressor(
            task_data["input_size"],
            args.hidden,
            task_data["output_size"],
            eta=args.lr,
            parts=FPTT_PARTS,
            clip=5.0,
            lmbda=FPTT_LAMBDA,
            device=device,
            runtime_opt=runtime_opt,
        )
        if bptt_mode == "full":
            if 0 < tbptt_short < time_steps:
                models[f"TBPTT-{tbptt_short}"] = build_bptt(tbptt_short)
            if tbptt_long != tbptt_short and 0 < tbptt_long < time_steps:
                models[f"TBPTT-{tbptt_long}"] = build_bptt(tbptt_long)
    if cola_only_requested(args):
        models = {local_name: models[local_name]}
    if requested_methods is not None:
        models = filter_models_by_request(models, requested_methods)
    export_ctx = _maybe_build_next4_context(args, run_config, metric_label, models.keys())
    if export_ctx is not None:
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_plot_dir": None if plot_dir is None else str(plot_dir),
                "legacy_plot_tag": plot_tag,
            },
        )

    prediction_bundle: Dict[str, Any] | None = None
    if plot_enabled and prediction_cfg:
        if test_inputs_np.shape[0] == 0:
            print("[PLOT] Skipping prediction plot: empty test set.")
        else:
            plot_type = str(prediction_cfg.get("type", "")).lower()
            if not plot_type and "frame_h" in prediction_cfg and "frame_w" in prediction_cfg:
                plot_type = "image"
            if plot_type not in {"image", "trajectory3d", "timeseries"}:
                print("[PLOT] Skipping prediction plot: unknown type.")
            else:
                sample_index = int(prediction_cfg.get("sample_index", 0))
                sample_index = max(0, min(sample_index, test_inputs_np.shape[0] - 1))
                prediction_bundle = {
                    "plot_type": plot_type,
                    "sample_input": test_inputs_np[sample_index],
                    "sample_target": test_targets_np[sample_index],
                    "predictions": {},
                    "model_names": prediction_cfg.get("models"),
                    "local_only": bool(prediction_cfg.get("local_only", False)),
                }
                pred_mode = str(prediction_cfg.get("mode", "teacher")).lower()
                pred_warmup = max(1, int(prediction_cfg.get("warmup_steps", 1)))
                if pred_mode in {"rollout", "autoregressive", "ar"}:
                    if task_data["input_size"] != task_data["output_size"]:
                        print(
                            "[PLOT] Autoregressive prediction requires input_size == output_size; "
                            "using teacher forcing."
                        )
                        pred_mode = "teacher"
                if pred_mode in {"rollout", "autoregressive", "ar"}:
                    mode_label = "Rollout"
                elif pred_mode in {"teacher", "teacher_forcing"}:
                    mode_label = "Teacher"
                else:
                    mode_label = pred_mode.replace("_", " ").title()
                prediction_bundle.update(
                    {
                        "prediction_mode": pred_mode,
                        "prediction_warmup": pred_warmup,
                        "show_input": bool(prediction_cfg.get("show_input", False)),
                        "mode_label": mode_label,
                    }
                )
                if plot_type == "image":
                    frame_h = int(prediction_cfg.get("frame_h", 0))
                    frame_w = int(prediction_cfg.get("frame_w", 0))
                    frame_channels = max(1, int(prediction_cfg.get("frame_channels", 1)))
                    frame_depth = frame_h * frame_w * frame_channels
                    if (
                        frame_h > 0
                        and frame_w > 0
                        and frame_depth > 0
                        and test_targets_np.shape[1] % frame_depth == 0
                    ):
                        time_indices = prediction_cfg.get("time_indices")
                        if time_indices is not None:
                            time_indices = [int(t) for t in time_indices]
                        frame_index = prediction_cfg.get("frame_index")
                        if frame_index is not None:
                            frame_index = int(frame_index)
                        prediction_bundle.update(
                            {
                                "frame_h": frame_h,
                                "frame_w": frame_w,
                                "frame_channels": frame_channels,
                                "time_indices": time_indices,
                                "frame_index": frame_index,
                            }
                        )
                    else:
                        prediction_bundle = None
                        print("[PLOT] Skipping prediction plot: frame size mismatch.")
                elif plot_type in {"trajectory3d", "timeseries"}:
                    dims = prediction_cfg.get("dims")
                    if dims is not None:
                        dims = [int(d) for d in dims]
                    prediction_bundle["dims"] = dims
    pred_mode = None
    pred_warmup = 1
    mode_label = None
    show_input = False
    if prediction_bundle is not None:
        pred_mode = str(prediction_bundle.get("prediction_mode", "teacher")).lower()
        pred_warmup = int(prediction_bundle.get("prediction_warmup", 1))
        mode_label = prediction_bundle.get("mode_label")
        show_input = bool(prediction_bundle.get("show_input", False))
    # Step 4: train, evaluate, and summarize each model.
    results: Dict[str, Dict[str, Any]] = {}
    log_every = max(1, args.epochs // 5)
    track_epoch_metrics = plot_enabled or export_ctx is not None or tb_logger.enabled

    for name, model in models.items():
        load_params(model, init_params)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        history: List[float] = []
        complexity = estimate_model_complexity(model)
        update_stats = estimate_training_counts(model, time_steps, batches_per_epoch, args.epochs)
        profile_batch = min(int(args.batch_size), int(train_inputs_fit.shape[0]))
        update_profile = profile_update_cost(
            model,
            train_inputs_fit[:profile_batch],
            train_targets_fit[:profile_batch],
            use_surrogates=False,
            step_weights=step_weights_t,
        )
        if update_profile:
            load_params(model, init_params)
            if hasattr(model, "reset_learning_state"):
                model.reset_learning_state()
            if hasattr(model, "reset_state_buffers"):
                model.reset_state_buffers()
        train_runtime_sec = 0.0
        eval_runtime_sec = 0.0
        best_epoch = 0
        best_val_metric = float("inf")
        best_params: Dict[str, np.ndarray] | None = None
        if export_ctx is not None or tb_logger.enabled:
            eval_start = time.perf_counter()
            if eval_mode == "rollout":
                initial_val_mse = evaluate_regression_mse_rollout(
                    model,
                    val_inputs,
                    val_targets,
                    args.batch_size,
                    warmup_steps=eval_warmup,
                    step_weights=step_weights_t,
                )
                initial_test_mse = evaluate_regression_mse_rollout(
                    model,
                    test_inputs,
                    test_targets,
                    args.batch_size,
                    warmup_steps=eval_warmup,
                    step_weights=step_weights_t,
                )
            else:
                initial_val_mse = evaluate_regression_mse(
                    model,
                    val_inputs,
                    val_targets,
                    args.batch_size,
                    step_weights=step_weights_t,
                )
                initial_test_mse = evaluate_regression_mse(
                    model,
                    test_inputs,
                    test_targets,
                    args.batch_size,
                    step_weights=step_weights_t,
                )
            eval_runtime_sec += time.perf_counter() - eval_start
            if export_ctx is not None:
                _append_next4_epoch_artifact(
                    export_ctx,
                    name,
                    model=model,
                    epoch=0,
                    total_epochs=int(args.epochs),
                    train_runtime_sec_cum=train_runtime_sec,
                    eval_runtime_sec_cum=eval_runtime_sec,
                    val_metric=float(initial_val_mse),
                    val_loss=float(initial_val_mse),
                    best_epoch=None,
                    best_val_metric=None,
                    lambda_epoch=float(lambda_pre),
                    note="pre_training",
                    extra={
                        "task_type": "regression",
                        "metric_label": metric_label,
                        "history_label": history_label,
                        "test_metric": float(initial_test_mse),
                        "eval_mode": eval_mode,
                        "eval_warmup": int(eval_warmup),
                    },
                )
            if tb_logger.enabled:
                tb_logger.add_scalars(
                    _slugify(name),
                    {
                        "val_mse": float(initial_val_mse),
                        "test_mse": float(initial_test_mse),
                        "lyap": float(lambda_pre),
                    },
                    0,
                )
                tb_logger.add_json(f"{_slugify(name)}/hparams", extract_model_hparams(model), step=0)
        if track_epoch_metrics:
            for epoch in range(args.epochs):
                train_start = time.perf_counter()
                train_stats = train_batches(
                    model,
                    train_inputs_fit,
                    train_targets_fit,
                    args.batch_size,
                    1,
                    args.seed + 10 + epoch,
                    epoch_offset=epoch,
                    step_weights=step_weights_t,
                )
                train_runtime_sec += time.perf_counter() - train_start
                eval_start = time.perf_counter()
                if eval_mode == "rollout":
                    val_mse = evaluate_regression_mse_rollout(
                        model,
                        val_inputs,
                        val_targets,
                        args.batch_size,
                        warmup_steps=eval_warmup,
                        step_weights=step_weights_t,
                    )
                else:
                    val_mse = evaluate_regression_mse(
                        model,
                        val_inputs,
                        val_targets,
                        args.batch_size,
                        step_weights=step_weights_t,
                    )
                eval_runtime_sec += time.perf_counter() - eval_start
                history.append(float(val_mse))
                if float(val_mse) < best_val_metric:
                    best_val_metric = float(val_mse)
                    best_epoch = epoch + 1
                    best_params = extract_params(model)
                if (epoch + 1) % log_every == 0 or (epoch + 1) == args.epochs:
                    print(
                        f"[{name}] epoch={epoch+1:02d} | val_mse={val_mse:.6f} ({eval_label})"
                    )
                if tb_logger.enabled:
                    tb_scalars: Dict[str, Any] = {
                        "val_mse": float(val_mse),
                        "best_val_mse": float(best_val_metric) if best_epoch > 0 else None,
                        "train_runtime_sec_cum": float(train_runtime_sec),
                        "eval_runtime_sec_cum": float(eval_runtime_sec),
                    }
                    if isinstance(train_stats, dict):
                        for key, value in train_stats.items():
                            tb_scalars[f"train_{key}"] = float(value)
                    tb_logger.add_scalars(_slugify(name), tb_scalars, epoch + 1)
                if export_ctx is not None:
                    lambda_epoch = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
                    _append_next4_epoch_artifact(
                        export_ctx,
                        name,
                        model=model,
                        epoch=epoch + 1,
                        total_epochs=int(args.epochs),
                        train_runtime_sec_cum=train_runtime_sec,
                        eval_runtime_sec_cum=eval_runtime_sec,
                        val_metric=float(val_mse),
                        val_loss=float(val_mse),
                        best_epoch=(best_epoch if best_epoch > 0 else None),
                        best_val_metric=(best_val_metric if best_epoch > 0 else None),
                        lambda_epoch=float(lambda_epoch),
                        note=f"epoch_{epoch + 1:04d}",
                        extra={
                            "task_type": "regression",
                            "metric_label": metric_label,
                            "history_label": history_label,
                            "eval_mode": eval_mode,
                            "eval_warmup": int(eval_warmup),
                        },
                    )
        else:
            train_start = time.perf_counter()
            train_batches(
                model,
                train_inputs_fit,
                train_targets_fit,
                args.batch_size,
                args.epochs,
                args.seed + 10,
                epoch_offset=0,
                step_weights=step_weights_t,
            )
            train_runtime_sec = time.perf_counter() - train_start
        if best_params is not None:
            load_params(model, best_params)
        eval_start = time.perf_counter()
        if eval_mode == "rollout":
            final_test_mse = evaluate_regression_mse_rollout(
                model,
                test_inputs,
                test_targets,
                args.batch_size,
                warmup_steps=eval_warmup,
                step_weights=step_weights_t,
            )
        else:
            final_test_mse = evaluate_regression_mse(
                model,
                test_inputs,
                test_targets,
                args.batch_size,
                step_weights=step_weights_t,
            )
        eval_runtime_sec += time.perf_counter() - eval_start
        if best_epoch == 0:
            best_epoch = int(args.epochs)
            best_val_metric = float("nan")
        runtime_sec = train_runtime_sec + eval_runtime_sec
        updates_total = update_stats["updates_total"]
        steps_total = update_stats["steps_total"]
        runtime_per_update_sec = (
            train_runtime_sec / updates_total if updates_total > 0 else float("nan")
        )
        runtime_per_step_sec = (
            train_runtime_sec / steps_total if steps_total > 0 else float("nan")
        )
        lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        delta = lambda_post - lambda_pre
        print(
            f"[{name}] test_mse={final_test_mse:.6f} ({eval_label}) | "
            f"best_val_mse={best_val_metric:.6f} (epoch={best_epoch:02d}) | "
            f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f})"
        )
        results[name] = {
            "metric": float(final_test_mse),
            "val_metric": float(best_val_metric),
            "val_loss": float(best_val_metric),
            "best_epoch": int(best_epoch),
            "lyap_pre": float(lambda_pre),
            "lyap_post": float(lambda_post),
            "history": history,
            "complexity_params": float(complexity["params"]),
            "complexity_state": float(complexity["state"]),
            "complexity_total": float(complexity["total"]),
            "runtime_sec": float(runtime_sec),
            "train_runtime_sec": float(train_runtime_sec),
            "eval_runtime_sec": float(eval_runtime_sec),
            "runtime_per_update_sec": float(runtime_per_update_sec),
            "runtime_per_step_sec": float(runtime_per_step_sec),
            "batches_per_epoch": int(update_stats["batches_per_epoch"]),
            "time_steps": int(update_stats["time_steps"]),
            "update_factor": int(update_stats["update_factor"]),
            "updates_per_epoch": int(update_stats["updates_per_epoch"]),
            "updates_total": int(update_stats["updates_total"]),
            "steps_total": int(update_stats["steps_total"]),
            "hparams": extract_model_hparams(model),
        }
        if update_profile:
            results[name].update(update_profile)
        if tb_logger.enabled:
            tb_logger.add_scalars(
                _slugify(name),
                {
                    "final_test_mse": float(final_test_mse),
                    "lyap_pre": float(lambda_pre),
                    "lyap_post": float(lambda_post),
                    "runtime_sec": float(runtime_sec),
                    "runtime_per_update_sec": float(runtime_per_update_sec),
                    "runtime_per_step_sec": float(runtime_per_step_sec),
                },
                int(args.epochs),
            )
        if export_ctx is not None:
            export_ctx.write_final_summary(
                name,
                _build_next4_final_summary(
                    method_name=name,
                    metric_label=metric_label,
                    result=results[name],
                    run_config=run_config,
                    env_info=env_info,
                    extra={
                        "history_label": history_label,
                        "eval_mode": eval_mode,
                        "eval_warmup": int(eval_warmup),
                        "prediction_mode": pred_mode,
                        "prediction_warmup": pred_warmup,
                        "prediction_mode_label": mode_label,
                        "prediction_show_input": show_input,
                    },
                ),
            )
        if prediction_bundle is not None:
            model_names = prediction_bundle["model_names"]
            use_rollout = pred_mode in {"rollout", "autoregressive", "ar"}
            if model_names is not None:
                if name in model_names:
                    if use_rollout:
                        prediction_bundle["predictions"][name] = predict_sequence_rollout(
                            model,
                            prediction_bundle["sample_input"],
                            warmup_steps=pred_warmup,
                        )
                    else:
                        prediction_bundle["predictions"][name] = predict_sequence_outputs(
                            model,
                            prediction_bundle["sample_input"],
                        )
            else:
                if prediction_bundle["local_only"] and not name.startswith("COLA"):
                    continue
                if use_rollout:
                    prediction_bundle["predictions"][name] = predict_sequence_rollout(
                        model,
                        prediction_bundle["sample_input"],
                        warmup_steps=pred_warmup,
                    )
                else:
                    prediction_bundle["predictions"][name] = predict_sequence_outputs(
                        model,
                        prediction_bundle["sample_input"],
                    )

    if summary_output_enabled and plot_dir is not None and plot_tag is not None:
        save_results_summary(
            task_label,
            metric_label,
            results,
            plot_dir,
            plot_tag,
            run_config=run_config,
            env_info=env_info,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_summary_csv": str(plot_dir / f"{plot_tag}_summary.csv"),
                "legacy_summary_json": str(plot_dir / f"{plot_tag}_summary.json"),
            },
        )
    if plot_enabled and plot_dir is not None and plot_tag is not None:
        plot_comparison_results(
            task_label,
            results,
            metric_label=metric_label,
            history_label=history_label,
            higher_is_better=False,
            plot_dir=plot_dir,
            plot_tag=plot_tag,
            show=False,
        )
        plot_cost_profile(
            task_label,
            results,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            show=False,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_metric_plot": build_plot_path(plot_dir, plot_tag, "metric"),
                "legacy_lyapunov_plot": build_plot_path(plot_dir, plot_tag, "lyapunov"),
                "legacy_history_plot": build_plot_path(plot_dir, plot_tag, "history"),
                "legacy_complexity_plot": build_plot_path(plot_dir, plot_tag, "complexity"),
                "legacy_runtime_plot": build_plot_path(plot_dir, plot_tag, "runtime"),
                "legacy_runtime_per_update_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_update"),
                "legacy_runtime_per_step_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_step"),
            },
        )
        if prediction_bundle is not None and prediction_bundle["predictions"]:
            plot_type = prediction_bundle["plot_type"]
            if plot_type == "image":
                plot_image_sequence_predictions(
                    task_label,
                    prediction_bundle["predictions"],
                    prediction_bundle["sample_target"],
                    prediction_bundle["frame_h"],
                    prediction_bundle["frame_w"],
                    prediction_bundle.get("frame_channels", 1),
                    prediction_bundle["time_indices"],
                    prediction_bundle.get("frame_index"),
                    plot_dir,
                    plot_tag,
                    show=False,
                    inputs=prediction_bundle["sample_input"] if show_input else None,
                    mode_label=mode_label,
                )
            elif plot_type == "trajectory3d":
                pred_plot_path = build_plot_path(plot_dir, plot_tag, "pred_trajectory")
                plot_trajectory_predictions(
                    task_label,
                    prediction_bundle["predictions"],
                    prediction_bundle["sample_target"],
                    prediction_bundle.get("dims"),
                    pred_plot_path,
                    show=False,
                )
            elif plot_type == "timeseries":
                pred_plot_path = build_plot_path(plot_dir, plot_tag, "pred_timeseries")
                plot_timeseries_predictions(
                    task_label,
                    prediction_bundle["predictions"],
                    prediction_bundle["sample_target"],
                    prediction_bundle.get("dims"),
                    pred_plot_path,
                    show=False,
                )
    tb_logger.flush()
    tb_logger.close()


def run_lm_task(task_data: Dict[str, Any], args: argparse.Namespace, gains: np.ndarray) -> None:
    set_global_seed(int(getattr(args, "seed", 0)))
    runtime_opt = configure_runtime_backend(args)
    cola_lambda_window = max(2, int(getattr(args, "cola_lambda_window", 50)))
    cola_alpha_rho = float(getattr(args, "cola_alpha_rho", 0.995))
    # Language-model entrypoint: PTB-style blocks with cross-entropy evaluation.
    # Step 1: prepare data, gains, and plotting configuration.
    task_label = task_data.get("task_name", getattr(args, "task", "Sequence Task"))
    plot_enabled = getattr(args, "plot", True)
    summary_output_enabled = plot_enabled or next4_export_requested(args)
    plot_dir = None
    plot_tag = None
    if summary_output_enabled:
        plot_dir, plot_tag = resolve_plot_context(args, task_label)
    scan_plot_dir = plot_dir if plot_enabled else None
    scan_plot_tag = plot_tag if plot_enabled else None
    device = DEFAULT_DEVICE
    train_data = to_tensor(task_data["train_data"], device=device, dtype=torch.long)
    valid_data = to_tensor(task_data["valid_data"], device=device, dtype=torch.long)
    test_data = to_tensor(task_data["test_data"], device=device, dtype=torch.long)
    vocab_size = task_data["output_size"]
    step_label_mode = str(getattr(args, "step_labels", "final")).lower()
    use_surrogates = step_label_mode == "fptt"
    recurrent_cell = str(getattr(args, "recurrent_cell", "tanh")).strip().lower()
    if recurrent_cell not in {"tanh", "lstm"}:
        raise ValueError(f"Unsupported recurrent_cell={recurrent_cell!r}.")
    if recurrent_cell == "lstm" and use_surrogates:
        print("[WARN] LSTM path does not support COLA-FPTT surrogates; using plain COLA.")
        use_surrogates = False
    batches_per_epoch = int(args.ptb_steps_per_epoch)
    time_steps = int(args.ptb_block_size)
    fixed_gain_value = getattr(args, "gain", None)
    gain_init_mode = resolve_gain_init_mode(args)
    gain_target_lyap = float(getattr(args, "gain_target_lyap", 0.0))
    gain_refine_steps = max(0, int(getattr(args, "gain_refine_steps", 0)))
    tbptt_short = max(1, int(getattr(args, "tbptt_short", 1)))
    tbptt_long_default = max(2, min(10, time_steps))
    tbptt_long_value = getattr(args, "tbptt_long", None)
    tbptt_long = tbptt_long_default if tbptt_long_value is None else int(tbptt_long_value)
    requested_methods = requested_method_filter()

    run_mode = resolve_run_mode(args)
    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_type": "lm",
        "task_name": task_label,
        "run_mode": run_mode,
        "seed": int(getattr(args, "seed", 0)),
        "epochs": int(getattr(args, "epochs", 0)),
        "scan_epochs": int(getattr(args, "scan_epochs", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "hidden": int(getattr(args, "hidden", 0)),
        "lr": float(getattr(args, "lr", 0.0)),
        "step_labels": step_label_mode,
        "use_surrogates": bool(use_surrogates),
        "tbptt_short": int(tbptt_short),
        "tbptt_long": int(tbptt_long),
        "recurrent_cell": recurrent_cell,
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
        "vocab_size": int(vocab_size),
        "block_size": int(getattr(args, "ptb_block_size", 0)),
        "steps_per_epoch": int(getattr(args, "ptb_steps_per_epoch", 0)),
        "val_steps": int(getattr(args, "ptb_val_steps", 0)),
        "eval_every": int(getattr(args, "eval_every", 0)),
        "train_tokens": int(train_data.shape[0]),
        "valid_tokens": int(valid_data.shape[0]),
        "test_tokens": int(test_data.shape[0]),
        "device": str(device),
        "runtime_opt": runtime_opt,
        "args": dict(vars(args)),
        "argv": list(sys.argv),
        "eprop_feedback": EPROP_FEEDBACK,
        "eprop_seed": int(EPROP_SEED),
        "fptt_parts": int(FPTT_PARTS),
        "fptt_lambda": float(FPTT_LAMBDA),
        "fptt_oracle_momentum": float(FPTT_ORACLE_MOMENTUM),
        "uoro_epsilon_perturbation": float(UORO_EPSILON_PERTURBATION),
        "uoro_epsilon_stability": float(UORO_EPSILON_STABILITY),
        "snap_level": int(SNAP_LEVEL),
        "requested_methods": sorted(requested_methods) if requested_methods is not None else None,
    }
    env_info = collect_environment_info()

    def build_local() -> Any:
        model_cls = TorchCOLALSTM if recurrent_cell == "lstm" else TorchCOLARNN
        local_kwargs = {
            "eta": args.lr,
            "lambda_window": cola_lambda_window,
            "alpha_rho": cola_alpha_rho,
            "loss_mode": "ce",
            "seed": args.seed,
            "device": device,
            "runtime_opt": runtime_opt,
        }
        if recurrent_cell == "lstm":
            local_kwargs["cola_variant"] = str(getattr(args, "lstm_cola_variant", "gate_local")).strip().lower()
        return model_cls(
            task_data["input_size"],
            args.hidden,
            vocab_size,
            **local_kwargs,
        )

    # Step 2: choose the COLA initialization. Unit mode uses the direct
    # two-point Lyapunov estimator by default; sweep mode keeps the legacy
    # short training scan over the task-specific gain grid.
    lyapunov_driver = build_lm_lyapunov_driver(
        train_data,
        vocab_size,
        args.ptb_block_size,
        args.seed,
    )
    if fixed_gain_value is not None:
        model = build_local()
        best_g = float(fixed_gain_value)
        model.initialize_weights_with_gain(best_g, seed=args.seed)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        init_params = extract_params(model)
        stats = {
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": "fixed",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(lambda_pre),
        }
        print(f"Fixed g={best_g:.3f} | lyap(pre:{lambda_pre:.4f})")
    elif gain_init_mode in {"unit_lyap", "two_point_logfit", "lyap_scan"}:
        model = build_local()
        if gain_init_mode == "lyap_scan":
            estimate = estimate_gain_from_lyapunov_scan(
                model,
                np.asarray(gains).ravel().tolist(),
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                seed=args.seed,
            )
        else:
            estimate_fn = (
                estimate_rnn_gain_from_two_point_logfit
                if gain_init_mode == "two_point_logfit"
                else estimate_rnn_gain_from_unit_lyapunov
            )
            estimate = estimate_fn(
                model,
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_numpy,
                critical_target=gain_target_lyap,
                refine_steps=gain_refine_steps,
            )
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        best_g = float(estimate["estimated_gain"])
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        stats = {
            "val_loss": float("nan"),
            "lambda_pre": float(lambda_pre),
            "lambda_post": float("nan"),
        }
        gain_selection_meta = {
            "mode": gain_init_mode,
            **{key: float(value) for key, value in estimate.items()},
            "selected_gain": float(best_g),
            "lambda_pre": float(lambda_pre),
        }
        if gain_init_mode == "lyap_scan":
            print(
                f"Lyapunov-scan g={best_g:.3f} | lambda_scan={estimate['lambda_pre']:.4f} | "
                f"critical_bracket=({estimate['critical_low_gain']:.3f}, {estimate['critical_high_gain']:.3f}) | "
                f"lambda_pre={lambda_pre:.4f}"
            )
        else:
            print(
                f"Estimated g={best_g:.3f} | unit_op_norm={estimate['normalized_operator_norm']:.4f} | "
                f"lambda_unit={estimate['lambda_unit']:.4f} | lambda_pre={lambda_pre:.4f}"
            )
    else:
        if gain_init_mode != "scan":
            raise ValueError(f"Unknown gain_init mode: {gain_init_mode}")
        best_g, init_params, stats = scan_gains_lm(
            gains,
            build_local,
            train_data,
            valid_data,
            vocab_size,
            args.ptb_block_size,
            args.batch_size,
            args.ptb_steps_per_epoch,
            args.ptb_val_steps,
            args.scan_epochs,
            args.seed,
            lyapunov_driver=lyapunov_driver,
            use_surrogates=use_surrogates,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            task_label=task_label,
            plot_show=False,
        )
        gain_selection_meta = {
            "mode": "scan",
            "selected_gain": float(best_g),
            "critical_target": float(gain_target_lyap),
            "lambda_pre": float(stats.get("lambda_pre", float("nan"))),
            "lambda_post": float(stats.get("lambda_post", float("nan"))),
            "val_loss": float(stats.get("val_loss", float("nan"))),
        }
        summary = f"Best g={best_g:.3f} | val_loss={stats['val_loss']:.4f}"
        if "lambda_pre" in stats and "lambda_post" in stats:
            delta = stats["lambda_post"] - stats["lambda_pre"]
            summary += f" | lyap(pre:{stats['lambda_pre']:.4f}, post:{stats['lambda_post']:.4f}, d:{delta:.4f})"
        print(summary)
    run_config["best_g"] = float(best_g)
    run_config["scan_best"] = {k: float(v) for k, v in stats.items()}
    run_config["gain_selection"] = gain_selection_meta

    local_name = "COLA (FPTT)" if use_surrogates else "COLA"
    # Step 3: build the requested comparison models.
    skip_eprop = bool(getattr(args, "no_eprop", False))
    bptt_cls = TorchBPTTLSTM if recurrent_cell == "lstm" else BPTTRNN
    models: Dict[str, Any] = {local_name: build_local()}
    models["BPTT"] = bptt_cls(
        task_data["input_size"],
        args.hidden,
        vocab_size,
        eta=args.lr,
        loss_mode="ce",
        seed=args.seed,
        device=device,
        runtime_opt=runtime_opt,
    )
    if recurrent_cell == "tanh":
        if not skip_eprop:
            models["E-Prop"] = StandardEPropRNN(
                task_data["input_size"],
                args.hidden,
                vocab_size,
                eta=args.lr,
                feedback=EPROP_FEEDBACK,
                seed=EPROP_SEED,
                loss_mode="ce",
                device=device,
                runtime_opt=runtime_opt,
            )
        models["UORO"] = TorchUORORNN(
            task_data["input_size"],
            args.hidden,
            vocab_size,
            eta=args.lr,
            loss_mode="ce",
            epsilon_perturbation=UORO_EPSILON_PERTURBATION,
            epsilon_stability=UORO_EPSILON_STABILITY,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["SnAp-1"] = TorchSnApRNN(
            task_data["input_size"],
            args.hidden,
            vocab_size,
            eta=args.lr,
            loss_mode="ce",
            snap_level=SNAP_LEVEL,
            seed=args.seed,
            device=device,
            runtime_opt=runtime_opt,
        )
        models["FPTT"] = StrictFPTTClassifier(
            task_data["input_size"],
            args.hidden,
            vocab_size,
            eta=args.lr,
            parts=FPTT_PARTS,
            clip=5.0,
            lmbda=FPTT_LAMBDA,
            oracle_momentum=FPTT_ORACLE_MOMENTUM,
            label_mode="all",
            oracle_id=f"{args.task}_lm",
            use_oracle=False,
            device=device,
            runtime_opt=runtime_opt,
        )
        if 0 < tbptt_short < time_steps:
            models[f"TBPTT-{tbptt_short}"] = BPTTRNN(
                task_data["input_size"],
                args.hidden,
                vocab_size,
                eta=args.lr,
                loss_mode="ce",
                tbptt_steps=tbptt_short,
                seed=args.seed,
                device=device,
                runtime_opt=runtime_opt,
            )
        if tbptt_long != tbptt_short and 0 < tbptt_long < time_steps:
            models[f"TBPTT-{tbptt_long}"] = BPTTRNN(
                task_data["input_size"],
                args.hidden,
                vocab_size,
                eta=args.lr,
                loss_mode="ce",
                tbptt_steps=tbptt_long,
                seed=args.seed,
                device=device,
                runtime_opt=runtime_opt,
            )
    if cola_only_requested(args):
        models = {local_name: models[local_name]}
    if requested_methods is not None:
        models = filter_models_by_request(models, requested_methods)
    export_ctx = _maybe_build_next4_context(args, run_config, "Test Loss", models.keys())
    if export_ctx is not None:
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_plot_dir": None if plot_dir is None else str(plot_dir),
                "legacy_plot_tag": plot_tag,
            },
        )

    results: Dict[str, Dict[str, Any]] = {}
    eval_every = max(1, int(getattr(args, "eval_every", 1)))
    log_every = max(1, int(args.epochs) // 5)
    effective_eval_every = 1 if export_ctx is not None else eval_every

    for name, model in models.items():
        load_params(model, init_params)
        lambda_pre = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        history: List[float] = []
        use_surrogates_local = use_surrogates and name == local_name
        complexity = estimate_model_complexity(model)
        update_stats = estimate_training_counts(model, time_steps, batches_per_epoch, args.epochs)
        profile_rng = np.random.default_rng(int(args.seed) + 999)
        profile_inputs, profile_targets = next(
            batch_iterator(
                train_data,
                vocab_size,
                args.ptb_block_size,
                args.batch_size,
                1,
                profile_rng,
            )
        )
        update_profile = profile_update_cost(
            model,
            profile_inputs,
            profile_targets,
            use_surrogates=use_surrogates_local,
            step_weights=None,
        )
        if update_profile:
            load_params(model, init_params)
            if hasattr(model, "reset_learning_state"):
                model.reset_learning_state()
            if hasattr(model, "reset_state_buffers"):
                model.reset_state_buffers()
        train_runtime_sec = 0.0
        eval_runtime_sec = 0.0
        val_loss = float("nan")
        best_epoch = 0
        best_val_loss = float("inf")
        best_params: Dict[str, np.ndarray] | None = None
        if export_ctx is not None:
            eval_start = time.perf_counter()
            initial_val_loss = evaluate_language_model(
                model,
                valid_data,
                vocab_size,
                args.ptb_block_size,
                args.batch_size,
                args.ptb_val_steps,
            )
            eval_runtime_sec += time.perf_counter() - eval_start
            _append_next4_epoch_artifact(
                export_ctx,
                name,
                model=model,
                epoch=0,
                total_epochs=int(args.epochs),
                train_runtime_sec_cum=train_runtime_sec,
                eval_runtime_sec_cum=eval_runtime_sec,
                val_metric=float(initial_val_loss),
                val_loss=float(initial_val_loss),
                best_epoch=None,
                best_val_metric=None,
                lambda_epoch=float(lambda_pre),
                note="pre_training",
                extra={
                    "task_type": "lm",
                    "metric_label": "Test Loss",
                    "history_label": "Val Loss",
                },
            )
        for epoch in range(args.epochs):
            train_start = time.perf_counter()
            train_epoch_lm(
                model,
                train_data,
                vocab_size,
                args.ptb_block_size,
                args.batch_size,
                args.ptb_steps_per_epoch,
                args.seed + epoch + 10,
                epoch,
                use_surrogates=use_surrogates_local,
            )
            train_runtime_sec += time.perf_counter() - train_start
            if (epoch + 1) % effective_eval_every == 0 or (epoch + 1) == args.epochs:
                eval_start = time.perf_counter()
                val_loss = evaluate_language_model(
                    model,
                    valid_data,
                    vocab_size,
                    args.ptb_block_size,
                    args.batch_size,
                    args.ptb_val_steps,
                )
                eval_runtime_sec += time.perf_counter() - eval_start
                if plot_enabled or export_ctx is not None:
                    history.append(float(val_loss))
                if float(val_loss) < best_val_loss:
                    best_val_loss = float(val_loss)
                    best_epoch = epoch + 1
                    best_params = extract_params(model)
                print(f"[{name}] epoch={epoch+1:02d} | val_loss={val_loss:.4f}")
                if export_ctx is not None:
                    lambda_epoch = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
                    _append_next4_epoch_artifact(
                        export_ctx,
                        name,
                        model=model,
                        epoch=epoch + 1,
                        total_epochs=int(args.epochs),
                        train_runtime_sec_cum=train_runtime_sec,
                        eval_runtime_sec_cum=eval_runtime_sec,
                        val_metric=float(val_loss),
                        val_loss=float(val_loss),
                        best_epoch=(best_epoch if best_epoch > 0 else None),
                        best_val_metric=(best_val_loss if best_epoch > 0 else None),
                        lambda_epoch=float(lambda_epoch),
                        note=f"epoch_{epoch + 1:04d}",
                        extra={
                            "task_type": "lm",
                            "metric_label": "Test Loss",
                            "history_label": "Val Loss",
                        },
                    )
            elif (epoch + 1) % log_every == 0:
                print(f"[{name}] epoch={epoch+1:02d} | val_loss=skip")

        if best_params is not None:
            load_params(model, best_params)
        eval_start = time.perf_counter()
        test_loss = evaluate_language_model(
            model,
            test_data,
            vocab_size,
            args.ptb_block_size,
            args.batch_size,
            args.ptb_val_steps,
        )
        eval_runtime_sec += time.perf_counter() - eval_start
        runtime_sec = train_runtime_sec + eval_runtime_sec
        updates_total = update_stats["updates_total"]
        steps_total = update_stats["steps_total"]
        runtime_per_update_sec = (
            train_runtime_sec / updates_total if updates_total > 0 else float("nan")
        )
        runtime_per_step_sec = (
            train_runtime_sec / steps_total if steps_total > 0 else float("nan")
        )
        lambda_post = calculate_lyapunov_exponent_numpy(model, lyapunov_driver)
        delta = lambda_post - lambda_pre
        print(
            f"[{name}] test_loss={test_loss:.4f} | "
            f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f})"
        )
        results[name] = {
            "metric": float(test_loss),
            "val_metric": float(best_val_loss if best_epoch > 0 else float("nan")),
            "val_loss": float(best_val_loss if best_epoch > 0 else float("nan")),
            "best_epoch": int(best_epoch if best_epoch > 0 else args.epochs),
            "lyap_pre": float(lambda_pre),
            "lyap_post": float(lambda_post),
            "history": history,
            "complexity_params": float(complexity["params"]),
            "complexity_state": float(complexity["state"]),
            "complexity_total": float(complexity["total"]),
            "runtime_sec": float(runtime_sec),
            "train_runtime_sec": float(train_runtime_sec),
            "eval_runtime_sec": float(eval_runtime_sec),
            "runtime_per_update_sec": float(runtime_per_update_sec),
            "runtime_per_step_sec": float(runtime_per_step_sec),
            "batches_per_epoch": int(update_stats["batches_per_epoch"]),
            "time_steps": int(update_stats["time_steps"]),
            "update_factor": int(update_stats["update_factor"]),
            "updates_per_epoch": int(update_stats["updates_per_epoch"]),
            "updates_total": int(update_stats["updates_total"]),
            "steps_total": int(update_stats["steps_total"]),
            "hparams": extract_model_hparams(model),
        }
        if update_profile:
            results[name].update(update_profile)
        if export_ctx is not None:
            export_ctx.write_final_summary(
                name,
                _build_next4_final_summary(
                    method_name=name,
                    metric_label="Test Loss",
                    result=results[name],
                    run_config=run_config,
                    env_info=env_info,
                    extra={"history_label": "Val Loss"},
                ),
            )

    if summary_output_enabled and plot_dir is not None and plot_tag is not None:
        save_results_summary(
            task_label,
            "Test Loss",
            results,
            plot_dir,
            plot_tag,
            run_config=run_config,
            env_info=env_info,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_summary_csv": str(plot_dir / f"{plot_tag}_summary.csv"),
                "legacy_summary_json": str(plot_dir / f"{plot_tag}_summary.json"),
            },
        )
    if plot_enabled and plot_dir is not None and plot_tag is not None:
        plot_comparison_results(
            task_label,
            results,
            metric_label="Test Loss",
            history_label="Val Loss",
            higher_is_better=False,
            plot_dir=scan_plot_dir,
            plot_tag=scan_plot_tag,
            show=False,
        )
        _register_next4_artifacts(
            export_ctx,
            {
                "legacy_metric_plot": build_plot_path(plot_dir, plot_tag, "metric"),
                "legacy_lyapunov_plot": build_plot_path(plot_dir, plot_tag, "lyapunov"),
                "legacy_history_plot": build_plot_path(plot_dir, plot_tag, "history"),
                "legacy_complexity_plot": build_plot_path(plot_dir, plot_tag, "complexity"),
                "legacy_runtime_plot": build_plot_path(plot_dir, plot_tag, "runtime"),
                "legacy_runtime_per_update_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_update"),
                "legacy_runtime_per_step_plot": build_plot_path(plot_dir, plot_tag, "runtime_per_step"),
            },
        )
        plot_cost_profile(
            task_label,
            results,
            plot_dir=plot_dir,
            plot_tag=plot_tag,
            show=False,
        )


# End of helpers

