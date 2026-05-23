"""Shared data loading, scanning, training, and reporting utilities for CNN tasks."""

# [Module Guide]
# - Imports And Dependencies: line 27
# - Runtime Setup And Shared Configuration: line 54
# - Functions And Task Logic: line 96
# - Classes And Data Containers: line 622
# - Class `_RSSSampler`: line 624
# - Class `SimpleCNNEncoder`: line 3817
# - Class `TorchCOLAConvRNN`: line 3867
# - Class `TorchEPropConvRNN`: line 4540
# - Class `TorchUOROConvRNN`: line 4776
# - Class `TorchSnApConvRNN`: line 5125
# - Class `TorchBPTTConvRNN`: line 5353
# - Class `ClassOracleBuffer`: line 5601
# - Class `OracleBufferStore`: line 5664
# - Class `FPTTRegularizer`: line 5699
# - Class `StrictFPTTConvClassifier`: line 5758
# - Function `train_batches`: line 6162
# - Function `evaluate_classifier_final_step`: line 6240
# - Function `scan_gains_classification`: line 6308
# - Function `run_classification_task`: line 6461
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import argparse
import csv
import importlib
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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.nn.utils import clip_grad_norm_

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cola.critical_gain import (
    estimate_conv_gain_from_two_point_logfit,
    estimate_conv_gain_from_unit_lyapunov,
    estimate_gain_from_lyapunov_scan,
)
from cola.gain_selection import select_gain_scan_candidate
from cola.monitoring import TensorBoardLogger
from cola.models.cnn import build_cnn_cola_rule
from cola.task_models import TorchAutoDiffCOLAConvRNN
from compare.modes import add_operational_mode_args, resolve_gain_init_mode, resolve_run_mode


# High-level layout:
# 1) Shared utilities, statistics, and plotting: resolve_device / build_time_weights / plot_*.
# 2) Data loaders for MNIST/Fashion/CIFAR/DVS: load_mnist_images / load_cifar10_images / load_dvs_cifar10_images.
# 3) Model definitions: SimpleCNNEncoder / TorchCOLAConvRNN / TorchEPropConvRNN / TorchBPTTConvRNN / StrictFPTTConvClassifier.
# 4) Lyapunov analysis, training, evaluation, scanning, and task entrypoints: build_lyapunov_driver / train_batches / evaluate_* / scan_gains_* / run_classification_task.

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT_ENV_KEYS = ("COLA_DATA_ROOT", "AUTODL_DATA_ROOT", "DATA_ROOT")
FPTT_PARTS = 10
FPTT_ORACLE_MOMENTUM = 1.0
FPTT_LAMBDA = 1.0
FPTT_WARMUP_EPOCHS = 20
EPROP_FEEDBACK = "symmetric"
EPROP_SEED = 1234
UORO_EPSILON_PERTURBATION = 1e-7
UORO_EPSILON_STABILITY = 1e-7
SNAP_LEVEL = 1
LYAPUNOV_MIN_STEPS = 50

# Shared defaults reused across FPTT, E-Prop, and stability scans.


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
    if token in {"bptt"}:
        return "bptt"
    if token in {"eprop"}:
        return "eprop"
    if token in {"fptt"}:
        return "fptt"
    if token in {"uoro"}:
        return "uoro"
    if token in {"snap", "snap1"}:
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


def _read_aedat_header_info(read_aedat_header_from_file_fn: Any, aedat_path: Path) -> Tuple[Any, Any]:
    header = read_aedat_header_from_file_fn(str(aedat_path))
    if not isinstance(header, (tuple, list)) or len(header) < 2:
        raise RuntimeError(f"Unexpected aedat header format for '{aedat_path}'.")
    return header[0], header[1]


def _parse_raw_ibm_dvs_events(
    aedat_path: Path,
    *,
    dtype: np.dtype,
    read_aedat_header_from_file_fn: Any,
    get_aer_events_from_file_fn: Any,
) -> np.ndarray:
    if not aedat_path.exists():
        raise FileNotFoundError(f"Missing aedat file: '{aedat_path}'.")
    data_version, data_start = _read_aedat_header_info(read_aedat_header_from_file_fn, aedat_path)
    parsed = get_aer_events_from_file_fn(str(aedat_path), data_version, data_start)
    all_addr = np.asarray(parsed["address"], dtype=np.uint32)
    t = np.asarray(parsed["timeStamp"], dtype=np.int64)

    # IBM DVS Gesture bit layout.
    x = ((all_addr >> 17) & 0x00001FFF).astype(np.int16, copy=False)
    y = ((all_addr >> 2) & 0x00001FFF).astype(np.int16, copy=False)
    p = ((all_addr >> 1) & 0x00000001).astype(np.bool_, copy=False)

    valid = (x >= 0) & (x < 128) & (y >= 0) & (y < 128)
    x = x[valid]
    y = y[valid]
    p = p[valid]
    t = t[valid]

    events = np.empty(int(x.shape[0]), dtype=dtype)
    events["x"] = x
    events["y"] = y
    events["p"] = p
    events["t"] = t
    event_times = np.asarray(events["t"], dtype=np.int64)
    if events.shape[0] > 1 and np.any(np.diff(event_times) < 0):
        order = np.argsort(events["t"], kind="stable")
        events = events[order]
    return events


def _parse_raw_dvs128_events(
    aedat_path: Path,
    *,
    dtype: np.dtype,
    read_aedat_header_from_file_fn: Any,
    get_aer_events_from_file_fn: Any,
) -> np.ndarray:
    if not aedat_path.exists():
        raise FileNotFoundError(f"Missing aedat file: '{aedat_path}'.")
    data_version, data_start = _read_aedat_header_info(read_aedat_header_from_file_fn, aedat_path)
    parsed = get_aer_events_from_file_fn(str(aedat_path), data_version, data_start)
    all_addr = np.asarray(parsed["address"], dtype=np.uint32)
    t = np.asarray(parsed["timeStamp"], dtype=np.uint64)

    # DVS128/CIFAR10-DVS bit layout.
    x = ((all_addr >> 8) & 0x007F).astype(np.uint16, copy=False)
    y = ((all_addr >> 1) & 0x007F).astype(np.uint16, copy=False)
    p = (all_addr & 0x1).astype(np.bool_, copy=False)

    valid = (x < 128) & (y < 128)
    x = x[valid]
    y = y[valid]
    p = p[valid]
    t = t[valid]

    events = np.empty(int(t.shape[0]), dtype=dtype)
    events["t"] = t
    events["x"] = x
    events["y"] = y
    events["p"] = p
    event_times = np.asarray(events["t"], dtype=np.int64)
    if events.shape[0] > 1 and np.any(np.diff(event_times) < 0):
        order = np.argsort(events["t"], kind="stable")
        events = events[order]
    return events


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is None:
        return DEFAULT_DEVICE
    return torch.device(device)


def to_tensor(
    array: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(array, dtype=dtype, device=device)


def softmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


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
    indices = np.arange(inputs.shape[0])
    rng.shuffle(indices)
    for start_idx in range(0, inputs.shape[0], batch_size):
        batch_indices = indices[start_idx : start_idx + batch_size]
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
    train_data: np.ndarray,
    test_data: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    mean = float(np.mean(train_data))
    std = float(np.std(train_data)) + 1e-7
    return (train_data - mean) / std, (test_data - mean) / std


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


def available_physical_memory_bytes() -> int | None:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullAvailPhys)
    except Exception:
        return None


def build_time_weights(time_steps: int, mode: str | None, min_weight: float = 0.05) -> np.ndarray | None:
    if mode is None:
        return None
    mode = mode.lower()
    if mode == "none":
        return None
    time_steps = max(1, int(time_steps))
    min_weight = float(max(min_weight, 1e-4))
    if mode in {"final", "last"}:
        weights = np.zeros(time_steps, dtype=np.float32)
        weights[-1] = 1.0
        return weights
    if mode in {"late", "linear"}:
        return np.linspace(min_weight, 1.0, time_steps, dtype=np.float32)
    raise ValueError(f"Unknown time-weighting mode: {mode}")


def build_label_step_weights(
    time_steps: int,
    step_label_mode: str | None,
    time_weighting: str | None,
) -> np.ndarray | None:
    mode = str(step_label_mode or "final").lower()
    if mode in {"final", "last"}:
        weights = np.zeros(time_steps, dtype=np.float32)
        weights[-1] = 1.0
        return weights
    return build_time_weights(time_steps, time_weighting)


def clip_gradients(grads: List[torch.Tensor], max_norm: float) -> List[torch.Tensor]:
    if max_norm <= 0:
        return grads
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


def _count_elements(value: Any) -> int:
    if value is None:
        return 0
    if torch.is_tensor(value):
        return int(value.numel())
    return int(np.asarray(value).size)


def count_model_parameters(model: Any) -> int:
    if isinstance(model, nn.Module):
        return int(sum(p.numel() for p in model.parameters()))
    total = 0
    for name in ("W_hh", "W_xh", "b_h", "W_hy", "b_y"):
        if hasattr(model, name):
            total += _count_elements(getattr(model, name))
    if hasattr(model, "encoder"):
        total += int(sum(p.numel() for p in model.encoder.parameters()))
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
    if isinstance(model, (TorchCOLAConvRNN, TorchEPropConvRNN, TorchUOROConvRNN, TorchSnApConvRNN)):
        return time_steps
    if isinstance(model, StrictFPTTConvClassifier):
        parts = getattr(model, "parts", FPTT_PARTS)
        return len(build_chunk_schedule(time_steps, parts))
    if isinstance(model, TorchBPTTConvRNN):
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
    inputs = ensure_channels_last_4d(inputs, bool(getattr(model, "use_channels_last", False)))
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
        if hasattr(model, "train_batch_noloss"):
            model.train_batch_noloss(inputs, targets, None)
            return
        if hasattr(model, "train_batch"):
            model.train_batch(inputs, targets, None)
            return
        if hasattr(model, "run_one_cycle_and_update_directly"):
            model.run_one_cycle_and_update_directly(inputs, targets)
            return
        raise AttributeError(f"Model {type(model).__name__} does not expose a supported training step for profiling.")

    prev_use_oracle: bool | None = None
    if hasattr(model, "use_oracle"):
        prev_use_oracle = bool(getattr(model, "use_oracle"))
        setattr(model, "use_oracle", False)

    use_cuda = bool(torch.cuda.is_available()) and getattr(device, "type", "") == "cuda"
    activities: List[ProfilerActivity] = [ProfilerActivity.CPU]
    if use_cuda:
        activities.append(ProfilerActivity.CUDA)

    sampler: _RSSSampler | None = None
    peak_cuda_bytes = 0
    delta_cuda_bytes = 0
    peak_cuda_reserved_bytes = 0
    delta_cuda_reserved_bytes = 0
    peak_cpu_alloc_delta_bytes = 0
    try:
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
    finally:
        if prev_use_oracle is not None:
            setattr(model, "use_oracle", prev_use_oracle)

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


def configure_channels_last(args: Any | None = None) -> bool:
    enabled = False
    if args is not None:
        enabled = bool(getattr(args, "channels_last", False))
    env_flag = str(os.environ.get("COLA_CHANNELS_LAST", "")).strip().lower()
    if env_flag:
        enabled = env_flag in {"1", "true", "yes", "on"}
    return bool(enabled and torch.cuda.is_available())


def ensure_channels_last_4d(tensor: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled or not torch.is_tensor(tensor) or tensor.ndim != 4:
        return tensor
    if tensor.is_contiguous(memory_format=torch.channels_last):
        return tensor
    return tensor.contiguous(memory_format=torch.channels_last)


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
        print(f"[PLOT] Saved runtime-per-update plot to {per_update_path}")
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
        print(f"[PLOT] Saved runtime-per-step plot to {per_step_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    flops_per_step = [results[name].get("update_flops_per_step") for name in names]
    flops_per_update = [results[name].get("update_flops_per_update") for name in names]
    mem_delta_cuda = [results[name].get("update_peak_cuda_delta_bytes") for name in names]
    mem_delta_cpu = [results[name].get("update_peak_cpu_alloc_delta_bytes") for name in names]
    mem_delta_rss = [results[name].get("update_peak_rss_delta_bytes") for name in names]
    has_cuda_mem = any((v is not None and float(v) > 0.0) for v in mem_delta_cuda)
    has_cpu_mem = any((v is not None and float(v) > 0.0) for v in mem_delta_cpu)
    if has_cuda_mem:
        mem_delta = mem_delta_cuda
        mem_label = "Peak CUDA 螖"
    elif has_cpu_mem:
        mem_delta = mem_delta_cpu
        mem_label = "Peak CPU alloc 螖"
    else:
        mem_delta = mem_delta_rss
        mem_label = "Peak RSS 螖"

    has_flops_per_step = any(v is not None for v in flops_per_step)
    has_flops_per_update = any(v is not None for v in flops_per_update)
    has_mem_delta = any(v is not None for v in mem_delta)

    def _scale_flops(values: np.ndarray) -> Tuple[np.ndarray, str]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return values, "FLOPs"
        max_val = float(np.max(finite))
        if max_val < 1e6:
            return values, "FLOPs"
        if max_val < 1e9:
            return values / 1e6, "MFLOPs"
        if max_val < 1e12:
            return values / 1e9, "GFLOPs"
        return values / 1e12, "TFLOPs"

    def _scale_bytes(values: np.ndarray) -> Tuple[np.ndarray, str]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return values, "B"
        max_val = float(np.max(finite))
        if max_val < 1024.0:
            return values, "B"
        if max_val < 1024.0**2:
            return values / 1024.0, "KB"
        if max_val < 1024.0**3:
            return values / (1024.0**2), "MB"
        return values / (1024.0**3), "GB"

    if has_flops_per_step:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        flops_arr = np.array([float(v) if v is not None else float("nan") for v in flops_per_step])
        scaled_vals, unit = _scale_flops(flops_arr)
        scaled_vals = np.nan_to_num(scaled_vals, nan=0.0)
        ax.bar(x, scaled_vals, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        for xi, raw, scaled in zip(x, flops_arr, scaled_vals):
            label = "n/a" if not np.isfinite(raw) else f"{scaled:.2f}{unit}"
            y = 0.0 if not np.isfinite(raw) else scaled
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(f"FLOPs per step ({unit})")
        ax.set_title(f"{task_label}: Update Compute per Step (profiled)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        flops_path = build_plot_path(plot_dir, plot_tag, "update_flops_per_step")
        _save_figure(fig, flops_path)
        print(f"[PLOT] Saved update FLOPs-per-step plot to {flops_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_flops_per_update:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        flops_arr = np.array([float(v) if v is not None else float("nan") for v in flops_per_update])
        scaled_vals, unit = _scale_flops(flops_arr)
        scaled_vals = np.nan_to_num(scaled_vals, nan=0.0)
        ax.bar(x, scaled_vals, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        for xi, raw, scaled in zip(x, flops_arr, scaled_vals):
            label = "n/a" if not np.isfinite(raw) else f"{scaled:.2f}{unit}"
            y = 0.0 if not np.isfinite(raw) else scaled
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(f"FLOPs per update ({unit})")
        ax.set_title(f"{task_label}: Update Compute per Weight-Update (profiled)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        flops_path = build_plot_path(plot_dir, plot_tag, "update_flops_per_update")
        _save_figure(fig, flops_path)
        print(f"[PLOT] Saved update FLOPs-per-update plot to {flops_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_mem_delta:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        mem_arr = np.array([float(v) if v is not None else float("nan") for v in mem_delta])
        scaled_vals, unit = _scale_bytes(mem_arr)
        scaled_vals = np.nan_to_num(scaled_vals, nan=0.0)
        ax.bar(x, scaled_vals, color=colors, edgecolor="black", linewidth=0.3, zorder=3)
        for xi, raw, scaled in zip(x, mem_arr, scaled_vals):
            label = "n/a" if not np.isfinite(raw) else f"{scaled:.2f}{unit}"
            y = 0.0 if not np.isfinite(raw) else scaled
            ax.text(xi, y, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(f"{mem_label} ({unit})")
        ax.set_title(f"{task_label}: Update Peak Memory (RSS delta, profiled)", fontsize=12, fontweight="normal")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7, zorder=0)
        mem_path = build_plot_path(plot_dir, plot_tag, "update_memory_peak")
        _save_figure(fig, mem_path)
        print(f"[PLOT] Saved update memory plot to {mem_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    if has_mem_delta and (has_flops_per_step or has_flops_per_update):
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        mem_arr = np.array([float(v) if v is not None else float("nan") for v in mem_delta])
        flops_arr = (
            np.array([float(v) if v is not None else float("nan") for v in flops_per_step])
            if has_flops_per_step
            else np.array([float(v) if v is not None else float("nan") for v in flops_per_update])
        )
        mem_scaled, mem_unit = _scale_bytes(mem_arr)
        flops_scaled, flops_unit = _scale_flops(flops_arr)
        for idx, name in enumerate(names):
            if not np.isfinite(mem_scaled[idx]) or not np.isfinite(flops_scaled[idx]):
                continue
            marker_size = 80.0
            metric_val = results[name].get("metric")
            try:
                metric_float = float(metric_val) if metric_val is not None else None
            except Exception:
                metric_float = None
            if metric_float is not None and 0.0 <= metric_float <= 1.0:
                marker_size = 80.0 + 420.0 * metric_float
            ax.scatter(
                mem_scaled[idx],
                flops_scaled[idx],
                s=marker_size,
                color=colors[idx],
                edgecolor="black",
                linewidth=0.3,
                zorder=4,
            )
            ax.text(
                mem_scaled[idx],
                flops_scaled[idx],
                f" {name}",
                fontsize=9,
                ha="left",
                va="center",
            )
        ax.set_xlabel(f"{mem_label} ({mem_unit})")
        y_label = "FLOPs per step" if has_flops_per_step else "FLOPs per update"
        ax.set_ylabel(f"{y_label} ({flops_unit})")
        ax.set_title(f"{task_label}: Update Cost Tradeoff (profiled)", fontsize=12, fontweight="normal")
        ax.grid(True, linestyle=":", linewidth=0.7, zorder=0)
        tradeoff_path = build_plot_path(plot_dir, plot_tag, "update_tradeoff")
        _save_figure(fig, tradeoff_path)
        print(f"[PLOT] Saved update tradeoff plot to {tradeoff_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


def plot_classification_predictions(
    task_label: str,
    model: Any,
    images: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    plot_dir: Path,
    plot_tag: str,
    show: bool,
    max_samples: int = 12,
    seed: int = 1234,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[PLOT] Skipping prediction plot: matplotlib unavailable ({exc}).")
        return
    if images is None or images.shape[0] == 0:
        print("[PLOT] Skipping prediction plot: empty dataset.")
        return

    rng = np.random.default_rng(seed)
    total = int(images.shape[0])
    sample_count = min(int(max_samples), total)
    if sample_count <= 0:
        print("[PLOT] Skipping prediction plot: no samples requested.")
        return
    if total == sample_count:
        indices = np.arange(total)
    else:
        indices = rng.choice(total, size=sample_count, replace=False)

    if torch.is_tensor(images):
        idx_tensor = torch.as_tensor(indices, device=images.device)
        sample_images = images[idx_tensor]
    else:
        sample_images = images[indices]
    if torch.is_tensor(labels):
        label_arr = labels.detach().cpu().numpy()
    else:
        label_arr = np.asarray(labels)
    sample_labels = label_arr[indices]

    preds = predict_classifier_final_step(model, sample_images, batch_size=min(128, sample_count))

    ncols = min(4, sample_count)
    nrows = int(math.ceil(sample_count / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.4 * nrows), constrained_layout=True)
    axes = np.array(axes).reshape(nrows, ncols)
    for idx, ax in enumerate(axes.flat):
        if idx >= sample_count:
            ax.axis("off")
            continue
        img = sample_images[idx]
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()
        if img.ndim != 3:
            ax.axis("off")
            continue
        channels = int(img.shape[0])
        if channels == 1:
            frame = img[0]
            cmap = "gray"
        elif channels == 3:
            frame = np.transpose(img, (1, 2, 0))
            cmap = None
        else:
            frame = np.mean(img, axis=0)
            cmap = "gray"
        vmin = float(np.min(frame))
        vmax = float(np.max(frame))
        if vmax > vmin:
            frame = (frame - vmin) / (vmax - vmin)
        ax.imshow(frame, cmap=cmap, interpolation="nearest")
        true_label = int(sample_labels[idx])
        pred_label = int(preds[idx]) if idx < len(preds) else -1
        ok = true_label == pred_label
        color = "green" if ok else "crimson"
        ax.set_title(f"t:{true_label} p:{pred_label}", color=color, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"{task_label}: COLA Predictions", fontsize=12, fontweight="normal")
    plot_path = build_plot_path(plot_dir, plot_tag, "pred_local_rule")
    _save_figure(fig, plot_path)
    print(f"[PLOT] Saved COLA prediction plot to {plot_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_channel_list(value: str | None, default: Tuple[int, int]) -> Tuple[int, int]:
    if not value:
        return default
    parts = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(parts) != 2:
        raise ValueError("enc_channels must have two comma-separated integers, e.g. '16,32'")
    return int(parts[0]), int(parts[1])


MNIST_NPZ = "mnist.npz"
FASHION_MNIST_NPZ = "fashion-mnist.npz"
FASHION_MNIST_NPZ_ALT = "fashion_mnist.npz"


def load_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    npz_path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_paths: List[Path] = []
    if npz_path is not None:
        candidate_paths.append(Path(npz_path))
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

    train_images = train_images[:, None, :, :]
    test_images = test_images[:, None, :, :]

    return train_images, train_labels.astype(np.int64), test_images, test_labels.astype(np.int64)


def load_fashion_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    npz_path: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_paths: List[Path] = []
    if npz_path is not None:
        candidate_paths.append(Path(npz_path))
    candidate_paths.append(Path(FASHION_MNIST_NPZ))
    candidate_paths.append(Path(FASHION_MNIST_NPZ_ALT))
    candidate_paths.append(Path.home() / ".keras" / "datasets" / FASHION_MNIST_NPZ)
    candidate_paths.append(Path.home() / ".keras" / "datasets" / FASHION_MNIST_NPZ_ALT)

    dataset = None
    for path in candidate_paths:
        if path.exists():
            with np.load(path) as npz_data:
                x_train = npz_data["x_train"]
                y_train = npz_data["y_train"]
                x_test = npz_data["x_test"]
                y_test = npz_data["y_test"]
            dataset = ((x_train, y_train), (x_test, y_test))
            print(f"Loaded Fashion MNIST data from '{path}'.")
            break

    if dataset is None:
        try:
            from torchvision.datasets import FashionMNIST  # type: ignore
            train_set = FashionMNIST(root="./data", train=True, download=True)
            test_set = FashionMNIST(root="./data", train=False, download=True)
            dataset = (
                (np.array(train_set.data), np.array(train_set.targets)),
                (np.array(test_set.data), np.array(test_set.targets)),
            )
            print("Loaded Fashion MNIST data via torchvision.datasets.FashionMNIST.")
        except Exception:
            try:
                from tensorflow.keras.datasets import fashion_mnist  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "Fashion MNIST dataset not found locally and TensorFlow is unavailable. "
                    "Place 'fashion-mnist.npz' next to this script or install tensorflow."
                ) from exc
            dataset = fashion_mnist.load_data()
            print("Loaded Fashion MNIST data via tensorflow.keras.datasets.fashion_mnist.")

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

    train_images = train_images[:, None, :, :]
    test_images = test_images[:, None, :, :]

    return train_images, train_labels.astype(np.int64), test_images, test_labels.astype(np.int64)


def load_permuted_mnist_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
    permute_seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_images, train_labels, test_images, test_labels = load_mnist_images(
        train_limit=train_limit, test_limit=test_limit
    )
    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(28 * 28)
    train_flat = train_images.reshape(train_images.shape[0], -1)[:, perm]
    test_flat = test_images.reshape(test_images.shape[0], -1)[:, perm]
    train_images = train_flat.reshape(-1, 1, 28, 28)
    test_images = test_flat.reshape(-1, 1, 28, 28)
    return train_images, train_labels, test_images, test_labels


def load_cifar10_images(
    train_limit: int | None = None,
    test_limit: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = None
    try:
        from torchvision.datasets import CIFAR10  # type: ignore
        train_set = CIFAR10(root="./data", train=True, download=True)
        test_set = CIFAR10(root="./data", train=False, download=True)
        dataset = (train_set.data, np.array(train_set.targets), test_set.data, np.array(test_set.targets))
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

    x_train = np.transpose(x_train, (0, 3, 1, 2))
    x_test = np.transpose(x_test, (0, 3, 1, 2))

    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def load_dvs_gesture_images(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
    time_bins: int = 20,
    spatial_downsample: int = 1,
    use_polarity: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    default_root = root or str(
        _resolve_data_root(
            "dvs_gesture",
            ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture"],
        )
    )
    candidate = npz_path or os.path.join(default_root, "dvs_gesture.npz")
    if not os.path.exists(candidate):
        if not auto_download:
            raise RuntimeError(
                "DVS-Gesture npz not found. Provide a preprocessed file via --gesture-npz.\n"
                "Expected keys: x_train/y_train/x_test/y_test (preferred) or train_inputs/train_labels."
            )
        _prepare_dvs_gesture_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            spatial_downsample=spatial_downsample,
            use_polarity=use_polarity,
            train_limit=train_limit,
            test_limit=test_limit,
        )
    expected_channels = int(max(1, int(time_bins))) * (2 if use_polarity else 1)
    spatial_downsample = max(1, int(spatial_downsample))

    def _load_npz_arrays(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        data = np.load(path)
        x_train = data.get("x_train", data.get("train_inputs"))
        y_train = data.get("y_train", data.get("train_labels"))
        x_test = data.get("x_test", data.get("test_inputs"))
        y_test = data.get("y_test", data.get("test_labels"))
        if x_train is None or y_train is None or x_test is None or y_test is None:
            raise RuntimeError("DVS-Gesture npz missing required arrays.")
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
    if file_time_bins is not None and int(file_time_bins) != int(time_bins):
        mismatch.append(f"time_bins(file={file_time_bins}, req={int(time_bins)})")
    file_use_polarity = meta.get("use_polarity")
    if file_use_polarity is not None and bool(file_use_polarity) != bool(use_polarity):
        mismatch.append(f"use_polarity(file={file_use_polarity}, req={bool(use_polarity)})")
    file_spatial_downsample = meta.get("spatial_downsample")
    if file_spatial_downsample is not None and int(file_spatial_downsample) != spatial_downsample:
        mismatch.append(f"spatial_downsample(file={file_spatial_downsample}, req={spatial_downsample})")
    if file_spatial_downsample is None and spatial_downsample != 1:
        mismatch.append("spatial_downsample(file=unknown, req!=1)")

    def _infer_channels(arr: np.ndarray) -> int | None:
        if arr.ndim == 4:
            return int(arr.shape[1])
        if arr.ndim == 5:
            # (N, T, H, W, C) or (N, T, C, H, W)
            if arr.shape[-1] <= 4 and arr.shape[2] > 4 and arr.shape[3] > 4:
                return int(arr.shape[1]) * int(arr.shape[-1])
            if arr.shape[2] <= 4 and arr.shape[3] > 4 and arr.shape[4] > 4:
                return int(arr.shape[1]) * int(arr.shape[2])
            if arr.shape[2] in (1, 2, 3, 4):
                return int(arr.shape[1]) * int(arr.shape[2])
            if arr.shape[-1] in (1, 2, 3, 4):
                return int(arr.shape[1]) * int(arr.shape[-1])
            return int(arr.shape[1]) * int(arr.shape[-1])
        return None

    inferred_channels = _infer_channels(x_train)
    if inferred_channels is not None and inferred_channels != expected_channels:
        mismatch.append(f"channels(file={inferred_channels}, exp={expected_channels})")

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

    if file_time_bins is None and inferred_channels is not None and inferred_channels != expected_channels:
        mismatch.append("legacy_npz_incompatible")
    if train_limit is None and int(x_train.shape[0]) < 500:
        mismatch.append(f"train_samples(file={int(x_train.shape[0])}, req>=500)")
    if test_limit is None and int(x_test.shape[0]) < 50:
        mismatch.append(f"test_samples(file={int(x_test.shape[0])}, req>=50)")

    if mismatch and auto_download:
        print(f"[DVS] Cached DVS-Gesture npz incompatible ({', '.join(mismatch)}). Rebuilding: {candidate}")
        _prepare_dvs_gesture_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            spatial_downsample=spatial_downsample,
            use_polarity=use_polarity,
            train_limit=train_limit,
            test_limit=test_limit,
        )
        x_train, y_train, x_test, y_test, meta = _load_npz_arrays(candidate)
        inferred_channels = _infer_channels(x_train)
        if inferred_channels is not None and inferred_channels != expected_channels:
            raise RuntimeError(
                "DVS-Gesture preparation produced unexpected channel count. "
                f"Expected {expected_channels}, got {inferred_channels}. Path: {candidate}"
            )

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    try:
        x_train = _dvs_to_channels(x_train)
        x_test = _dvs_to_channels(x_test)
        x_train, x_test = normalize_train_test(x_train, x_test)
    except MemoryError as exc:
        n_train = int(getattr(x_train, "shape", (0,))[0])
        ch = int(expected_channels)
        h = int(getattr(x_train, "shape", (0, 0, 0, 0))[2]) if getattr(x_train, "ndim", 0) == 4 else 128
        w = int(getattr(x_train, "shape", (0, 0, 0, 0))[3]) if getattr(x_train, "ndim", 0) == 4 else 128
        approx_gb = (n_train * ch * h * w * 4) / (1024**3)
        avail = available_physical_memory_bytes()
        avail_gb = None if avail is None else (avail / (1024**3))
        hint = ""
        if avail_gb is not None:
            hint = f" (available RAM ~{avail_gb:.1f} GiB)"
        raise RuntimeError(
            "Out of RAM while materializing DVS-Gesture frames as float32. "
            f"Requested ~{approx_gb:.1f} GiB for x_train alone{hint}. "
            "Fix: reduce memory by using --gesture-spatial-downsample 4 (32x32), "
            "or --gesture-no-polarity, or smaller --gesture-time-bins, or set --train-limit/--test-limit, "
            "or run on a machine with more RAM."
        ) from exc
    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def _dvs_to_channels(data: np.ndarray) -> np.ndarray:
    if data.ndim == 4:
        n, t, h, w = data.shape
        return data.reshape(n, t, h, w).astype(np.float32)
    if data.ndim == 5:
        # Support both (N, T, H, W, C) and (N, T, C, H, W).
        n, t, a, b, c = data.shape
        if c <= 4 and a > 4 and b > 4:
            # (N, T, H, W, C) -> (N, T, C, H, W)
            data = np.transpose(data, (0, 1, 4, 2, 3))
            n, t, ch, h, w = data.shape
            return data.reshape(n, t * ch, h, w).astype(np.float32)
        if a <= 4 and b > 4 and c > 4:
            # (N, T, C, H, W)
            n, t, ch, h, w = data.shape
            return data.reshape(n, t * ch, h, w).astype(np.float32)
        # Fallback: assume last dim is channels/polarity.
        n, t, h, w, ch = data.shape
        return data.reshape(n, t * ch, h, w).astype(np.float32)
    raise ValueError(f"Unsupported DVS data shape: {data.shape}")


def load_dvs_cifar10_images(
    npz_path: str | None,
    train_limit: int | None,
    test_limit: int | None,
    auto_download: bool = True,
    root: str | None = None,
    time_bins: int = 10,
    spatial_downsample: int = 1,
    use_polarity: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    default_root = root or str(
        _resolve_data_root(
            "dvs_cifar10",
            ["dvs_cifar10", "dvscifar10", "dvs_cifar", "dvscifar", "cifar10dvs"],
        )
    )
    candidate = npz_path or os.path.join(default_root, "dvs_cifar10.npz")
    if not os.path.exists(candidate):
        if not auto_download:
            raise RuntimeError(
                "DVS-CIFAR10 npz not found. Provide a preprocessed file via --dvs-npz.\n"
                "Expected keys: x_train/y_train/x_test/y_test (preferred) or train_inputs/train_labels."
            )
        _prepare_dvs_cifar10_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            spatial_downsample=spatial_downsample,
            use_polarity=use_polarity,
            train_limit=train_limit,
            test_limit=test_limit,
        )
    expected_channels = int(max(1, int(time_bins))) * (2 if use_polarity else 1)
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
    if file_time_bins is not None and int(file_time_bins) != int(time_bins):
        mismatch.append(f"time_bins(file={file_time_bins}, req={int(time_bins)})")
    file_use_polarity = meta.get("use_polarity")
    if file_use_polarity is not None and bool(file_use_polarity) != bool(use_polarity):
        mismatch.append(f"use_polarity(file={file_use_polarity}, req={bool(use_polarity)})")
    file_spatial_downsample = meta.get("spatial_downsample")
    if file_spatial_downsample is not None and int(file_spatial_downsample) != spatial_downsample:
        mismatch.append(f"spatial_downsample(file={file_spatial_downsample}, req={spatial_downsample})")
    if file_spatial_downsample is None and spatial_downsample != 1:
        mismatch.append("spatial_downsample(file=unknown, req!=1)")

    def _infer_channels(arr: np.ndarray) -> int | None:
        if arr.ndim == 4:
            return int(arr.shape[1])
        if arr.ndim == 5:
            # (N, T, H, W, C) or (N, T, C, H, W)
            if arr.shape[-1] <= 4 and arr.shape[2] > 4 and arr.shape[3] > 4:
                return int(arr.shape[1]) * int(arr.shape[-1])
            if arr.shape[2] <= 4 and arr.shape[3] > 4 and arr.shape[4] > 4:
                return int(arr.shape[1]) * int(arr.shape[2])
            if arr.shape[2] in (1, 2, 3, 4):
                return int(arr.shape[1]) * int(arr.shape[2])
            if arr.shape[-1] in (1, 2, 3, 4):
                return int(arr.shape[1]) * int(arr.shape[-1])
            return int(arr.shape[1]) * int(arr.shape[-1])
        return None

    inferred_channels = _infer_channels(x_train)
    if inferred_channels is not None and inferred_channels != expected_channels:
        mismatch.append(f"channels(file={inferred_channels}, exp={expected_channels})")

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

    if file_time_bins is None and inferred_channels is not None and inferred_channels != expected_channels:
        mismatch.append("legacy_npz_incompatible")
    if train_limit is None and int(x_train.shape[0]) < 1000:
        mismatch.append(f"train_samples(file={int(x_train.shape[0])}, req>=1000)")
    if test_limit is None and int(x_test.shape[0]) < 100:
        mismatch.append(f"test_samples(file={int(x_test.shape[0])}, req>=100)")

    if mismatch and auto_download:
        print(f"[DVS] Cached DVS-CIFAR10 npz incompatible ({', '.join(mismatch)}). Rebuilding: {candidate}")
        _prepare_dvs_cifar10_npz(
            candidate,
            root=root,
            time_bins=time_bins,
            spatial_downsample=spatial_downsample,
            use_polarity=use_polarity,
            train_limit=train_limit,
            test_limit=test_limit,
        )
        x_train, y_train, x_test, y_test, meta = _load_npz_arrays(candidate)
        inferred_channels = _infer_channels(x_train)
        if inferred_channels is not None and inferred_channels != expected_channels:
            raise RuntimeError(
                "DVS-CIFAR10 preparation produced unexpected channel count. "
                f"Expected {expected_channels}, got {inferred_channels}. Path: {candidate}"
            )

    if train_limit is not None:
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]

    try:
        x_train = _dvs_to_channels(x_train)
        x_test = _dvs_to_channels(x_test)
        x_train, x_test = normalize_train_test(x_train, x_test)
    except MemoryError as exc:
        n_train = int(getattr(x_train, "shape", (0,))[0])
        ch = int(expected_channels)
        h = int(getattr(x_train, "shape", (0, 0, 0, 0))[2]) if getattr(x_train, "ndim", 0) == 4 else 128
        w = int(getattr(x_train, "shape", (0, 0, 0, 0))[3]) if getattr(x_train, "ndim", 0) == 4 else 128
        approx_gb = (n_train * ch * h * w * 4) / (1024**3)
        avail = available_physical_memory_bytes()
        avail_gb = None if avail is None else (avail / (1024**3))
        hint = ""
        if avail_gb is not None:
            hint = f" (available RAM ~{avail_gb:.1f} GiB)"
        raise RuntimeError(
            "Out of RAM while materializing DVS-CIFAR10 frames as float32. "
            f"Requested ~{approx_gb:.1f} GiB for x_train alone{hint}. "
            "Fix: reduce memory by using --dvs-spatial-downsample 4 (32x32), "
            "or --dvs-no-polarity, or smaller --dvs-time-bins, or set --train-limit/--test-limit, "
            "or run on a machine with more RAM."
        ) from exc
    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def _prepare_dvs_cifar10_npz(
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
    import inspect
    import shutil

    if not ensure_python_package("tonic"):
        raise RuntimeError(
            "Auto-download for DVS-CIFAR10 requires the tonic package.\n"
            "Install it with: pip install tonic"
        )
    import tonic.datasets as tonic_datasets  # type: ignore
    from tonic.io import get_aer_events_from_file, read_aedat4, read_aedat_header_from_file  # type: ignore
    from tonic.download_utils import extract_archive  # type: ignore
    from tonic.transforms import ToFrame  # type: ignore
    if not ensure_python_package("aedat"):
        raise RuntimeError(
            "DVS-CIFAR10 .aedat4 parsing requires the aedat package.\n"
            "Install it with: pip install aedat"
        )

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
                events.dtype.names = ["t", "x", "y", "p"]
            else:
                events = _parse_raw_dvs128_events(
                    path,
                    dtype=getattr(dataset_cls, "dtype", np.dtype([("t", np.uint64), ("x", np.uint16), ("y", np.uint16), ("p", bool)])),
                    read_aedat_header_from_file_fn=read_aedat_header_from_file,
                    get_aer_events_from_file_fn=get_aer_events_from_file,
                )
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

        first_frames, first_label = dataset[int(indices[0])]
        first_frames = downsample_frames(maybe_merge_polarity(first_frames))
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


def _prepare_dvs_gesture_npz(
    npz_path: str,
    root: str | None = None,
    time_bins: int = 20,
    spatial_downsample: int = 1,
    use_polarity: bool = True,
    train_limit: int | None = None,
    test_limit: int | None = None,
    compress: bool = True,
) -> str:
    time_bins = max(1, int(time_bins))
    spatial_downsample = max(1, int(spatial_downsample))
    import inspect
    import shutil

    if not ensure_python_package("tonic"):
        raise RuntimeError(
            "Auto-download for DVS-Gesture requires the tonic package.\n"
            "Install it with: pip install tonic"
        )

    import tonic.datasets as tonic_datasets  # type: ignore
    from tonic.io import get_aer_events_from_file, read_aedat_header_from_file  # type: ignore
    from tonic.download_utils import extract_archive  # type: ignore
    from tonic.transforms import ToFrame  # type: ignore

    root_dir = root or str(
        _resolve_data_root(
            "dvs_gesture",
            ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture"],
        )
    )
    os.makedirs(root_dir, exist_ok=True)
    out_dir = os.path.dirname(npz_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dataset_cls = None
    for name in ("DVSGesture", "dvsgesture"):
        candidate = getattr(tonic_datasets, name, None)
        if candidate is not None:
            dataset_cls = candidate
            break
    if dataset_cls is None:
        raise RuntimeError(
            "Could not find DVS-Gesture dataset in tonic.datasets. "
            "Try upgrading tonic: pip install -U tonic"
        )
    train_url = getattr(dataset_cls, "train_url", None)
    test_url = getattr(dataset_cls, "test_url", None)
    train_md5 = getattr(dataset_cls, "train_md5", None)
    test_md5 = getattr(dataset_cls, "test_md5", None)
    train_filename = getattr(dataset_cls, "train_filename", "ibmGestureTrain.tar.gz")
    test_filename = getattr(dataset_cls, "test_filename", "ibmGestureTest.tar.gz")
    dataset_name = getattr(dataset_cls, "__name__", "DVSGesture")
    root_path = Path(os.path.expanduser(root_dir))

    def _looks_like_gesture_dir(path: Path) -> bool:
        if not path.exists() or not path.is_dir():
            return False
        direct_markers = (
            train_filename,
            test_filename,
            "ibmGestureTrain",
            "ibmGestureTest",
            "trials_to_train.txt",
            "trials_to_test.txt",
        )
        if any((path / marker).exists() for marker in direct_markers):
            return True
        try:
            next(path.rglob("trials_to_train.txt"))
            return True
        except StopIteration:
            pass
        except Exception:
            return False
        try:
            next(path.rglob("*.npy"))
            return True
        except StopIteration:
            return False
        except Exception:
            return False

    if _matches_data_alias(root_path.name, [dataset_name, "dvs_gesture", "dvsgesture", "dvs gesture", "gesture"]) and _looks_like_gesture_dir(root_path):
        storage_root = root_path.parent
        dataset_dir = root_path
    else:
        storage_root = root_path
        dataset_dir = storage_root / dataset_name
    root_dir = str(storage_root)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for attr in ("train_url", "test_url"):
        url = getattr(dataset_cls, attr, None)
        if not isinstance(url, str):
            continue
        if url.startswith("https://figshare.com/ndownloader/files/"):
            file_id = url.rstrip("/").split("/")[-1]
            alt_url = f"https://ndownloader.figshare.com/files/{file_id}"
            if alt_url != url:
                print(f"[DVS] Figshare URL blocked by WAF; using direct downloader: {alt_url}")
                setattr(dataset_cls, attr, alt_url)

    def _strip_archive_suffix(name: str) -> str:
        lower = str(name).lower()
        for suffix in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz", ".zip", ".tar", ".gz"):
            if lower.endswith(suffix):
                return str(name)[: -len(suffix)]
        return Path(name).stem

    def _search_roots() -> List[Path]:
        candidates = [dataset_dir, Path(root_dir).expanduser()]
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

    def _normalized_asset_name(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", _strip_archive_suffix(name).lower())

    def _copy_if_missing(src: Path, dst: Path) -> None:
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
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    def _extract_local_archive(src: Path, dst_dir: Path) -> None:
        try:
            print(f"[DVS] Extracting local archive '{src}' into '{dst_dir}'.")
            extract_archive(str(src), str(dst_dir))
        except Exception as exc:
            print(f"[DVS] Skipped local archive '{src}': {exc}")

    def _iter_exact_matches(name: str) -> Iterable[Path]:
        target_key = _normalized_asset_name(name)
        seen: set[str] = set()
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            direct = base / name
            candidates: List[Path] = []
            if direct.exists():
                candidates.append(direct)
            try:
                candidates.extend(list(base.rglob("*")))
            except Exception:
                pass
            for match in candidates:
                if _normalized_asset_name(match.name) != target_key:
                    continue
                try:
                    key = str(match.resolve(strict=False))
                except Exception:
                    key = str(match)
                if key in seen:
                    continue
                seen.add(key)
                yield match

    def _path_matches_aliases(path: Path, aliases: Iterable[str]) -> bool:
        parts = [path.name, *(parent.name for parent in path.parents)]
        return any(_matches_data_alias(part, aliases) for part in parts if part)

    def _count_matching_files(path: Path, suffix: str, limit: int) -> int:
        count = 0
        try:
            for file_path in path.rglob(f"*{suffix}"):
                if file_path.is_file():
                    count += 1
                    if count >= limit:
                        return count
        except Exception:
            return count
        return count

    def _iter_archive_candidates(kind_aliases: Iterable[str]) -> Iterable[Path]:
        seen: set[str] = set()
        archive_suffixes = (".tar.gz", ".tgz", ".zip", ".tar")
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            try:
                candidates = base.rglob("*")
            except Exception:
                candidates = []
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                name_key = _strip_archive_suffix(candidate.name)
                if not _matches_data_alias(name_key, ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture", "ibmgesture"]):
                    continue
                if not any(str(candidate.name).lower().endswith(suffix) for suffix in archive_suffixes):
                    continue
                if not _path_matches_aliases(candidate, kind_aliases):
                    continue
                try:
                    key = str(candidate.resolve(strict=False))
                except Exception:
                    key = str(candidate)
                if key in seen:
                    continue
                seen.add(key)
                yield candidate

    def _iter_dataset_dir_candidates(kind_aliases: Iterable[str]) -> Iterable[Path]:
        ranked: List[Tuple[int, int, str, Path]] = []
        seen: set[str] = set()
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            try:
                candidates = base.rglob("*")
            except Exception:
                candidates = []
            for candidate in candidates:
                if not candidate.is_dir():
                    continue
                npy_count = _count_matching_files(candidate, ".npy", 100)
                if npy_count <= 0:
                    continue
                try:
                    key = str(candidate.resolve(strict=False))
                except Exception:
                    key = str(candidate)
                if key in seen:
                    continue
                seen.add(key)
                alias_score = 1 if _path_matches_aliases(candidate, kind_aliases) else 0
                depth_score = -len(candidate.parts)
                ranked.append((alias_score, npy_count, depth_score, candidate))
        ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], str(item[3])))
        for _, _, _, candidate in ranked:
            yield candidate

    def _stage_local_gesture_assets() -> None:
        expected = (
            (train_filename, "ibmGestureTrain"),
            (test_filename, "ibmGestureTest"),
        )

        for archive_name, folder_name in expected:
            archive_dst = dataset_dir / archive_name
            folder_dst = dataset_dir / folder_name

            if not archive_dst.exists():
                for match in _iter_exact_matches(archive_name):
                    if match.is_file():
                        _copy_if_missing(match, archive_dst)
                        break
            if not archive_dst.exists():
                kind_aliases = ["train"] if "Train" in folder_name else ["test"]
                for match in _iter_archive_candidates(kind_aliases):
                    _copy_if_missing(match, archive_dst)
                    break

            if not folder_dst.exists():
                for match in _iter_exact_matches(folder_name):
                    if match.is_dir():
                        _copy_if_missing(match, folder_dst)
                        break
            if not folder_dst.exists():
                kind_aliases = ["train"] if "Train" in folder_name else ["test"]
                for match in _iter_dataset_dir_candidates(kind_aliases):
                    if match == folder_dst:
                        continue
                    _copy_if_missing(match, folder_dst)
                    break

            if archive_dst.exists() and not folder_dst.exists():
                _extract_local_archive(archive_dst, dataset_dir)

        missing_folders = [folder for _, folder in expected if not (dataset_dir / folder).exists()]
        if not missing_folders:
            return

        recursive_archives: List[Path] = []
        seen_archives: set[str] = set()
        archive_suffixes = (".tar.gz", ".tgz", ".zip", ".tar")
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            try:
                candidates = base.rglob("*")
            except Exception:
                candidates = []
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                lower_name = str(candidate.name).lower()
                if not any(lower_name.endswith(suffix) for suffix in archive_suffixes):
                    continue
                name_key = _strip_archive_suffix(candidate.name)
                if not _matches_data_alias(name_key, ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture", "ibmgesture"]):
                    continue
                try:
                    key = str(candidate.resolve(strict=False))
                except Exception:
                    key = str(candidate)
                if key in seen_archives:
                    continue
                seen_archives.add(key)
                recursive_archives.append(candidate)

        for archive_path in sorted(recursive_archives):
            _extract_local_archive(archive_path, dataset_dir)

        missing_folders = [folder for _, folder in expected if not (dataset_dir / folder).exists()]
        if not missing_folders:
            return

        fallback_archives: List[Path] = []
        for base in _search_roots():
            if not base.exists() or not base.is_dir():
                continue
            for child in base.iterdir():
                if not child.is_file():
                    continue
                name_key = _strip_archive_suffix(child.name)
                if not _matches_data_alias(name_key, ["dvs_gesture", "dvsgesture", "dvs gesture", "gesture", "ibmgesture"]):
                    continue
                if child.name in {train_filename, test_filename}:
                    continue
                fallback_archives.append(child)

        for archive_path in sorted(fallback_archives):
            _extract_local_archive(archive_path, dataset_dir)

        for archive_name, folder_name in expected:
            archive_dst = dataset_dir / archive_name
            folder_dst = dataset_dir / folder_name
            if not archive_dst.exists():
                for match in _iter_exact_matches(archive_name):
                    if match.is_file():
                        _copy_if_missing(match, archive_dst)
                        break
            if not archive_dst.exists():
                kind_aliases = ["train"] if "Train" in folder_name else ["test"]
                for match in _iter_archive_candidates(kind_aliases):
                    _copy_if_missing(match, archive_dst)
                    break
            if not folder_dst.exists():
                for match in _iter_exact_matches(folder_name):
                    if match.is_dir():
                        _copy_if_missing(match, folder_dst)
                        break
            if not folder_dst.exists():
                kind_aliases = ["train"] if "Train" in folder_name else ["test"]
                for match in _iter_dataset_dir_candidates(kind_aliases):
                    if match == folder_dst:
                        continue
                    _copy_if_missing(match, folder_dst)
                    break
            if archive_dst.exists() and not folder_dst.exists():
                _extract_local_archive(archive_dst, dataset_dir)

        missing_folders = [folder for _, folder in expected if not (dataset_dir / folder).exists()]
        if len(missing_folders) == 2:
            generic_dirs = list(_iter_dataset_dir_candidates([]))
            if len(generic_dirs) >= 2:
                generic_dirs = sorted(
                    generic_dirs,
                    key=lambda path: (-_count_matching_files(path, ".npy", 1000000), len(path.parts), str(path)),
                )
                train_dst = dataset_dir / "ibmGestureTrain"
                test_dst = dataset_dir / "ibmGestureTest"
                if not train_dst.exists():
                    _copy_if_missing(generic_dirs[0], train_dst)
                if not test_dst.exists():
                    for candidate in generic_dirs[1:]:
                        try:
                            if candidate.resolve(strict=False) == train_dst.resolve(strict=False):
                                continue
                        except Exception:
                            if str(candidate) == str(train_dst):
                                continue
                        _copy_if_missing(candidate, test_dst)
                        break

    _stage_local_gesture_assets()

    def _iter_local_gesture_folders(folder_name: str) -> Iterable[Path]:
        seen: set[str] = set()
        candidates: List[Path] = [dataset_dir / folder_name]
        candidates.extend(list(_iter_exact_matches(folder_name)))
        for candidate in candidates:
            if not candidate.exists() or not candidate.is_dir():
                continue
            if _count_matching_files(candidate, ".npy", 1) <= 0:
                continue
            try:
                key = str(candidate.resolve(strict=False))
            except Exception:
                key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            yield candidate

    def _collect_local_gesture_items(folder_name: str) -> List[Tuple[Path, int]]:
        pairs: List[Tuple[Path, int]] = []
        seen: set[str] = set()
        for folder in _iter_local_gesture_folders(folder_name):
            try:
                matches = sorted(folder.rglob("*.npy"), key=lambda path: str(path))
            except Exception:
                matches = []
            for match in matches:
                if not match.is_file():
                    continue
                try:
                    label = int(match.stem)
                except ValueError:
                    continue
                try:
                    key = str(match.resolve(strict=False))
                except Exception:
                    key = str(match)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((match, label))
        return pairs

    local_train_items = _collect_local_gesture_items("ibmGestureTrain")
    local_test_items = _collect_local_gesture_items("ibmGestureTest")
    if local_train_items or local_test_items:
        print(
            "[DVS] Using local DVSGesture npy files: "
            f"train={len(local_train_items)}, test={len(local_test_items)}"
        )

    class LocalDVSGestureDataset:
        sensor_size = getattr(dataset_cls, "sensor_size", (128, 128, 2))
        dtype = getattr(dataset_cls, "dtype", None)

        def __init__(self, items: List[Tuple[Path, int]], transform: Any = None):
            self.items = list(items)
            self.transform = transform
            self.targets = [int(label) for _, label in self.items]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> Tuple[Any, int]:
            path, target = self.items[int(index)]
            events = np.load(str(path))
            if getattr(events.dtype, "fields", None):
                structured_events = events
            else:
                dense = np.asarray(events).copy()
                if dense.ndim != 2 or dense.shape[1] < 4:
                    raise RuntimeError(f"Invalid DVSGesture npy shape {dense.shape} for '{path}'.")
                dense[:, 3] *= 1000  # Stored in ms; ToFrame expects us.
                structured_events = (
                    np.lib.recfunctions.unstructured_to_structured(dense, self.dtype)
                    if self.dtype is not None
                    else dense
                )
            if self.transform is not None:
                structured_events = self.transform(structured_events)
            return structured_events, int(target)

    def _has_raw_gesture_layout(path: Path) -> bool:
        return path.is_dir() and (path / "trials_to_train.txt").exists() and (path / "trials_to_test.txt").exists()

    def _find_raw_gesture_root() -> Path | None:
        search_roots = [dataset_dir, Path(root_dir).expanduser()]
        seen: set[str] = set()
        for base in search_roots:
            try:
                key = str(base.resolve(strict=False))
            except Exception:
                key = str(base)
            if key in seen:
                continue
            seen.add(key)
            if _has_raw_gesture_layout(base):
                return base
            try:
                trial_files = base.rglob("trials_to_train.txt")
            except Exception:
                trial_files = []
            for trial_file in trial_files:
                candidate = trial_file.parent
                if _has_raw_gesture_layout(candidate):
                    return candidate
        return None

    def _read_label_rows(labels_csv: Path) -> np.ndarray:
        rows = np.loadtxt(labels_csv, dtype=np.int64, delimiter=",", skiprows=1)
        if rows.size == 0:
            return np.empty((0, 3), dtype=np.int64)
        rows = np.atleast_2d(rows)
        if rows.shape[1] < 3:
            raise ValueError(f"Invalid labels CSV shape {rows.shape} in '{labels_csv}'.")
        return np.asarray(rows[:, :3], dtype=np.int64)

    def _maybe_merge_polarity_frames(frames: Any) -> np.ndarray:
        arr = np.asarray(frames)
        if use_polarity or arr.ndim != 4:
            return arr
        if arr.shape[1] <= 4 and arr.shape[-1] > 4:
            return arr.sum(axis=1)
        if arr.shape[-1] <= 4 and arr.shape[1] > 4:
            return arr.sum(axis=-1)
        if arr.shape[1] in (1, 2, 3, 4):
            return arr.sum(axis=1)
        return arr.sum(axis=-1)

    def _downsample_dense_frames(frames: Any) -> np.ndarray:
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

    def _build_raw_gesture_split(
        raw_root: Path,
        split_name: str,
        trials_filename: str,
        frame_transform: Any,
        limit: int | None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        trial_names = [line.strip() for line in (raw_root / trials_filename).read_text(encoding="utf-8").splitlines() if line.strip()]
        x_samples: List[np.ndarray] = []
        y_samples: List[int] = []
        total_trials = len(trial_names)
        for idx, trial_name in enumerate(trial_names, start=1):
            aedat_path = raw_root / trial_name
            stem = Path(trial_name).stem
            labels_csv = raw_root / f"{stem}_labels.csv"
            if not aedat_path.exists() or not labels_csv.exists():
                print(f"[DVS] skip {split_name} trial '{trial_name}' (missing aedat/csv).")
                continue
            try:
                events = _parse_raw_ibm_dvs_events(
                    aedat_path,
                    dtype=getattr(dataset_cls, "dtype", np.dtype([("x", np.int16), ("y", np.int16), ("p", bool), ("t", np.int64)])),
                    read_aedat_header_from_file_fn=read_aedat_header_from_file,
                    get_aer_events_from_file_fn=get_aer_events_from_file,
                )
            except Exception as exc:
                print(f"[DVS] skip {split_name} trial '{trial_name}' ({exc}).")
                continue
            if events.shape[0] == 0:
                continue
            t_all = np.asarray(events["t"])
            labels = _read_label_rows(labels_csv)
            for row in labels:
                label = int(row[0]) - 1
                start_us = int(row[1])
                end_us = int(row[2])
                if label < 0 or end_us <= start_us:
                    continue
                start_idx = int(np.searchsorted(t_all, start_us, side="left"))
                end_idx = int(np.searchsorted(t_all, end_us, side="left"))
                if end_idx <= start_idx:
                    continue
                sample_events = events[start_idx:end_idx]
                if sample_events.shape[0] == 0:
                    continue
                frames = frame_transform(sample_events)
                frames = _downsample_dense_frames(_maybe_merge_polarity_frames(frames))
                if np.asarray(frames).shape[0] == 0:
                    continue
                x_samples.append(np.asarray(frames).astype(np.uint16))
                y_samples.append(label)
                if limit is not None and len(y_samples) >= int(limit):
                    break
            if idx % 5 == 0 or idx == total_trials:
                print(f"[DVS] raw {split_name} preprocessing: {idx}/{total_trials} trials.")
            if limit is not None and len(y_samples) >= int(limit):
                break
        if not y_samples:
            raise RuntimeError(f"No valid samples generated for split '{split_name}' from raw DVSGesture.")
        return np.stack(x_samples, axis=0), np.asarray(y_samples, dtype=np.int64)

    raw_root = _find_raw_gesture_root()
    if raw_root is not None:
        print(f"[DVS] Found raw DVSGesture layout under '{raw_root}', building local npz.")
        frame_transform = ToFrame(sensor_size=getattr(dataset_cls, "sensor_size", (128, 128, 2)), n_time_bins=time_bins)
        x_train, y_train = _build_raw_gesture_split(raw_root, "train", "trials_to_train.txt", frame_transform, train_limit)
        x_test, y_test = _build_raw_gesture_split(raw_root, "test", "trials_to_test.txt", frame_transform, test_limit)
        meta: Dict[str, Any] = {
            "meta_version": np.asarray(1, dtype=np.int64),
            "meta_dataset": np.asarray("DVSGestureRaw"),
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
        if train is None and local_train_items and local_test_items:
            return LocalDVSGestureDataset(local_train_items + local_test_items)
        if train is True and local_train_items:
            return LocalDVSGestureDataset(local_train_items)
        if train is False and local_test_items:
            return LocalDVSGestureDataset(local_test_items)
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

            train_path = os.path.join(str(dataset_dir), train_filename)
            test_path = os.path.join(str(dataset_dir), test_filename)

            raise RuntimeError(
                "Auto-download for DVS-Gesture failed (Figshare is returning a WAF challenge in this environment).\n"
                "The loader first checked local AutoDL-style data roots but could not stage a valid DVSGesture dataset.\n"
                "Fix: manually place the official archives here:\n"
                f"  {dataset_dir}\n"
                f"- {train_filename} (md5={train_md5}) from {train_url}\n"
                f"  -> {train_path}\n"
                f"- {test_filename} (md5={test_md5}) from {test_url}\n"
                f"  -> {test_path}\n"
                "Then re-run. Alternatively, point --gesture-root at a directory that already contains those files "
                "or provide a preprocessed file via --gesture-npz."
            ) from exc

    def split_full_dataset(
        dataset: Any,
        train_fraction: float = 0.9,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        total = len(dataset)
        if total <= 0:
            raise RuntimeError("DVS-Gesture dataset is empty.")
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
            raise RuntimeError("Requested zero samples for DVS-Gesture preparation.")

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
        frames_shape = np.asarray(first_frames).shape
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

    print("[DVS] Preparing DVS-Gesture npz. This may take a while.")
    if split_param is None:
        dataset = build_dataset(None)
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


class SimpleCNNEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: Tuple[int, int],
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = torch.nn.Conv2d(
            in_channels,
            channels[0],
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
        )
        self.conv2 = torch.nn.Conv2d(
            channels[0],
            channels[1],
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
        )
        self.act = torch.nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


def _conv_rnn_step(
    h_prev: torch.Tensor,
    f: torch.Tensor,
    W_hh: torch.Tensor,
    W_xh: torch.Tensor,
    b_h: torch.Tensor,
    padding: int,
) -> torch.Tensor:
    recur = F.conv2d(h_prev, W_hh, padding=padding)
    drive = F.conv2d(f, W_xh, padding=0)
    return torch.tanh(recur + drive + b_h)


def _readout_logits(h: torch.Tensor, W_hy: torch.Tensor, b_y: torch.Tensor) -> torch.Tensor:
    z_t = h.mean(dim=(2, 3))
    return z_t @ W_hy.T + b_y


# Local-rule convolutional RNN with optional FPTT surrogate targets.
class TorchCOLAConvRNN:
    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        lambda_window: int = 50,
        alpha_rho: float = 0.995,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
        runtime_opt: str = "none",
        channels_last: bool = False,
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))
        self.step_weights: torch.Tensor | None = None
        self.use_channels_last = bool(channels_last and self.device.type == "cuda")
        self.runtime_opt = str(runtime_opt).strip().lower()
        if self.runtime_opt == "cuda_graph":
            if self.device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda, "CUDAGraph"):
                self.runtime_opt = "none"
        self._conv_step = _conv_rnn_step
        self._readout = _readout_logits
        if self.runtime_opt == "compile" and hasattr(torch, "compile"):
            try:
                self._conv_step = torch.compile(_conv_rnn_step, mode="reduce-overhead", fullgraph=False)
                self._readout = torch.compile(_readout_logits, mode="reduce-overhead", fullgraph=False)
            except Exception:
                self.runtime_opt = "none"
                self._conv_step = _conv_rnn_step
                self._readout = _readout_logits

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        if self.use_channels_last:
            self.encoder = self.encoder.to(memory_format=torch.channels_last)
        self.enc_channels = enc_channels

        self.W_xh = to_tensor(
            rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                np.float32
            ),
            self.device,
        )
        self.b_h = torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size,), dtype=torch.float32, device=self.device)

        self._alpha_rho = float(alpha_rho)
        self.alpha_clip_min = -0.99
        self.alpha_clip_max = 0.99

        self._lambda_window = max(2, int(lambda_window))
        self._lambda_rho = (self._lambda_window - 1) / self._lambda_window
        self._lambda_cap = 0.99
        self._denom_floor = 1e-3
        self.eps_lambda = 1e-8
        self.cola_rule = build_cnn_cola_rule(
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
        self._zero_hidden_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}
        self._cuda_graph_cache: Dict[str, Any] | None = None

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
        self.cola_state = self.cola_rule.build_state((1, self.hidden_size, 1, 1), device=self.device)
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

    def _format_spatial_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return ensure_channels_last_4d(tensor, self.use_channels_last)

    def get_zero_hidden_state(self, batch_size: int, height: int, width: int) -> torch.Tensor:
        key = (int(batch_size), int(height), int(width))
        hidden = self._zero_hidden_cache.get(key)
        if hidden is None or hidden.device != self.device:
            hidden = torch.empty(
                (key[0], self.hidden_size, key[1], key[2]),
                dtype=torch.float32,
                device=self.device,
            )
            hidden = self._format_spatial_tensor(hidden)
            hidden.zero_()
            self._zero_hidden_cache[key] = hidden
        else:
            hidden.zero_()
        return hidden

    def _snapshot_exact_state(self) -> Dict[str, Any]:
        encoder_params = [param.detach().clone() for param in self.encoder.parameters()]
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
            "encoder_params": encoder_params,
        }

    def _restore_exact_state(self, snapshot: Dict[str, Any]) -> None:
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
            for param, saved in zip(self.encoder.parameters(), snapshot["encoder_params"]):
                param.copy_(saved)
                if param.grad is not None:
                    param.grad.zero_()

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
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
        counts = torch.maximum(self.fptt_Q_count.to(torch.float64), torch.ones_like(self.fptt_Q_count))
        Q_new = (self.fptt_Q_sum / counts.unsqueeze(0)).to(torch.float32)
        self.fptt_Q_prev = Q_new

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)
        eps = 1e-12

        if self.train_encoder:
            f = self.encoder(inputs)
            f_detached = f.detach()
        else:
            with torch.no_grad():
                f = self.encoder(inputs)
            f_detached = f

        if h_prev_batch is None:
            h_prev = self.get_zero_hidden_state(batch_size, f_detached.shape[2], f_detached.shape[3])
        else:
            h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        prev_g = None
        prev_u = None
        prev_delta = None
        total_loss = torch.zeros((), device=self.device) if return_loss else None
        track_loss = total_loss is not None
        delta_f_total = torch.zeros_like(f_detached) if self.train_encoder else None

        step_fn = self._conv_step if self.runtime_opt == "compile" else None
        readout_fn = self._readout if self.runtime_opt == "compile" else None
        for t in range(time_steps):
            step_weight = step_weights[t] if step_weights is not None else 1.0
            if step_fn is None:
                h_t = _conv_rnn_step(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_t, self.W_hy, self.b_y)
            else:
                h_t = step_fn(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = readout_fn(h_t, self.W_hy, self.b_y)
            y_target_t = targets[:, :, t]

            if self.loss_mode == "ce":
                probs = softmax(logits)
                # Blend the current label with the historical surrogate target Q_t and accumulate probabilities for the next epoch.
                if self.use_fptt_surrogates and self.fptt_Q_prev is not None:
                    beta_t = float(t + 1) / float(time_steps) if self.beta_schedule == "linear" else 1.0
                    Q_t = self.fptt_Q_prev[:, t].view(1, -1)
                    Q_t_batch = Q_t.repeat(batch_size, 1)
                    y_tilde = beta_t * y_target_t + (1.0 - beta_t) * Q_t_batch
                    dL_dlogits = (probs - y_tilde) * step_weight
                    if track_loss:
                        loss_t = step_weight * -torch.mean(torch.sum(y_tilde * torch.log(probs + eps), dim=1))
                    if self.fptt_Q_sum is not None and self.fptt_Q_count is not None:
                        self.fptt_Q_sum[:, t] += torch.sum(probs, dim=0)
                        self.fptt_Q_count[t] += batch_size
                else:
                    dL_dlogits = (probs - y_target_t) * step_weight
                    if track_loss:
                        loss_t = step_weight * -torch.mean(torch.sum(y_target_t * torch.log(probs + eps), dim=1))
            else:
                error = logits - y_target_t
                dL_dlogits = error * step_weight
                if track_loss:
                    loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=1))

            if track_loss:
                total_loss = total_loss + loss_t

            g_t = dL_dlogits @ self.W_hy
            u_t = 1.0 - h_t**2
            g_t_map = (g_t / float(h_t.shape[2] * h_t.shape[3])).view(batch_size, -1, 1, 1)
            g_t_map = g_t_map.expand_as(h_t)

            # Estimate the local linear coefficient alpha_hat and the stabilizing loop-gain correction.
            delta_t = self.cola_rule.closed_form_delta(u_t * g_t_map, u_t, self.lambda_vals)

            # Estimate alpha_hat from the teaching signal itself:
            # \widetilde{\Delta}_t \approx \alpha \widetilde{\Delta}_{t-1}.
            self.cola_rule.update_alpha(self.cola_state, delta_t, prev_delta)

            scale = float(batch_size)
            dW_hh = torch.nn.grad.conv2d_weight(
                h_prev,
                self.W_hh.shape,
                delta_t,
                stride=1,
                padding=self.padding,
            ) / scale
            dW_xh = torch.nn.grad.conv2d_weight(
                f_detached,
                self.W_xh.shape,
                delta_t,
                stride=1,
                padding=0,
            ) / scale
            db_h = delta_t.mean(dim=(0, 2, 3), keepdim=True)

            z_t = h_t.mean(dim=(2, 3))
            dW_hy = (dL_dlogits.T @ z_t) / max(batch_size, 1)
            db_y = dL_dlogits.mean(dim=0)

            grads = [dW_hh, dW_xh, db_h, dW_hy, db_y]
            dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(grads, self.max_grad_norm)

            if self.train_encoder:
                delta_f = torch.nn.grad.conv2d_input(
                    f_detached.shape,
                    self.W_xh,
                    delta_t,
                    stride=1,
                    padding=0,
                )
                delta_f_total = delta_f_total + (delta_f / scale)

            with torch.no_grad():
                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

            self.cola_rule.update_loop_gain_standard(
                self.cola_state,
                g_t_map,
                u_t,
                prev_g,
                prev_u,
            )

            prev_g = g_t_map
            prev_u = u_t
            h_prev = h_t
            prev_delta = delta_t

        if self.train_encoder and delta_f_total is not None:
            self.encoder.zero_grad(set_to_none=True)
            f.backward(delta_f_total)
            grads = [p.grad for p in self.encoder.parameters() if p.grad is not None]
            if grads:
                grads = clip_gradients(grads, self.max_grad_norm)
                with torch.no_grad():
                    for param, grad in zip(self.encoder.parameters(), grads):
                        param.add_(-self.eta * grad)

        avg_loss = float((total_loss / weight_norm).item())
        return avg_loss, h_prev.detach()

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        with torch.no_grad():
            f = self.encoder(inputs)
            batch_size = int(inputs.shape[0])
            if h_prev_cycle is None:
                h_prev = self.get_zero_hidden_state(batch_size, f.shape[2], f.shape[3])
            else:
                h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
            outputs: List[torch.Tensor] = []
            step_fn = self._conv_step if self.runtime_opt == "compile" else None
            readout_fn = self._readout if self.runtime_opt == "compile" else None
            for _ in range(self.steps):
                if step_fn is None:
                    h_prev = _conv_rnn_step(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                    outputs.append(_readout_logits(h_prev, self.W_hy, self.b_y))
                else:
                    h_prev = step_fn(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                    outputs.append(readout_fn(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


# E-Prop variant with explicit eligibility traces and configurable feedback matrices.
    def _train_batch_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
        *,
        return_loss: bool,
    ) -> Tuple[torch.Tensor | None, torch.Tensor]:
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        if return_loss:
            weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
            weight_norm = max(weight_norm, 1.0)
        else:
            weight_norm = 1.0
        eps = 1e-12

        if self.train_encoder:
            f = self.encoder(inputs)
            f_detached = f.detach()
        else:
            with torch.no_grad():
                f = self.encoder(inputs)
            f_detached = f
        f_detached = self._format_spatial_tensor(f_detached)

        if h_prev_batch is None:
            h_prev = self.get_zero_hidden_state(batch_size, f_detached.shape[2], f_detached.shape[3])
        else:
            h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)
            h_prev = self._format_spatial_tensor(h_prev)

        prev_g = None
        prev_u = None
        prev_delta = None
        total_loss = torch.zeros((), device=self.device) if return_loss else None
        delta_f_total = torch.zeros_like(f_detached) if self.train_encoder else None

        step_fn = self._conv_step if self.runtime_opt == "compile" else None
        readout_fn = self._readout if self.runtime_opt == "compile" else None
        for t in range(time_steps):
            step_weight = step_weights[t] if step_weights is not None else 1.0
            if step_fn is None:
                h_t = _conv_rnn_step(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_t, self.W_hy, self.b_y)
            else:
                h_t = step_fn(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = readout_fn(h_t, self.W_hy, self.b_y)
            y_target_t = targets[:, :, t]

            if self.loss_mode == "ce":
                probs = softmax(logits)
                if self.use_fptt_surrogates and self.fptt_Q_prev is not None:
                    beta_t = float(t + 1) / float(time_steps) if self.beta_schedule == "linear" else 1.0
                    Q_t = self.fptt_Q_prev[:, t].view(1, -1)
                    Q_t_batch = Q_t.repeat(batch_size, 1)
                    y_tilde = beta_t * y_target_t + (1.0 - beta_t) * Q_t_batch
                    dL_dlogits = (probs - y_tilde) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_tilde * torch.log(probs + eps), dim=1))
                    if self.fptt_Q_sum is not None and self.fptt_Q_count is not None:
                        self.fptt_Q_sum[:, t] += torch.sum(probs, dim=0)
                        self.fptt_Q_count[t] += batch_size
                else:
                    dL_dlogits = (probs - y_target_t) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_target_t * torch.log(probs + eps), dim=1))
            else:
                error = logits - y_target_t
                dL_dlogits = error * step_weight
                loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=1))

            if total_loss is not None:
                total_loss = total_loss + loss_t

            g_t = dL_dlogits @ self.W_hy
            u_t = 1.0 - h_t**2
            inv_spatial = 1.0 / float(h_t.shape[2] * h_t.shape[3])
            g_t_map = (g_t * inv_spatial).view(batch_size, -1, 1, 1).expand_as(h_t)
            delta_t = self.cola_rule.closed_form_delta(u_t * g_t_map, u_t, self.lambda_vals)
            self.cola_rule.update_alpha(self.cola_state, delta_t, prev_delta)

            scale = float(batch_size)
            dW_hh = torch.nn.grad.conv2d_weight(
                h_prev,
                self.W_hh.shape,
                delta_t,
                stride=1,
                padding=self.padding,
            ) / scale
            dW_xh = torch.nn.grad.conv2d_weight(
                f_detached,
                self.W_xh.shape,
                delta_t,
                stride=1,
                padding=0,
            ) / scale
            db_h = delta_t.mean(dim=(0, 2, 3), keepdim=True)
            z_t = h_t.mean(dim=(2, 3))
            dW_hy = (dL_dlogits.T @ z_t) / max(batch_size, 1)
            db_y = dL_dlogits.mean(dim=0)
            grads = [dW_hh, dW_xh, db_h, dW_hy, db_y]
            dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(grads, self.max_grad_norm)

            if self.train_encoder:
                delta_f = torch.nn.grad.conv2d_input(
                    f_detached.shape,
                    self.W_xh,
                    delta_t,
                    stride=1,
                    padding=0,
                )
                delta_f_total = delta_f_total + (delta_f / scale)

            with torch.no_grad():
                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

            self.cola_rule.update_loop_gain_standard(self.cola_state, g_t_map, u_t, prev_g, prev_u)
            prev_g = g_t_map
            prev_u = u_t
            h_prev = h_t
            prev_delta = delta_t

        if self.train_encoder and delta_f_total is not None:
            self.encoder.zero_grad(set_to_none=True)
            f.backward(delta_f_total)
            grads = [p.grad for p in self.encoder.parameters() if p.grad is not None]
            if grads:
                grads = clip_gradients(grads, self.max_grad_norm)
                with torch.no_grad():
                    for param, grad in zip(self.encoder.parameters(), grads):
                        param.add_(-self.eta * grad)

        avg_loss = None if total_loss is None else (total_loss / weight_norm)
        return avg_loss, h_prev.detach()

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
            static_inputs.copy_(inputs)
            static_targets.copy_(targets)
            snapshot = self._snapshot_exact_state()
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(2):
                    self._train_batch_core(static_inputs, static_targets, None, return_loss=False)
            torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
            self._restore_exact_state(snapshot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._train_batch_core(static_inputs, static_targets, None, return_loss=False)
            self._restore_exact_state(snapshot)
            self._cuda_graph_cache = {
                "shape_key": shape_key,
                "inputs": static_inputs,
                "targets": static_targets,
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
    ) -> None:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        if not self._prepare_cuda_graph(inputs, targets):
            self.train_batch_noloss(inputs, targets, None)
            return
        cache = self._cuda_graph_cache
        if cache is None:
            self.train_batch_noloss(inputs, targets, None)
            return
        cache["inputs"].copy_(inputs)
        cache["targets"].copy_(targets)
        cache["graph"].replay()

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        avg_loss, h_last = self._train_batch_core(inputs, targets, h_prev_batch, return_loss=True)
        if avg_loss is None:
            return 0.0, h_last
        return float(avg_loss.item()), h_last

    def train_batch_noloss(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        _, h_last = self._train_batch_core(inputs, targets, h_prev_batch, return_loss=False)
        return h_last

TorchLocalRuleConvRNN = TorchCOLAConvRNN


class TorchEPropConvRNN:
    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        decay_lambda: float = 0.95,
        feedback: str = "symmetric",
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.decay_lambda = float(decay_lambda)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))
        self.step_weights: torch.Tensor | None = None

        feedback = feedback.lower()
        if feedback not in {"random", "symmetric"}:
            raise ValueError("feedback must be 'random' or 'symmetric'.")
        self.feedback_type = feedback

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        self.W_xh = to_tensor(
            rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                np.float32
            ),
            self.device,
        )
        self.b_h = torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size,), dtype=torch.float32, device=self.device)

        self.B_fb: torch.Tensor | None = None
        if self.feedback_type == "random":
            self.B_fb = to_tensor(
                rng.standard_normal((hidden_channels, output_size)).astype(np.float32)
                / np.sqrt(max(1, output_size)),
                self.device,
            )

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
        self.W_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )

    def _learning_signal(self, dL_dlogits: torch.Tensor) -> torch.Tensor:
        # Symmetric feedback uses W_hy^T; random feedback uses the fixed matrix B_fb.
        if self.feedback_type == "symmetric":
            return dL_dlogits @ self.W_hy
        if self.B_fb is None:
            raise RuntimeError("Random feedback matrix B_fb is None.")
        return dL_dlogits @ self.B_fb.T

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)
        eps = 1e-12

        if self.train_encoder:
            f = self.encoder(inputs)
            f_detached = f.detach()
        else:
            with torch.no_grad():
                f = self.encoder(inputs)
            f_detached = f

        if h_prev_batch is None:
            h_prev = torch.zeros(
                (batch_size, self.hidden_size, f_detached.shape[2], f_detached.shape[3]),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        # Use low-rank presynaptic eligibility traces in the RFLO/E-Prop style instead of full RTRL traces.
        # This keeps memory and compute near a single convolutional backward pass instead of O(hidden^2 * H * W) trace tensors.
        feat_h = int(f_detached.shape[2])
        feat_w = int(f_detached.shape[3])
        spatial_scale = float(feat_h * feat_w)
        batch_scale = max(batch_size, 1)
        h_trace = torch.zeros_like(h_prev)
        f_trace = torch.zeros_like(f_detached)
        total_loss = torch.zeros((), device=self.device)
        delta_f_total = torch.zeros_like(f_detached) if self.train_encoder else None

        for t in range(time_steps):
            step_weight = step_weights[t] if step_weights is not None else 1.0

            # The presynaptic trace is updated locally and does not propagate across channels.
            h_trace = self.decay_lambda * h_trace + h_prev
            f_trace = self.decay_lambda * f_trace + f_detached
            h_t = _conv_rnn_step(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
            logits = _readout_logits(h_t, self.W_hy, self.b_y)
            y_true_t = targets[:, :, t]
            if self.loss_mode == "ce":
                probs = softmax(logits)
                dL_dlogits = (probs - y_true_t) * step_weight
                loss_t = step_weight * -torch.mean(torch.sum(y_true_t * torch.log(probs + eps), dim=1))
            else:
                error = logits - y_true_t
                dL_dlogits = error * step_weight
                loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=1))
            total_loss = total_loss + loss_t

            l_t = self._learning_signal(dL_dlogits)
            l_scale = l_t / spatial_scale

            psi = 1.0 - h_t**2
            delta_t = psi * l_scale[:, :, None, None]

            dW_hh = (
                torch.nn.grad.conv2d_weight(
                    h_trace,
                    self.W_hh.shape,
                    delta_t,
                    stride=1,
                    padding=self.padding,
                )
                / batch_scale
            )
            dW_xh = (
                torch.nn.grad.conv2d_weight(
                    f_trace,
                    self.W_xh.shape,
                    delta_t,
                    stride=1,
                    padding=0,
                )
                / batch_scale
            )
            db_h = delta_t.sum(dim=(0, 2, 3), keepdim=True) / batch_scale

            z_t = h_t.mean(dim=(2, 3))
            dW_hy = (dL_dlogits.T @ z_t) / batch_scale
            db_y = dL_dlogits.mean(dim=0)

            grads = [dW_hh, dW_xh, db_h, dW_hy, db_y]
            dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(grads, self.max_grad_norm)

            if self.train_encoder and delta_f_total is not None:
                delta_f = torch.nn.grad.conv2d_input(
                    f_detached.shape,
                    self.W_xh,
                    delta_t,
                    stride=1,
                    padding=0,
                )
                delta_f_total = delta_f_total + (delta_f / batch_scale)

            with torch.no_grad():
                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

            h_prev = h_t

        if self.train_encoder and delta_f_total is not None:
            self.encoder.zero_grad(set_to_none=True)
            f.backward(delta_f_total)
            grads = [p.grad for p in self.encoder.parameters() if p.grad is not None]
            if grads:
                grads = clip_gradients(grads, self.max_grad_norm)
                with torch.no_grad():
                    for param, grad in zip(self.encoder.parameters(), grads):
                        param.add_(-self.eta * grad)

        avg_loss = float((total_loss / weight_norm).item())
        return avg_loss, h_prev.detach()

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        with torch.no_grad():
            f = self.encoder(inputs)
            batch_size = int(inputs.shape[0])
            if h_prev_cycle is None:
                h_prev = torch.zeros(
                    (batch_size, self.hidden_size, f.shape[2], f.shape[3]),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
            outputs: List[torch.Tensor] = []
            for _ in range(self.steps):
                h_prev = _conv_rnn_step(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                outputs.append(_readout_logits(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


class TorchUOROConvRNN:
    """Conv-RNN baseline trained with a UORO trace over recurrent parameters."""

    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        epsilon_perturbation: float = 1e-7,
        epsilon_stability: float = 1e-7,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self._rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.epsilon_perturbation = float(epsilon_perturbation)
        self.epsilon_stability = float(epsilon_stability)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))
        self.use_channels_last = False
        self.step_weights: torch.Tensor | None = None

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        if self.use_channels_last:
            self.encoder = self.encoder.to(memory_format=torch.channels_last)
        self.enc_channels = enc_channels
        self.W_xh = to_tensor(
            rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                np.float32
            ),
            self.device,
        )
        self.b_h = torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size,), dtype=torch.float32, device=self.device)

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
        self.W_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )

    def reset_learning_state(self) -> None:
        return

    def reset_state_buffers(self) -> None:
        return

    def _format_spatial_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def reset_optimizer(self) -> None:
        return

    def get_zero_hidden_state(self, batch_size: int, height: int, width: int) -> torch.Tensor:
        return torch.zeros(
            (int(batch_size), self.hidden_size, int(height), int(width)),
            dtype=torch.float32,
            device=self.device,
        )

    def _sample_rademacher(self, shape: Tuple[int, ...]) -> torch.Tensor:
        noise = self._rng.integers(low=0, high=2, size=shape, dtype=np.int8).astype(np.float32)
        noise = noise * 2.0 - 1.0
        return torch.as_tensor(noise, dtype=torch.float32, device=self.device)

    def _train_batch_core(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
        *,
        return_loss: bool,
    ) -> Tuple[torch.Tensor | None, torch.Tensor]:
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)
        eps = 1e-12
        eps_fd = max(self.epsilon_perturbation, 1e-12)

        if self.train_encoder:
            f = self.encoder(inputs)
            f_detached = f.detach()
        else:
            with torch.no_grad():
                f = self.encoder(inputs)
            f_detached = f

        if h_prev_batch is None:
            h_prev = self.get_zero_hidden_state(batch_size, f_detached.shape[2], f_detached.shape[3])
        else:
            h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        theta_tilde_hh = torch.zeros_like(self.W_hh)
        theta_tilde_xh = torch.zeros_like(self.W_xh)
        theta_tilde_bh = torch.zeros_like(self.b_h)
        theta_tilde_f = torch.zeros_like(f_detached) if self.train_encoder else None
        s_tilde = torch.zeros_like(h_prev)
        total_loss = torch.zeros((), device=self.device)
        delta_f_total = torch.zeros_like(f_detached) if self.train_encoder else None
        batch_scale = max(batch_size, 1)

        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                h_t = _conv_rnn_step(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_t, self.W_hy, self.b_y)
                y_true_t = targets[:, :, t]

                if self.loss_mode == "ce":
                    probs = softmax(logits)
                    dL_dlogits = (probs - y_true_t) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_true_t * torch.log(probs + eps), dim=1))
                else:
                    error = logits - y_true_t
                    dL_dlogits = error * step_weight
                    loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=1))
                total_loss = total_loss + loss_t

                z_t = h_t.mean(dim=(2, 3))
                dL_dh = dL_dlogits @ self.W_hy
                dL_dh = dL_dh.view(batch_size, self.hidden_size, 1, 1)
                dL_dh = dL_dh.expand_as(h_t) / float(h_t.shape[2] * h_t.shape[3])
                psi = 1.0 - h_t**2
                q_t = psi * dL_dh

                dW_hh_direct = (
                    torch.nn.grad.conv2d_weight(
                        h_prev,
                        self.W_hh.shape,
                        q_t,
                        stride=1,
                        padding=self.padding,
                    )
                    / batch_scale
                )
                dW_xh_direct = (
                    torch.nn.grad.conv2d_weight(
                        f_detached,
                        self.W_xh.shape,
                        q_t,
                        stride=1,
                        padding=0,
                    )
                    / batch_scale
                )
                db_h_direct = torch.sum(q_t, dim=(0, 2, 3), keepdim=True) / batch_scale
                dW_hy = (dL_dlogits.T @ z_t) / batch_scale
                db_y = dL_dlogits.mean(dim=0)
                dF_direct = None
                if delta_f_total is not None:
                    dF_direct = (
                        torch.nn.grad.conv2d_input(
                            f_detached.shape,
                            self.W_xh,
                            q_t,
                            stride=1,
                            padding=0,
                        )
                        / batch_scale
                    )

                dL_dstate_old = torch.nn.grad.conv2d_input(
                    h_prev.shape,
                    self.W_hh,
                    q_t,
                    stride=1,
                    padding=self.padding,
                )
                indirect_scale = torch.sum(dL_dstate_old * s_tilde) / batch_scale
                dW_hh = dW_hh_direct + indirect_scale * theta_tilde_hh
                dW_xh = dW_xh_direct + indirect_scale * theta_tilde_xh
                db_h = db_h_direct + indirect_scale * theta_tilde_bh
                dF = None
                if theta_tilde_f is not None and dF_direct is not None:
                    dF = dF_direct + indirect_scale * theta_tilde_f

                nu_t = self._sample_rademacher(tuple(h_t.shape))
                state_old_perturbed = h_prev + s_tilde * eps_fd
                h_t_perturbed = _conv_rnn_step(
                    state_old_perturbed,
                    f_detached,
                    self.W_hh,
                    self.W_xh,
                    self.b_h,
                    self.padding,
                )
                state_deriv = (h_t_perturbed - h_t) / eps_fd
                tangent_signal = psi * nu_t
                theta_contrib_hh = torch.nn.grad.conv2d_weight(
                    h_prev,
                    self.W_hh.shape,
                    tangent_signal,
                    stride=1,
                    padding=self.padding,
                )
                theta_contrib_xh = torch.nn.grad.conv2d_weight(
                    f_detached,
                    self.W_xh.shape,
                    tangent_signal,
                    stride=1,
                    padding=0,
                )
                theta_contrib_bh = torch.sum(tangent_signal, dim=(0, 2, 3), keepdim=True)
                theta_contrib_f = None
                if theta_tilde_f is not None:
                    theta_contrib_f = torch.nn.grad.conv2d_input(
                        f_detached.shape,
                        self.W_xh,
                        tangent_signal,
                        stride=1,
                        padding=0,
                    )

                theta_norm_sq = (
                    torch.sum(theta_tilde_hh**2) + torch.sum(theta_tilde_xh**2) + torch.sum(theta_tilde_bh**2)
                )
                contrib_norm_sq = (
                    torch.sum(theta_contrib_hh**2)
                    + torch.sum(theta_contrib_xh**2)
                    + torch.sum(theta_contrib_bh**2)
                )
                if theta_tilde_f is not None and theta_contrib_f is not None:
                    theta_norm_sq = theta_norm_sq + torch.sum(theta_tilde_f**2)
                    contrib_norm_sq = contrib_norm_sq + torch.sum(theta_contrib_f**2)
                theta_norm = torch.sqrt(theta_norm_sq)
                state_norm = torch.sqrt(torch.sum(state_deriv**2))
                contrib_norm = torch.sqrt(contrib_norm_sq)
                nu_norm = torch.sqrt(torch.sum(nu_t**2))
                rho_0 = torch.sqrt((theta_norm + self.epsilon_stability) / (state_norm + self.epsilon_stability))
                rho_1 = torch.sqrt((contrib_norm + self.epsilon_stability) / (nu_norm + self.epsilon_stability))
                rho_0 = torch.clamp(rho_0, min=self.epsilon_stability)
                rho_1 = torch.clamp(rho_1, min=self.epsilon_stability)

                grads = [dW_hh, dW_xh, db_h, dW_hy, db_y]
                if dF is not None:
                    grads.append(dF)
                clipped = clip_gradients(grads, self.max_grad_norm)
                dW_hh, dW_xh, db_h, dW_hy, db_y = clipped[:5]
                if dF is not None:
                    dF = clipped[5]
                    delta_f_total = delta_f_total + dF

                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)

                s_tilde = rho_0 * state_deriv + rho_1 * nu_t
                theta_tilde_hh = theta_tilde_hh / rho_0 + theta_contrib_hh / rho_1
                theta_tilde_xh = theta_tilde_xh / rho_0 + theta_contrib_xh / rho_1
                theta_tilde_bh = theta_tilde_bh / rho_0 + theta_contrib_bh / rho_1
                if theta_tilde_f is not None and theta_contrib_f is not None:
                    theta_tilde_f = theta_tilde_f / rho_0 + theta_contrib_f / rho_1
                h_prev = h_t

        if self.train_encoder and delta_f_total is not None:
            self.encoder.zero_grad(set_to_none=True)
            f.backward(delta_f_total)
            grads = [param.grad for param in self.encoder.parameters() if param.grad is not None]
            if grads:
                grads = clip_gradients(grads, self.max_grad_norm)
                with torch.no_grad():
                    for param, grad in zip(self.encoder.parameters(), grads):
                        param.add_(-self.eta * grad)

        avg_loss = None if total_loss is None else (total_loss / weight_norm)
        return avg_loss, h_prev.detach()

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        avg_loss, h_last = self._train_batch_core(inputs, targets, h_prev_batch, return_loss=True)
        if avg_loss is None:
            return 0.0, h_last
        return float(avg_loss.item()), h_last

    def train_batch_noloss(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        _, h_last = self._train_batch_core(inputs, targets, h_prev_batch, return_loss=False)
        return h_last

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        inputs = self._format_spatial_tensor(inputs)
        with torch.no_grad():
            f = self.encoder(inputs)
            f = self._format_spatial_tensor(f)
            batch_size = int(inputs.shape[0])
            if h_prev_cycle is None:
                h_prev = self.get_zero_hidden_state(batch_size, f.shape[2], f.shape[3])
            else:
                h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
                h_prev = self._format_spatial_tensor(h_prev)
            outputs: List[torch.Tensor] = []
            for _ in range(self.steps):
                h_prev = _conv_rnn_step(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                outputs.append(_readout_logits(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


class TorchSnApConvRNN:
    """
    Dense-network SnAp-1 approximation for the shared ConvRNN tasks.

    The recurrent convolution is dense across channels, so this keeps the
    level-1 channel-local trace and uses pooled spatial statistics to avoid
    a full RTRL-sized eligibility tensor.
    """

    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        snap_level: int = 1,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
    ) -> None:
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        if int(snap_level) != 1:
            raise ValueError("Only SnAp-1 is supported for the dense shared ConvRNN.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.snap_level = int(snap_level)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))
        self.use_channels_last = False
        self.step_weights: torch.Tensor | None = None

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        if self.use_channels_last:
            self.encoder = self.encoder.to(memory_format=torch.channels_last)
        self.enc_channels = enc_channels
        self.W_xh = to_tensor(
            rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
            self.device,
        )
        self.W_hh = to_tensor(
            rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                np.float32
            ),
            self.device,
        )
        self.b_h = torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device)
        self.W_hy = to_tensor(
            rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1,
            self.device,
        )
        self.b_y = torch.zeros((output_size,), dtype=torch.float32, device=self.device)

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
        self.W_hh = to_tensor(
            rng.standard_normal(self.W_hh.shape).astype(np.float32) * std_dev,
            self.device,
        )

    def reset_learning_state(self) -> None:
        return

    def reset_state_buffers(self) -> None:
        return

    def reset_optimizer(self) -> None:
        return

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)
        eps = 1e-12

        if self.train_encoder:
            f = self.encoder(inputs)
            f_detached = f.detach()
        else:
            with torch.no_grad():
                f = self.encoder(inputs)
            f_detached = f

        if h_prev_batch is None:
            h_prev = torch.zeros(
                (batch_size, self.hidden_size, f_detached.shape[2], f_detached.shape[3]),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            h_prev = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        patch_size = self.hidden_size * self.kernel_size * self.kernel_size
        h_trace = torch.zeros((batch_size, self.hidden_size, patch_size), dtype=torch.float32, device=self.device)
        x_trace = torch.zeros(
            (batch_size, self.hidden_size, f_detached.shape[1]),
            dtype=torch.float32,
            device=self.device,
        )
        b_trace = torch.zeros((batch_size, self.hidden_size), dtype=torch.float32, device=self.device)
        total_loss = torch.zeros((), device=self.device)
        delta_f_total = torch.zeros_like(f_detached) if self.train_encoder else None
        center = self.kernel_size // 2
        batch_scale = max(batch_size, 1)

        with torch.no_grad():
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                h_t = _conv_rnn_step(h_prev, f_detached, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_t, self.W_hy, self.b_y)
                y_true_t = targets[:, :, t]

                if self.loss_mode == "ce":
                    probs = softmax(logits)
                    dL_dlogits = (probs - y_true_t) * step_weight
                    loss_t = step_weight * -torch.mean(torch.sum(y_true_t * torch.log(probs + eps), dim=1))
                else:
                    error = logits - y_true_t
                    dL_dlogits = error * step_weight
                    loss_t = step_weight * 0.5 * torch.mean(torch.sum(error**2, dim=1))
                total_loss = total_loss + loss_t

                dL_dh = dL_dlogits @ self.W_hy
                dL_dh = dL_dh.view(batch_size, self.hidden_size, 1, 1)
                dL_dh = dL_dh.expand_as(h_t) / float(h_t.shape[2] * h_t.shape[3])
                psi = 1.0 - h_t**2
                psi_flat = psi.reshape(batch_size, self.hidden_size, -1)
                psi_mean = psi_flat.mean(dim=2)
                self_recur = torch.diagonal(self.W_hh[:, :, center, center]).reshape(1, self.hidden_size, 1)

                h_patches = F.unfold(h_prev, kernel_size=self.kernel_size, padding=self.padding)
                f_flat = f_detached.reshape(batch_size, f_detached.shape[1], -1)
                direct_h = torch.einsum("bhl,bpl->bhp", psi_flat, h_patches) / float(h_patches.shape[-1])
                direct_x = torch.einsum("bhl,bcl->bhc", psi_flat, f_flat) / float(f_flat.shape[-1])

                h_trace = direct_h + psi_mean[:, :, None] * self_recur * h_trace
                x_trace = direct_x + psi_mean[:, :, None] * self_recur * x_trace
                b_trace = psi_mean + psi_mean * self_recur.squeeze(-1) * b_trace

                l_pool = dL_dh.mean(dim=(2, 3))
                dW_hh = torch.einsum("bh,bhp->hp", l_pool, h_trace).reshape(self.W_hh.shape) / batch_scale
                dW_xh = torch.einsum("bh,bhc->hc", l_pool, x_trace).reshape(self.W_xh.shape) / batch_scale
                db_h = torch.sum(l_pool * b_trace, dim=0).reshape(1, self.hidden_size, 1, 1) / batch_scale
                z_t = h_t.mean(dim=(2, 3))
                dW_hy = (dL_dlogits.T @ z_t) / batch_scale
                db_y = dL_dlogits.mean(dim=0)

                grads = [dW_hh, dW_xh, db_h, dW_hy, db_y]
                dW_hh, dW_xh, db_h, dW_hy, db_y = clip_gradients(grads, self.max_grad_norm)

                if delta_f_total is not None:
                    q_t = psi * dL_dh
                    delta_f = (
                        torch.nn.grad.conv2d_input(
                            f_detached.shape,
                            self.W_xh,
                            q_t,
                            stride=1,
                            padding=0,
                        )
                        / batch_scale
                    )
                    delta_f_total = delta_f_total + delta_f

                self.W_hh.add_(-self.eta * dW_hh)
                self.W_xh.add_(-self.eta * dW_xh)
                self.b_h.add_(-self.eta * db_h)
                self.W_hy.add_(-self.eta * dW_hy)
                self.b_y.add_(-self.eta * db_y)
                h_prev = h_t

        if self.train_encoder and delta_f_total is not None:
            self.encoder.zero_grad(set_to_none=True)
            f.backward(delta_f_total)
            grads = [param.grad for param in self.encoder.parameters() if param.grad is not None]
            if grads:
                grads = clip_gradients(grads, self.max_grad_norm)
                with torch.no_grad():
                    for param, grad in zip(self.encoder.parameters(), grads):
                        param.add_(-self.eta * grad)

        avg_loss = None if total_loss is None else (total_loss / weight_norm)
        return avg_loss, h_prev.detach()

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        with torch.no_grad():
            f = self.encoder(inputs)
            batch_size = int(inputs.shape[0])
            if h_prev_cycle is None:
                h_prev = self.get_zero_hidden_state(batch_size, f.shape[2], f.shape[3])
            else:
                h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
            outputs: List[torch.Tensor] = []
            for _ in range(self.steps):
                h_prev = _conv_rnn_step(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                outputs.append(_readout_logits(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


class TorchBPTTConvRNN(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        loss_mode: str = "ce",
        max_grad_norm: float = 5.0,
        tbptt_steps: int | None = None,
        time_normalization: bool = True,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if loss_mode not in {"ce", "mse"}:
            raise ValueError("loss_mode must be 'ce' or 'mse'.")
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.loss_mode = loss_mode
        self.max_grad_norm = float(max_grad_norm)
        self.tbptt_steps = None if tbptt_steps is None else int(tbptt_steps)
        self.time_normalization = bool(time_normalization)
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))
        self.step_weights: torch.Tensor | None = None

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        self.W_xh = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
                self.device,
            )
        )
        self.W_hh = torch.nn.Parameter(
            to_tensor(
                rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                    np.float32
                ),
                self.device,
            )
        )
        self.b_h = torch.nn.Parameter(torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device))
        self.W_hy = torch.nn.Parameter(
            to_tensor(rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1, self.device)
        )
        self.b_y = torch.nn.Parameter(torch.zeros((output_size,), dtype=torch.float32, device=self.device))
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)

    def reset_optimizer(self) -> None:
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.eta)

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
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
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        step_weights = self.step_weights
        if step_weights is not None and not torch.is_tensor(step_weights):
            step_weights = to_tensor(step_weights, self.device, dtype=torch.float32)
        weight_norm = float(step_weights.sum().item()) if step_weights is not None else float(time_steps)
        weight_norm = max(weight_norm, 1.0)

        tbptt_steps = 0 if self.tbptt_steps is None else int(self.tbptt_steps)
        use_tbptt = 0 < tbptt_steps < time_steps
        eps = 1e-12

        if not use_tbptt:
            self.optimizer.zero_grad(set_to_none=True)
            if self.train_encoder:
                f = self.encoder(inputs)
            else:
                with torch.no_grad():
                    f = self.encoder(inputs)
            if h_prev_batch is None:
                h_state = torch.zeros(
                    (batch_size, self.hidden_size, f.shape[2], f.shape[3]),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                h_state = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

            total_loss = torch.zeros((), device=self.device)
            for t in range(time_steps):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                h_state = _conv_rnn_step(h_state, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_state, self.W_hy, self.b_y)
                y_true_t = targets[:, :, t]
                if self.loss_mode == "ce":
                    probs = softmax(logits)
                    loss_t = -torch.sum(y_true_t * torch.log(probs + eps), dim=1).mean()
                else:
                    error = logits - y_true_t
                    loss_t = 0.5 * torch.sum(error**2, dim=1).mean()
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
                torch.nn.utils.clip_grad_norm_(self.parameters(), clip_norm)
            self.optimizer.step()

            avg_loss = float(scaled_loss.item())
            return avg_loss, h_state.detach()

        total_loss_value = 0.0
        if h_prev_batch is None:
            h_state = None
        else:
            h_state = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        for start in range(0, time_steps, tbptt_steps):
            self.optimizer.zero_grad(set_to_none=True)
            if self.train_encoder:
                f = self.encoder(inputs)
            else:
                with torch.no_grad():
                    f = self.encoder(inputs)
            if h_state is None:
                h_state = torch.zeros(
                    (batch_size, self.hidden_size, f.shape[2], f.shape[3]),
                    dtype=torch.float32,
                    device=self.device,
                )
            chunk_loss = torch.zeros((), device=self.device)
            end = min(time_steps, start + tbptt_steps)
            for t in range(start, end):
                step_weight = step_weights[t] if step_weights is not None else 1.0
                h_state = _conv_rnn_step(h_state, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                logits = _readout_logits(h_state, self.W_hy, self.b_y)
                y_true_t = targets[:, :, t]
                if self.loss_mode == "ce":
                    probs = softmax(logits)
                    loss_t = -torch.sum(y_true_t * torch.log(probs + eps), dim=1).mean()
                else:
                    error = logits - y_true_t
                    loss_t = 0.5 * torch.sum(error**2, dim=1).mean()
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
                torch.nn.utils.clip_grad_norm_(self.parameters(), clip_norm)
            self.optimizer.step()

            total_loss_value += float(chunk_loss.detach().item())
            h_state = h_state.detach()

        avg_loss_scale = weight_norm if self.time_normalization else 1.0
        avg_loss = total_loss_value / max(avg_loss_scale, 1.0)
        return avg_loss, h_state.detach()

    def forward_cycle(
        self, inputs_cycle: np.ndarray | torch.Tensor, h_prev_cycle: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs = to_tensor(inputs_cycle, self.device, dtype=torch.float32)
        with torch.no_grad():
            f = self.encoder(inputs)
            batch_size = int(inputs.shape[0])
            if h_prev_cycle is None:
                h_prev = torch.zeros(
                    (batch_size, self.hidden_size, f.shape[2], f.shape[3]),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                h_prev = to_tensor(h_prev_cycle, self.device, dtype=torch.float32)
            outputs: List[torch.Tensor] = []
            for _ in range(self.steps):
                h_prev = _conv_rnn_step(h_prev, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                outputs.append(_readout_logits(h_prev, self.W_hy, self.b_y))
        return outputs, h_prev


def build_chunk_schedule(time_steps: int, parts: int) -> List[Tuple[int, int]]:
    time_steps = max(1, int(time_steps))
    parts = max(1, int(parts))
    step = max(1, time_steps // parts)
    total_parts = parts + (1 if parts * step < time_steps else 0)

    schedule: List[Tuple[int, int]] = []
    for idx in range(total_parts):
        start = idx * step
        if start >= time_steps:
            break
        end = min(time_steps, start + step)
        schedule.append((start, end))

    if not schedule:
        schedule = [(0, time_steps)]
    elif schedule[-1][1] < time_steps:
        schedule.append((schedule[-1][1], time_steps))
    return schedule


class ClassOracleBuffer:
    def __init__(
        self,
        num_classes: int,
        max_parts: int,
        momentum: float = 1.0,
    ) -> None:
        self.num_classes = int(num_classes)
        self.momentum = float(np.clip(momentum, 1e-4, 1.0))
        self._storage = np.full(
            (self.num_classes, max_parts, self.num_classes),
            1.0 / float(self.num_classes),
            dtype=np.float32,
        )

    def ensure(self, required_parts: int) -> None:
        if required_parts <= self._storage.shape[1]:
            return
        extra = required_parts - self._storage.shape[1]
        filler = np.full(
            (self.num_classes, extra, self.num_classes),
            1.0 / float(self.num_classes),
            dtype=np.float32,
        )
        self._storage = np.concatenate([self._storage, filler], axis=1)

    def get(self, labels: np.ndarray, idx: int) -> np.ndarray:
        labels = labels.astype(np.int64)
        idx = int(min(idx, self._storage.shape[1] - 1))
        oracle = self._storage[labels, idx]
        return oracle.T

    def update(
        self,
        labels: np.ndarray,
        idx: int,
        probs: np.ndarray,
        preds: np.ndarray,
    ) -> None:
        if probs.ndim != 2:
            raise ValueError("Expected probs with shape (classes, batch).")
        labels = labels.astype(np.int64)
        preds = preds.astype(np.int64)
        idx = int(min(idx, self._storage.shape[1] - 1))

        filled = np.zeros(self.num_classes, dtype=bool)
        for col, (y, y_hat) in enumerate(zip(labels, preds)):
            if y < 0 or y >= self.num_classes:
                continue
            if filled[y]:
                continue
            if y_hat == y:
                continue
            current = probs[:, col]
            if self.momentum >= 0.999:
                new = current
            else:
                old = self._storage[y, idx]
                new = (1.0 - self.momentum) * old + self.momentum * current
            self._storage[y, idx] = new
            filled[y] = True


class OracleBufferStore:
    _buffers: Dict[str, ClassOracleBuffer] = {}

    # Reuse an existing oracle buffer when possible, otherwise create one for this dataset key.
    # The buffer is resized lazily and its momentum is refreshed when it is reused.
    # This keeps the shared oracle state consistent across model instances.
    @classmethod
    def get(
        cls,
        key: str,
        num_classes: int,
        max_parts: int,
        momentum: float,
    ) -> ClassOracleBuffer:
        buf = cls._buffers.get(key)
        if buf is None or buf.num_classes != num_classes:
            buf = ClassOracleBuffer(num_classes, max_parts, momentum)
            cls._buffers[key] = buf
        else:
            buf.momentum = float(np.clip(momentum, 1e-4, 1.0))
            buf.ensure(max_parts)
        return buf

    # Reset either a single oracle buffer or the entire shared store.
    # Passing `None` clears every dataset entry; otherwise only the requested key is removed.
    # This is mainly used when starting a fresh training run.
    @classmethod
    def reset(cls, key: str | None = None) -> None:
        if key is None:
            cls._buffers.clear()
        else:
            cls._buffers.pop(key, None)


# Proximal regularizer that tracks the FPTT shadow and dual states (sm/lm).
class FPTTRegularizer:
    def __init__(
        self,
        named_params: Iterable[Tuple[str, nn.Parameter]],
        alpha: float,
        beta: float,
        rho: float,
        lmbda: float = 1.0,
    ) -> None:
        self.alpha = max(1e-8, float(alpha))
        self.beta = max(0.0, float(beta))
        self.rho = float(rho)
        self.lmbda = float(lmbda)

        self._state: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, param in named_params:
            sm = param.detach().clone()
            lm = torch.zeros_like(param)
            self._state[name] = {"param": param, "sm": sm, "lm": lm}

        self._device = (
            next(iter(self._state.values()))["param"].device
            if self._state
            else torch.device("cpu")
        )

    def reset(self) -> None:
        for state in self._state.values():
            state["sm"].copy_(state["param"].detach())
            state["lm"].zero_()

    def loss(self, lmbda: float | None = None) -> torch.Tensor:
        if not self._state:
            return torch.zeros((), device=self._device)
        scale = float(self.lmbda if lmbda is None else lmbda)
        reg = torch.zeros((), device=self._device)
        for state in self._state.values():
            param = state["param"]
            sm = state["sm"]
            lm = state["lm"]
            reg = reg + (self.rho - 1.0) * torch.sum(param * lm)
            reg = reg + scale * 0.5 * self.alpha * torch.sum((param - sm) ** 2)
        return reg

    def step(self) -> None:
        if not self._state:
            return
        with torch.no_grad():
            for state in self._state.values():
                param = state["param"]
                sm = state["sm"]
                lm = state["lm"]
                delta = param.detach() - sm
                lm.add_(-self.alpha * delta)
                sm.mul_(1.0 - self.beta)
                sm.add_(self.beta * param.detach() - (self.beta / self.alpha) * lm)


# Strict FPTT convolutional classifier with chunked optimization and shared oracle buffers.
class StrictFPTTConvClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        enc_channels: Tuple[int, int],
        hidden_channels: int,
        output_size: int,
        steps: int = 8,
        eta: float = 1e-3,
        parts: int = 6,
        clip: float = 1.0,
        alpha: float = 0.1,
        beta: float = 0.5,
        rho: float = 0.0,
        lmbda: float = 1.0,
        oracle_momentum: float = 1.0,
        warmup_epochs: int = 20,
        oracle_id: str = "default",
        use_oracle: bool = True,
        train_encoder: bool = False,
        seed: int | None = None,
        device: torch.device | str | None = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.device = resolve_device(device)
        self.hidden_size = int(hidden_channels)
        self.input_size = int(in_channels)
        self.output_size = int(output_size)
        self.eta = float(eta)
        self.parts = max(1, int(parts))
        self.grad_clip = max(0.0, float(clip))
        self.train_encoder = bool(train_encoder)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.steps = max(1, int(steps))

        self.encoder = SimpleCNNEncoder(in_channels, enc_channels, kernel_size=self.kernel_size).to(self.device)
        self.W_xh = nn.Parameter(
            to_tensor(
                rng.standard_normal((hidden_channels, enc_channels[1], 1, 1)).astype(np.float32) * 0.1,
                self.device,
            )
        )
        self.W_hh = nn.Parameter(
            to_tensor(
                rng.standard_normal((hidden_channels, hidden_channels, self.kernel_size, self.kernel_size)).astype(
                    np.float32
                ),
                self.device,
            )
        )
        self.b_h = nn.Parameter(torch.zeros((1, hidden_channels, 1, 1), dtype=torch.float32, device=self.device))
        self.W_hy = nn.Parameter(
            to_tensor(rng.standard_normal((output_size, hidden_channels)).astype(np.float32) * 0.1, self.device)
        )
        self.b_y = nn.Parameter(torch.zeros((output_size,), dtype=torch.float32, device=self.device))

        self.optimizer = optim.SGD(self.parameters(), lr=self.eta)
        self._regularizer = FPTTRegularizer(
            list(self.named_parameters()),
            alpha,
            beta,
            rho,
            lmbda=lmbda,
        )
        self.current_epoch = 0

        self.oracle_momentum = float(np.clip(oracle_momentum, 1e-4, 1.0))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.oracle_id = oracle_id
        self.use_oracle = bool(use_oracle)

        self._uniform_template = torch.full(
            (1, self.output_size),
            1.0 / float(self.output_size),
            dtype=torch.float32,
            device=self.device,
        )

    def initialize_weights_with_gain(self, g: float, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        fan_in = self.hidden_size * self.kernel_size * self.kernel_size
        std_dev = g / math.sqrt(fan_in)
        with torch.no_grad():
            self.W_hh.copy_(to_tensor(rng.standard_normal(self.W_hh.shape) * std_dev, self.device))

    def reset_state_buffers(self) -> None:
        self._regularizer.reset()

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def forward_cycle(
        self, inputs: np.ndarray | torch.Tensor, h_prev: np.ndarray | torch.Tensor | None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        inputs_t = to_tensor(inputs, self.device, dtype=torch.float32)
        with torch.no_grad():
            f = self.encoder(inputs_t)
            batch_size = int(inputs_t.shape[0])
            if h_prev is None:
                h_state = torch.zeros(
                    (batch_size, self.hidden_size, f.shape[2], f.shape[3]),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                h_state = to_tensor(h_prev, self.device, dtype=torch.float32)
            outputs: List[torch.Tensor] = []
            for _ in range(self.steps):
                h_state = _conv_rnn_step(h_state, f, self.W_hh, self.W_xh, self.b_h, self.padding)
                outputs.append(_readout_logits(h_state, self.W_hy, self.b_y))
        return outputs, h_state

    def train_batch(
        self,
        inputs_batch: np.ndarray | torch.Tensor,
        targets_batch: np.ndarray | torch.Tensor,
        h_prev_batch: np.ndarray | torch.Tensor | None,
    ) -> Tuple[float, torch.Tensor]:
        inputs = to_tensor(inputs_batch, self.device, dtype=torch.float32)
        targets = to_tensor(targets_batch, self.device, dtype=torch.float32)
        batch_size = int(inputs.shape[0])
        time_steps = int(targets.shape[2])
        schedule = build_chunk_schedule(time_steps, self.parts)
        total_chunks = len(schedule)
        if total_chunks == 0:
            return 0.0, h_prev_batch

        with torch.no_grad():
            f_shape = self.encoder(inputs).shape
        if h_prev_batch is None:
            h_state = torch.zeros(
                (batch_size, self.hidden_size, f_shape[2], f_shape[3]),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            h_state = to_tensor(h_prev_batch, self.device, dtype=torch.float32)

        labels = targets[:, :, -1]
        label_indices = torch.argmax(labels, dim=1).detach().cpu().numpy().astype(np.int64)
        oracle_cutoff = max(0, min(self.parts - 1, total_chunks - 1))
        oracle: ClassOracleBuffer | None = None
        warmup = self.current_epoch < self.warmup_epochs
        if self.use_oracle:
            oracle = OracleBufferStore.get(
                self.oracle_id,
                self.output_size,
                self.parts,
                self.oracle_momentum,
            )
            oracle.ensure(total_chunks)

        total_loss = 0.0
        for chunk_idx, (start, end) in enumerate(schedule):
            if self.train_encoder:
                f = self.encoder(inputs)
            else:
                with torch.no_grad():
                    f = self.encoder(inputs)
            for _ in range(start, end):
                h_state = _conv_rnn_step(h_state, f, self.W_hh, self.W_xh, self.b_h, self.padding)
            logits = _readout_logits(h_state, self.W_hy, self.b_y)
            log_probs = torch.log_softmax(logits, dim=1)
            probs = torch.softmax(logits, dim=1)

            alpha = float(chunk_idx + 1) / float(max(1, total_chunks))
            oracle_active = (oracle is not None) and (chunk_idx < oracle_cutoff)
            oracle_weight = (1.0 - alpha) if oracle_active else 0.0
            surrogate = None
            if oracle_active:
                if warmup:
                    surrogate = self._uniform_template.expand_as(labels)
                else:
                    surrogate_np = oracle.get(label_indices, chunk_idx)
                    surrogate = torch.from_numpy(surrogate_np.T).to(self.device)
            mix_target = labels if surrogate is None else alpha * labels + oracle_weight * surrogate

            loss_ce = torch.sum(-mix_target * log_probs, dim=1).mean()
            loss = loss_ce + self._regularizer.loss()
            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                clip_grad_norm_(self.parameters(), self.grad_clip)
            self.optimizer.step()
            self._regularizer.step()
            total_loss += float(loss_ce.item())
            h_state = h_state.detach()

            if oracle_active and (not warmup) and (surrogate is not None) and (oracle is not None):
                probs_np = probs.detach().cpu().numpy().T
                preds = np.argmax(probs_np, axis=0)
                oracle.update(label_indices, chunk_idx, probs_np, preds)

        return total_loss / max(1, total_chunks), h_state.detach()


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
    if hasattr(model, "encoder"):
        params["enc_conv1_w"] = model.encoder.conv1.weight.detach().cpu().numpy().copy()
        params["enc_conv1_b"] = model.encoder.conv1.bias.detach().cpu().numpy().copy()
        params["enc_conv2_w"] = model.encoder.conv2.weight.detach().cpu().numpy().copy()
        params["enc_conv2_b"] = model.encoder.conv2.bias.detach().cpu().numpy().copy()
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
            setattr(model, name, np.asarray(value, dtype=np.float32))
    if hasattr(model, "encoder"):
        with torch.no_grad():
            model.encoder.conv1.weight.copy_(to_tensor(params["enc_conv1_w"], model.encoder.conv1.weight.device))
            model.encoder.conv1.bias.copy_(to_tensor(params["enc_conv1_b"], model.encoder.conv1.bias.device))
            model.encoder.conv2.weight.copy_(to_tensor(params["enc_conv2_w"], model.encoder.conv2.weight.device))
            model.encoder.conv2.bias.copy_(to_tensor(params["enc_conv2_b"], model.encoder.conv2.bias.device))
    if hasattr(model, "reset_optimizer"):
        model.reset_optimizer()
    elif hasattr(model, "optimizer") and hasattr(model.optimizer, "state"):
        model.optimizer.state.clear()


def extract_model_hparams(model: Any) -> Dict[str, Any]:
    hparams: Dict[str, Any] = {}

    for attr in ("eta", "loss_mode", "max_grad_norm", "time_normalization", "tbptt_steps", "runtime_opt", "cola_impl", "train_encoder"):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if isinstance(value, (int, float, bool, str)) or value is None:
                hparams[attr] = value
            else:
                try:
                    hparams[attr] = float(value)
                except Exception:
                    hparams[attr] = str(value)

    # E-Prop / RFLO (Conv variant)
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

    # Strict FPTT (Conv variant)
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

    return hparams


def build_lyapunov_driver(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    max_samples: int = 32,
) -> torch.Tensor:
    """Pick a representative encoded or raw sample for Lyapunov evaluation."""
    device = resolve_device(getattr(model, "device", None))
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    inputs_t = ensure_channels_last_4d(inputs_t, bool(getattr(model, "use_channels_last", False)))
    if inputs_t.ndim == 3:
        inputs_t = inputs_t.unsqueeze(0)
    sample_count = min(max_samples, inputs_t.shape[0])
    samples = inputs_t[:sample_count]
    if sample_count <= 1:
        return samples
    flat = samples.reshape(sample_count, -1)
    norms = torch.norm(flat, dim=1)
    median_idx = torch.argsort(norms)[sample_count // 2]
    return samples[median_idx : median_idx + 1]


def calculate_lyapunov_exponent_conv(
    model: Any,
    driver_input: torch.Tensor,
    steps: int | None = None,
    eps: float = 1e-8,
    num_vectors: int | None = None,
    driver_is_encoded: bool | None = None,
) -> float:
    """Estimate the largest Lyapunov exponent of the conv-RNN hidden dynamics."""
    custom_lyapunov = getattr(model, "calculate_lyapunov_exponent", None)
    if callable(custom_lyapunov):
        return float(custom_lyapunov(driver_input, steps=steps, eps=eps, num_vectors=num_vectors))
    steps = int(steps or getattr(model, "steps", 8))
    steps = max(steps, LYAPUNOV_MIN_STEPS)
    device = resolve_device(getattr(model, "device", None))
    W_hh = to_tensor(getattr(model, "W_hh"), device=device, dtype=torch.float64)
    W_xh = to_tensor(getattr(model, "W_xh"), device=device, dtype=torch.float64)
    b_h = to_tensor(getattr(model, "b_h"), device=device, dtype=torch.float64)
    padding = int(getattr(model, "padding", 1))

    driver = to_tensor(driver_input, device=device, dtype=torch.float32)
    driver = ensure_channels_last_4d(driver, bool(getattr(model, "use_channels_last", False)))
    if driver.ndim == 3:
        driver = driver.unsqueeze(0)
    f: torch.Tensor
    if driver_is_encoded is True:
        f = driver
    else:
        encoder = getattr(model, "encoder", None)
        enc_in_channels = getattr(getattr(encoder, "conv1", None), "in_channels", None)
        enc_out_channels = getattr(getattr(encoder, "conv2", None), "out_channels", None)
        needs_encoding = True
        if driver_is_encoded is None:
            if enc_out_channels is not None and driver.shape[1] == enc_out_channels:
                if enc_in_channels is None or driver.shape[1] != enc_in_channels:
                    needs_encoding = False
            if enc_in_channels is not None and driver.shape[1] == enc_in_channels:
                needs_encoding = True
        if needs_encoding:
            with torch.no_grad():
                f = model.encoder(driver)
        else:
            f = driver
    f = f.to(dtype=torch.float64)

    h = torch.zeros((1, W_hh.shape[0], f.shape[2], f.shape[3]), device=device, dtype=torch.float64)
    if num_vectors is None:
        num_vectors = int(getattr(model, "lyap_vectors", 1))
    num_vectors = max(1, min(int(num_vectors), h.numel()))
    vecs = torch.randn((num_vectors,) + h.shape, dtype=torch.float64, device=device)
    vecs_flat = vecs.reshape(num_vectors, -1).T
    Q, _ = torch.linalg.qr(vecs_flat, mode="reduced")
    vecs = Q.T.reshape((num_vectors,) + h.shape)
    log_diag_sum = torch.zeros((num_vectors,), dtype=torch.float64, device=device)

    for _ in range(steps):
        # Benettin-style JVP + QR to track growth of perturbation vectors.
        h = h.detach()
        vecs = vecs.detach()

        jv_list: List[torch.Tensor] = []
        h_next: torch.Tensor | None = None
        with torch.enable_grad():
            h_req = h.detach().requires_grad_(True)

            def step_fn(h_in: torch.Tensor) -> torch.Tensor:
                return _conv_rnn_step(h_in, f, W_hh, W_xh, b_h, padding)

            for idx in range(num_vectors):
                v = vecs[idx]
                h_out, jv = torch.autograd.functional.jvp(step_fn, (h_req,), (v,), create_graph=False)
                if h_next is None:
                    h_next = h_out
                jv_list.append(jv)

        if h_next is None:
            return float("nan")
        jv_mat = torch.stack([jv.reshape(-1) for jv in jv_list], dim=1)
        Q, R = torch.linalg.qr(jv_mat, mode="reduced")
        diag = torch.diagonal(R)
        if not torch.all(torch.isfinite(diag)):
            return float("nan")
        log_diag_sum += torch.log(torch.abs(diag) + eps)
        vecs = Q.T.reshape((num_vectors,) + h.shape)
        h = h_next.detach()

    lyaps = log_diag_sum / max(steps, 1)
    return float(torch.max(lyaps).item())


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
) -> Dict[str, float]:
    """Train one conv-RNN model across all minibatches for the requested epochs."""
    rng = np.random.default_rng(seed)
    device = DEFAULT_DEVICE
    if hasattr(model, "device"):
        device = resolve_device(getattr(model, "device"))
    if hasattr(model, "W_hh") and torch.is_tensor(getattr(model, "W_hh")):
        device = getattr(model, "W_hh").device
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    time_steps = int(targets_t.shape[2])
    output_size = int(targets_t.shape[1])
    if step_weights is not None and step_weights.shape[0] != time_steps:
        raise ValueError("step_weights length must match the sequence length.")
    if hasattr(model, "step_weights"):
        model.step_weights = (
            to_tensor(step_weights, device=device, dtype=torch.float32)
            if step_weights is not None
            else None
        )

    metric_totals: Dict[str, float] = {}
    metric_batches = 0

    # FPTT surrogate targets are accumulated across batches and refreshed once per epoch.
    for epoch in range(int(epochs)):
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch + epoch_offset)
        if use_surrogates and hasattr(model, "enable_fptt_surrogates"):
            if getattr(model, "fptt_Q_prev", None) is None:
                Q0 = torch.full(
                    (output_size, time_steps),
                    1.0 / output_size,
                    dtype=torch.float32,
                    device=device,
                )
                model.enable_fptt_surrogates(time_steps, output_size, Q0)
            if hasattr(model, "reset_fptt_epoch_accumulators"):
                model.reset_fptt_epoch_accumulators(time_steps, output_size)

        for inputs_batch, targets_batch in iterate_minibatches(inputs_t, targets_t, batch_size, rng):
            if (
                isinstance(model, TorchCOLAConvRNN)
                and model.runtime_opt == "cuda_graph"
                and int(inputs_batch.shape[0]) == int(batch_size)
            ):
                model.train_batch_cuda_graph(inputs_batch, targets_batch)
            else:
                if isinstance(model, TorchCOLAConvRNN):
                    model.train_batch_noloss(inputs_batch, targets_batch, None)
                else:
                    model.train_batch(inputs_batch, targets_batch, None)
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

        if use_surrogates and hasattr(model, "finalize_fptt_epoch"):
            model.finalize_fptt_epoch()
    if metric_batches <= 0:
        return {}
    return {key: value / float(metric_batches) for key, value in metric_totals.items()}


def evaluate_classifier_final_step(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int,
) -> Tuple[float, float]:
    """Evaluate classification accuracy using only the final recurrent step."""
    total_loss = 0.0
    total_samples = 0
    correct = 0
    eps = 1e-12

    device = resolve_device(getattr(model, "device", None))
    inputs_t = to_tensor(inputs, device=device, dtype=torch.float32)
    targets_t = to_tensor(targets, device=device, dtype=torch.float32)
    labels_t = to_tensor(labels, device=device, dtype=torch.long)

    for start_idx in range(0, inputs_t.shape[0], batch_size):
        end_idx = min(start_idx + batch_size, inputs_t.shape[0])
        input_batch = inputs_t[start_idx:end_idx]
        target_batch = targets_t[start_idx:end_idx]
        label_batch = labels_t[start_idx:end_idx]
        current_batch = int(input_batch.shape[0])

        outputs_seq, _ = model.forward_cycle(input_batch, None)
        outputs_stack = torch.stack(outputs_seq, dim=1)
        final_logits = outputs_stack[:, -1, :]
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


def predict_classifier_final_step(
    model: Any,
    inputs: np.ndarray | torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    if inputs is None or inputs.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    device = resolve_device(getattr(model, "device", None))
    total = int(inputs.shape[0])
    preds_out: List[torch.Tensor] = []
    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        if torch.is_tensor(inputs):
            batch = inputs[start_idx:end_idx].to(device=device, dtype=torch.float32)
        else:
            batch = to_tensor(inputs[start_idx:end_idx], device=device, dtype=torch.float32)
        outputs_seq, _ = model.forward_cycle(batch, None)
        outputs_stack = torch.stack(outputs_seq, dim=1)
        final_logits = outputs_stack[:, -1, :]
        preds = torch.argmax(final_logits, dim=1)
        preds_out.append(preds.detach().cpu())
    if not preds_out:
        return np.empty((0,), dtype=np.int64)
    return torch.cat(preds_out, dim=0).numpy()


def scan_gains_classification(
    gains: np.ndarray,
    build_model: callable,
    train_inputs: np.ndarray | torch.Tensor,
    train_targets: np.ndarray | torch.Tensor,
    train_labels: np.ndarray | torch.Tensor,
    val_inputs: np.ndarray | torch.Tensor,
    val_targets: np.ndarray | torch.Tensor,
    val_labels: np.ndarray | torch.Tensor,
    batch_size: int,
    scan_epochs: int,
    seed: int,
    lyapunov_driver: torch.Tensor | None = None,
    use_surrogates: bool = False,
    step_weights: np.ndarray | torch.Tensor | None = None,
    plot_dir: Path | None = None,
    plot_tag: str | None = None,
    task_label: str | None = None,
    plot_show: bool = False,
    test_inputs: np.ndarray | torch.Tensor | None = None,
    test_targets: np.ndarray | torch.Tensor | None = None,
    test_labels: np.ndarray | torch.Tensor | None = None,
) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
    scan_g: List[float] = []
    scan_metric: List[float] = []
    scan_loss: List[float] = []
    scan_lyap_pre: List[float] = []
    scan_lyap_post: List[float] = []
    scan_rows: List[Dict[str, Any]] = []
    has_test_split = test_inputs is not None and test_targets is not None and test_labels is not None

    for g in gains:
        model = build_model()
        model.initialize_weights_with_gain(float(g), seed=seed)
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        init_params = extract_params(model)
        lambda_pre = float("nan")
        if lyapunov_driver is not None:
            lambda_pre = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
        train_batches(
            model,
            train_inputs,
            train_targets,
            batch_size,
            scan_epochs,
            seed + 1,
            use_surrogates=use_surrogates,
            step_weights=step_weights,
        )
        val_loss, val_acc = evaluate_classifier_final_step(
            model,
            val_inputs,
            val_targets,
            val_labels,
            batch_size,
        )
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
            lambda_post = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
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
            print(f"[SCAN] g={g:.3f} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f}{test_acc_label}")
        else:
            delta = lambda_post - lambda_pre
            print(
                f"[SCAN] g={g:.3f} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f}{test_acc_label} | "
                f"lyap=(pre:{lambda_pre:.4f}, post:{lambda_post:.4f}, d:{delta:.4f})"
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
        "val_acc": float(selected["val_acc"]),
        "val_loss": float(selected["val_loss"]),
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
            f"critical={len(selection['critical_rows'])} | band={selection['critical_band']:.4f}"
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


def run_classification_task(task_data: Dict[str, Any], args: Any, gains: np.ndarray) -> None:
    """Run the full CNN classification pipeline: scan gains, then train baselines."""
    set_global_seed(int(getattr(args, "seed", 0)))
    runtime_opt = configure_runtime_backend(args)
    cola_lambda_window = max(2, int(getattr(args, "cola_lambda_window", 50)))
    cola_alpha_rho = float(getattr(args, "cola_alpha_rho", 0.995))
    cola_impl = str(getattr(args, "cola_impl", "autodiff")).strip().lower()
    if cola_impl not in {"manual", "autodiff"}:
        raise ValueError(f"Unsupported cola_impl={cola_impl!r}.")
    channels_last = configure_channels_last(args)
    requested_methods = requested_method_filter()
    # Step 1: prepare data, time weights, and output directories.
    train_images_np = task_data["train_images"]
    train_labels_np = task_data["train_labels"]
    test_images_np = task_data["test_images"]
    test_labels_np = task_data["test_labels"]
    input_channels = int(task_data["input_channels"])
    output_size = int(task_data["output_size"])
    time_steps = int(getattr(args, "steps", 8))
    # `step_labels=fptt` enables surrogate targets and alternative time weighting.
    step_label_mode = str(getattr(args, "step_labels", "final")).lower()
    use_surrogates = step_label_mode == "fptt"
    if cola_impl == "autodiff" and use_surrogates:
        print("[WARN] Autodiff COLA path uses direct per-step objectives only; disabling FPTT soft labels.")
        use_surrogates = False
    time_weighting = task_data.get("time_weighting", getattr(args, "time_weighting", None))
    step_weights = build_time_weights(time_steps, time_weighting)
    task_label = task_data.get("task_name", getattr(args, "task", "Image Task"))
    plot_enabled = getattr(args, "plot", True)
    plot_dir = None
    plot_tag = None
    if plot_enabled:
        plot_dir, plot_tag = resolve_plot_context(args, task_label)

    train_targets_np = build_repeated_targets(train_labels_np, output_size, time_steps)
    test_targets_np = build_repeated_targets(test_labels_np, output_size, time_steps)

    device = DEFAULT_DEVICE
    train_images = to_tensor(train_images_np, device=device, dtype=torch.float32)
    train_targets = to_tensor(train_targets_np, device=device, dtype=torch.float32)
    train_labels = to_tensor(train_labels_np, device=device, dtype=torch.long)
    test_images = to_tensor(test_images_np, device=device, dtype=torch.float32)
    test_targets = to_tensor(test_targets_np, device=device, dtype=torch.float32)
    test_labels = to_tensor(test_labels_np, device=device, dtype=torch.long)
    train_images = ensure_channels_last_4d(train_images, channels_last)
    test_images = ensure_channels_last_4d(test_images, channels_last)
    step_weights_t = to_tensor(step_weights, device=device, dtype=torch.float32) if step_weights is not None else None

    rng = np.random.default_rng(args.seed)
    tr_inputs, tr_targets, tr_labels, val_inputs, val_targets, val_labels = split_train_val(
        train_images, train_targets, train_labels, 0.1, rng
    )
    train_inputs_fit = ensure_channels_last_4d(tr_inputs, channels_last)
    train_targets_fit = tr_targets
    train_labels_fit = tr_labels
    val_inputs = ensure_channels_last_4d(val_inputs, channels_last)
    test_images = ensure_channels_last_4d(test_images, channels_last)
    batches_per_epoch = math.ceil(int(train_inputs_fit.shape[0]) / args.batch_size)

    enc_channels = parse_channel_list(getattr(args, "enc_channels", None), (16, 32))

    run_mode = resolve_run_mode(args)
    run_config: Dict[str, Any] = {
        "task_id": getattr(args, "task", None),
        "task_type": "convrnn_classification",
        "task_name": task_label,
        "run_mode": run_mode,
        "seed": int(getattr(args, "seed", 0)),
        "epochs": int(getattr(args, "epochs", 0)),
        "scan_epochs": int(getattr(args, "scan_epochs", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "hidden": int(getattr(args, "hidden", 0)),
        "lr": float(getattr(args, "lr", 0.0)),
        "steps": int(time_steps),
        "time_weighting": time_weighting,
        "step_labels": step_label_mode,
        "cola_impl": cola_impl,
        "use_surrogates": bool(use_surrogates),
        "gains": [float(x) for x in np.asarray(gains).ravel().tolist()],
        "input_channels": int(input_channels),
        "output_size": int(output_size),
        "train_size": int(train_images.shape[0]),
        "val_size": int(val_inputs.shape[0]),
        "test_size": int(test_images.shape[0]),
        "device": str(device),
        "runtime_opt": runtime_opt,
        "channels_last": bool(channels_last),
        "enc_channels": list(enc_channels),
        "kernel_size": int(getattr(args, "kernel_size", 3)),
        "train_encoder": bool(getattr(args, "train_encoder", False)),
        "args": dict(vars(args)) if hasattr(args, "__dict__") else {},
        "argv": list(sys.argv),
        "eprop_feedback": EPROP_FEEDBACK,
        "eprop_seed": int(EPROP_SEED),
        "uoro_epsilon_perturbation": float(UORO_EPSILON_PERTURBATION),
        "uoro_epsilon_stability": float(UORO_EPSILON_STABILITY),
        "fptt_parts": int(FPTT_PARTS),
        "fptt_lambda": float(FPTT_LAMBDA),
        "fptt_oracle_momentum": float(FPTT_ORACLE_MOMENTUM),
        "fptt_warmup_epochs": int(FPTT_WARMUP_EPOCHS),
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
            "convrnn",
            "classification",
            _slugify(getattr(args, "task", task_label)),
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
            encoder = SimpleCNNEncoder(
                input_channels,
                enc_channels,
                kernel_size=getattr(args, "kernel_size", 3),
            )
            return TorchAutoDiffCOLAConvRNN(
                in_channels=input_channels,
                encoder=encoder,
                encoder_output_channels=enc_channels[1],
                hidden_channels=args.hidden,
                output_size=output_size,
                steps=time_steps,
                eta=args.lr,
                lambda_window=cola_lambda_window,
                alpha_rho=cola_alpha_rho,
                loss_mode="ce",
                max_grad_norm=5.0,
                train_encoder=getattr(args, "train_encoder", False),
                seed=args.seed,
                device=device,
                kernel_size=getattr(args, "kernel_size", 3),
                runtime_opt=runtime_opt,
                channels_last=channels_last,
            )
        return TorchCOLAConvRNN(
            in_channels=input_channels,
            enc_channels=enc_channels,
            hidden_channels=args.hidden,
            output_size=output_size,
            steps=time_steps,
            eta=args.lr,
            lambda_window=cola_lambda_window,
            alpha_rho=cola_alpha_rho,
            loss_mode="ce",
            max_grad_norm=5.0,
            train_encoder=getattr(args, "train_encoder", False),
            seed=args.seed,
            device=device,
            kernel_size=getattr(args, "kernel_size", 3),
            runtime_opt=runtime_opt,
            channels_last=channels_last,
        )

    # Step 2: choose the COLA initialization. Unit mode uses the direct
    # two-point Lyapunov estimator by default; sweep mode keeps the legacy
    # short training scan over the task-specific gain grid.
    lyapunov_driver = build_lyapunov_driver(build_local(), val_inputs)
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
        lambda_pre = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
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
                lyapunov_fn=calculate_lyapunov_exponent_conv,
                critical_target=gain_target_lyap,
                seed=args.seed,
            )
        else:
            estimate_fn = (
                estimate_conv_gain_from_two_point_logfit
                if gain_init_mode == "two_point_logfit"
                else estimate_conv_gain_from_unit_lyapunov
            )
            estimate = estimate_fn(
                model,
                lyapunov_driver,
                lyapunov_fn=calculate_lyapunov_exponent_conv,
                critical_target=gain_target_lyap,
                gain_min=gain_min,
                gain_max=gain_max,
            )
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        best_g = float(estimate["estimated_gain"])
        init_params = extract_params(model)
        lambda_pre = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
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
            plot_dir=plot_dir,
            plot_tag=plot_tag,
            task_label=task_label,
            plot_show=False,
            test_inputs=test_images,
            test_targets=test_targets,
            test_labels=test_labels,
        )
        summary = f"Best g={best_g:.3f} | val_acc={stats['val_acc']:.4f} | val_loss={stats['val_loss']:.4f}"
        if "test_acc" in stats:
            summary += f" | test_acc={stats['test_acc']:.4f}"
        if "lambda_pre" in stats and "lambda_post" in stats:
            delta = stats["lambda_post"] - stats["lambda_pre"]
            summary += (
                f" | lyap(pre:{stats['lambda_pre']:.4f}, post:{stats['lambda_post']:.4f}, d:{delta:.4f})"
            )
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
    tbptt_short = max(1, int(getattr(args, "tbptt_short", 1)))
    tbptt_long_default = max(2, min(10, time_steps))
    tbptt_long_value = getattr(args, "tbptt_long", None)
    tbptt_long = tbptt_long_default if tbptt_long_value is None else int(tbptt_long_value)
    train_encoder = bool(getattr(args, "train_encoder", False))
    kernel_size = getattr(args, "kernel_size", 3)
    skip_eprop = bool(getattr(args, "no_eprop", False))

    # Compare COLA against BPTT, E-Prop, FPTT, and TBPTT baselines.
    # Step 3: build the requested comparison models.
    models = {
        local_name: build_local(),
        "BPTT": TorchBPTTConvRNN(
            input_channels,
            enc_channels,
            args.hidden,
            output_size,
            steps=time_steps,
            eta=args.lr,
            loss_mode="ce",
            time_normalization=False,
            train_encoder=train_encoder,
            seed=args.seed,
            device=device,
            kernel_size=kernel_size,
        ),
    }
    if not skip_eprop:
        models["E-Prop"] = TorchEPropConvRNN(
            input_channels,
            enc_channels,
            args.hidden,
            output_size,
            steps=time_steps,
            eta=args.lr,
            decay_lambda=0.95,
            feedback=EPROP_FEEDBACK,
            loss_mode="ce",
            train_encoder=train_encoder,
            seed=EPROP_SEED,
            device=device,
            kernel_size=kernel_size,
        )
    models["UORO"] = TorchUOROConvRNN(
        input_channels,
        enc_channels,
        args.hidden,
        output_size,
        steps=time_steps,
        eta=args.lr,
        loss_mode="ce",
        epsilon_perturbation=UORO_EPSILON_PERTURBATION,
        epsilon_stability=UORO_EPSILON_STABILITY,
        train_encoder=train_encoder,
        seed=args.seed,
        device=device,
        kernel_size=kernel_size,
    )
    models["FPTT"] = StrictFPTTConvClassifier(
        input_channels,
        enc_channels,
        args.hidden,
        output_size,
        steps=time_steps,
        eta=args.lr,
        parts=FPTT_PARTS,
        clip=5.0,
        alpha=0.1,
        beta=0.5,
        rho=0.0,
        lmbda=FPTT_LAMBDA,
        oracle_momentum=FPTT_ORACLE_MOMENTUM,
        warmup_epochs=FPTT_WARMUP_EPOCHS,
        oracle_id=getattr(args, "task", "cnn_task"),
        use_oracle=True,
        train_encoder=train_encoder,
        seed=args.seed,
        device=device,
        kernel_size=kernel_size,
    )
    if 0 < tbptt_short < time_steps:
        models[f"TBPTT-{tbptt_short}"] = TorchBPTTConvRNN(
            input_channels,
            enc_channels,
            args.hidden,
            output_size,
            steps=time_steps,
            eta=args.lr,
            loss_mode="ce",
            tbptt_steps=tbptt_short,
            time_normalization=False,
            train_encoder=train_encoder,
            seed=args.seed,
            device=device,
            kernel_size=kernel_size,
        )
    if tbptt_long != tbptt_short and 0 < tbptt_long < time_steps:
        models[f"TBPTT-{tbptt_long}"] = TorchBPTTConvRNN(
            input_channels,
            enc_channels,
            args.hidden,
            output_size,
            steps=time_steps,
            eta=args.lr,
            loss_mode="ce",
            tbptt_steps=tbptt_long,
            time_normalization=False,
            train_encoder=train_encoder,
            seed=args.seed,
            device=device,
            kernel_size=kernel_size,
        )

    only_eprop = bool(getattr(args, "only_eprop", False))
    if only_eprop:
        if "E-Prop" not in models:
            raise RuntimeError("Requested E-Prop-only run, but E-Prop is disabled. Remove --no-eprop.")
        models = {"E-Prop": models["E-Prop"]}

    # Step 4: train, evaluate, and summarize each model.
    if cola_only_requested(args):
        models = {local_name: models[local_name]}
    else:
        models = filter_models_by_request(models, requested_methods)
    results: Dict[str, Dict[str, Any]] = {}
    log_every = max(1, args.epochs // 5)
    local_rule_model: Any | None = None
    track_epoch_metrics = plot_enabled or tb_logger.enabled

    for name, model in models.items():
        load_params(model, init_params)
        if hasattr(model, "reset_learning_state"):
            model.reset_learning_state()
        if hasattr(model, "reset_state_buffers"):
            model.reset_state_buffers()
        lambda_pre = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
        history: List[float] = []
        use_surrogates_local = use_surrogates and name == local_name
        step_weights_local = step_weights_t
        complexity = estimate_model_complexity(model)
        update_stats = estimate_training_counts(model, time_steps, batches_per_epoch, args.epochs)
        profile_batch = min(int(args.batch_size), int(train_inputs_fit.shape[0]))
        update_profile = profile_update_cost(
            model,
            train_inputs_fit[:profile_batch],
            train_targets_fit[:profile_batch],
            use_surrogates=use_surrogates_local,
            step_weights=step_weights_local,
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
        if tb_logger.enabled:
            initial_val_loss, initial_val_acc = evaluate_classifier_final_step(
                model, val_inputs, val_targets, val_labels, args.batch_size
            )
            initial_test_loss, initial_test_acc = evaluate_classifier_final_step(
                model, test_images, test_targets, test_labels, args.batch_size
            )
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
                    step_weights=step_weights_local,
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
                if (epoch + 1) % log_every == 0 or (epoch + 1) == args.epochs:
                    test_eval_start = time.perf_counter()
                    _, test_acc = evaluate_classifier_final_step(
                        model,
                        test_images,
                        test_targets,
                        test_labels,
                        args.batch_size,
                    )
                    eval_runtime_sec += time.perf_counter() - test_eval_start
                    if float(test_acc) > best_test_acc:
                        best_test_acc = float(test_acc)
                        best_test_epoch = epoch + 1
                    print(
                        f"[{name}] epoch={epoch+1:02d} | val_acc={val_acc:.4f} | val_loss={val_loss:.4f} | "
                        f"test_acc={test_acc:.4f} | best_test_acc={best_test_acc:.4f}"
                    )
                if tb_logger.enabled:
                    tb_scalars: Dict[str, Any] = {
                        "val_acc": float(val_acc),
                        "val_loss": float(val_loss),
                        "best_val_acc": float(best_val_metric) if best_epoch > 0 else None,
                        "train_runtime_sec_cum": float(train_runtime_sec),
                        "eval_runtime_sec_cum": float(eval_runtime_sec),
                    }
                    if (epoch + 1) % log_every == 0 or (epoch + 1) == args.epochs:
                        tb_scalars["test_acc"] = float(test_acc)
                    if isinstance(train_stats, dict):
                        for key, value in train_stats.items():
                            tb_scalars[f"train_{key}"] = float(value)
                    tb_logger.add_scalars(_slugify(name), tb_scalars, epoch + 1)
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
                step_weights=step_weights_local,
                epoch_offset=0,
            )
            train_runtime_sec = time.perf_counter() - train_start
        if best_params is not None:
            load_params(model, best_params)
        eval_start = time.perf_counter()
        final_test_loss, final_test_acc = evaluate_classifier_final_step(
            model, test_images, test_targets, test_labels, args.batch_size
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
        runtime_per_step_sec = train_runtime_sec / steps_total if steps_total > 0 else float("nan")
        lambda_post = calculate_lyapunov_exponent_conv(model, lyapunov_driver)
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
        if name == local_name:
            local_rule_model = model

    if plot_enabled and plot_dir is not None and plot_tag is not None:
        save_results_summary(
            task_label,
            "Test Accuracy",
            results,
            plot_dir,
            plot_tag,
            run_config=run_config,
            env_info=env_info,
        )
        plot_comparison_results(
            task_label,
            results,
            metric_label="Test Accuracy",
            history_label="Val Accuracy",
            higher_is_better=True,
            plot_dir=plot_dir,
            plot_tag=plot_tag,
            show=False,
        )
        plot_cost_profile(
            task_label,
            results,
            plot_dir=plot_dir,
            plot_tag=plot_tag,
            show=False,
        )
        if local_rule_model is not None:
            plot_classification_predictions(
                task_label,
                local_rule_model,
                test_images_np,
                test_labels_np,
                plot_dir=plot_dir,
                plot_tag=plot_tag,
                show=False,
            )
    tb_logger.flush()
    tb_logger.close()

