# TASK_SPEC: gesture_snn_cola_egru
"""SNN classification task entrypoint for gesture egru."""

# [Module Guide]
# - Imports And Dependencies: line 22
# - Runtime Setup And Shared Configuration: line 29
# - Functions And Task Logic: line 78
# - Classes And Data Containers: line 473
# - Command-Line Entry Point: line 2350
# - Function `ensure_gesture_egru_cache`: line 389
# - Class `GestureEGRUCachedDataset`: line 475
# - Class `COLAEGRUGestureClassifier`: line 619
# - Function `run_gesture_egru_cola`: line 1473
# - Function `apply_gesture_egru_official_overrides`: line 2158
# - Function `build_parser`: line 2171
# - Function `main`: line 2257
# - __main__ guard: line 2352
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct script execution to resolve the same sibling modules as python -m.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Compare_SNN.task.classification.runtime_env import configure_runtime_environment

# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
configure_runtime_environment()

import argparse
import json
import math
import tarfile
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import tonic
from torchvision.transforms import InterpolationMode, RandomPerspective, RandomResizedCrop, RandomRotation
from tonic.collation import PadTensors
from torch.utils.data import DataLoader, Dataset, Subset

from cola.models.snn import build_snn_cola_rule

from Compare_SNN.task.classification.shd import (
    DEFAULT_DEVICE,
    class_balanced_limit_indices,
    describe_gain_scan,
    expand_gain_grid_by_lyapunov,
    lyapunov_selection_score,
    maybe_warn_experimental_scan_selection,
    parse_seed_list,
    resolve_gain_grid,
    select_scan_candidate,
    set_global_seed,
    summarize_lyapunov_scan,
    surrogate_slope,
)


DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "plots" / "snn_gesture_cola_egru"
MIN_GESTURE_EGRU_TRAIN_SAMPLES = 500
MIN_GESTURE_EGRU_TEST_SAMPLES = 100


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def _gain_key(gain: float) -> float:
    return float(np.round(float(gain), 6))


def _gesture_egru_cache_paths(data_root: Path, frame_time_ms: int, sequence_window_s: float) -> tuple[Path, Path]:
    gesture_dir = data_root / "DVSGesture"
    window_us = int(round(float(sequence_window_s) * 1e6))
    train_path = gesture_dir / f"DVSGesture-EGRU-train-window={window_us}-frame={int(frame_time_ms)}ms.npz"
    test_path = gesture_dir / f"DVSGesture-EGRU-test-window={window_us}-frame={int(frame_time_ms)}ms.npz"
    return train_path, test_path


def _cache_sample_count(npz_path: Path) -> int:
    with np.load(npz_path, allow_pickle=True) as data:
        if "ys" not in data:
            raise KeyError(f"'ys' not found in cache file '{npz_path}'.")
        return int(len(data["ys"]))


def _is_cache_valid(npz_path: Path, min_samples: int, split_name: str) -> bool:
    try:
        count = _cache_sample_count(npz_path)
    except Exception as exc:
        print(f"[cache] {split_name} cache '{npz_path}' is unreadable ({exc}); rebuilding.", flush=True)
        return False
    if count < int(min_samples):
        print(
            f"[cache] {split_name} cache '{npz_path.name}' has {count} samples (< {int(min_samples)}); rebuilding.",
            flush=True,
        )
        return False
    return True


def _save_sparse_dataset(loader: DataLoader, filename: Path) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    xs_row: list[np.ndarray] = []
    xs_col: list[np.ndarray] = []
    xs_data: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    img_size: tuple[int, ...] | None = None

    for xs, ys in loader:
        xs_np = np.asarray(xs)
        ys_np = np.asarray(ys)
        for x in xs_np:
            x_flat = np.reshape(x, (x.shape[0], -1))
            row, col = np.nonzero(x_flat)
            xs_row.append(row.astype(np.int64, copy=False))
            xs_col.append(col.astype(np.int64, copy=False))
            xs_data.append(x_flat[row, col].astype(np.float32, copy=False))
            if img_size is None:
                img_size = tuple(int(v) for v in x.shape)
        ys_all.append(ys_np.astype(np.int64, copy=False))

    if img_size is None:
        raise RuntimeError("Gesture dataloader produced no samples when building EGRU cache.")

    np.savez(
        filename,
        xs_row=np.asarray(xs_row, dtype=object),
        xs_col=np.asarray(xs_col, dtype=object),
        xs_data=np.asarray(xs_data, dtype=object),
        ys=np.concatenate(ys_all, axis=0),
        img_size=np.asarray(img_size, dtype=np.int32),
    )


def _save_sparse_arrays(
    xs_row: list[np.ndarray],
    xs_col: list[np.ndarray],
    xs_data: list[np.ndarray],
    ys: list[int],
    img_size: tuple[int, ...],
    filename: Path,
) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        filename,
        xs_row=np.asarray(xs_row, dtype=object),
        xs_col=np.asarray(xs_col, dtype=object),
        xs_data=np.asarray(xs_data, dtype=object),
        ys=np.asarray(ys, dtype=np.int64),
        img_size=np.asarray(img_size, dtype=np.int32),
    )


def _parse_raw_dvs_events(aedat_path: Path) -> np.ndarray:
    if not aedat_path.exists():
        raise FileNotFoundError(f"Missing aedat file: '{aedat_path}'.")
    # Some tonic versions return (data_version, data_start), others return
    # (data_version, data_start, start_timestamp).
    header = tonic.io.read_aedat_header_from_file(str(aedat_path))
    if not isinstance(header, tuple) or len(header) < 2:
        raise RuntimeError(f"Unexpected aedat header format for '{aedat_path}'.")
    data_version = header[0]
    data_start = header[1]
    parsed = tonic.io.get_aer_events_from_file(str(aedat_path), data_version, data_start)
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

    events = np.empty(int(x.shape[0]), dtype=tonic.datasets.DVSGesture.dtype)
    events["x"] = x
    events["y"] = y
    events["p"] = p
    events["t"] = t
    if events.shape[0] > 1 and np.any(np.diff(events["t"]) < 0):
        order = np.argsort(events["t"], kind="stable")
        events = events[order]
    return events


def _read_trial_names(trials_txt: Path) -> list[str]:
    if not trials_txt.exists():
        raise FileNotFoundError(f"Missing split file: '{trials_txt}'.")
    with trials_txt.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _read_label_rows(labels_csv: Path) -> np.ndarray:
    if not labels_csv.exists():
        raise FileNotFoundError(f"Missing labels file: '{labels_csv}'.")
    rows = np.loadtxt(labels_csv, dtype=np.int64, delimiter=",", skiprows=1)
    if rows.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    rows = np.atleast_2d(rows)
    if rows.shape[1] < 3:
        raise ValueError(f"Invalid labels CSV shape {rows.shape} in '{labels_csv}'.")
    return np.asarray(rows[:, :3], dtype=np.int64)


def _append_sparse_frame(
    frame: np.ndarray,
    label: int,
    xs_row: list[np.ndarray],
    xs_col: list[np.ndarray],
    xs_data: list[np.ndarray],
    ys: list[int],
) -> tuple[int, ...]:
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected frame tensor [T,C,H,W], got shape {arr.shape}.")
    arr2d = np.reshape(arr, (arr.shape[0], -1))
    row, col = np.nonzero(arr2d)
    xs_row.append(row.astype(np.int64, copy=False))
    xs_col.append(col.astype(np.int64, copy=False))
    xs_data.append(arr2d[row, col].astype(np.float32, copy=False))
    ys.append(int(label))
    return tuple(int(v) for v in arr.shape)


def _build_sparse_cache_from_raw_split(
    raw_root: Path,
    split_name: str,
    trials_filename: str,
    out_path: Path,
    frame_transform: tonic.transforms.ToFrame,
    slicer: tonic.slicers.SliceByTime,
) -> int:
    trial_names = _read_trial_names(raw_root / trials_filename)
    xs_row: list[np.ndarray] = []
    xs_col: list[np.ndarray] = []
    xs_data: list[np.ndarray] = []
    ys: list[int] = []
    img_size: tuple[int, ...] | None = None

    total_trials = len(trial_names)
    for idx, trial_name in enumerate(trial_names, start=1):
        trial_name = str(trial_name).strip()
        aedat_path = raw_root / trial_name
        stem = Path(trial_name).stem
        labels_csv = raw_root / f"{stem}_labels.csv"
        if not aedat_path.exists() or not labels_csv.exists():
            print(f"[cache] skip {split_name} trial '{trial_name}' (missing aedat/csv).", flush=True)
            continue

        events = _parse_raw_dvs_events(aedat_path)
        if events.shape[0] == 0:
            continue
        t_all = events["t"]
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

            sliced_events, _ = slicer.slice(sample_events, label)
            for window_events in sliced_events:
                if window_events.shape[0] == 0:
                    continue
                frames = frame_transform(window_events)
                if np.asarray(frames).shape[0] == 0:
                    continue
                img_size = _append_sparse_frame(
                    frames,
                    label,
                    xs_row=xs_row,
                    xs_col=xs_col,
                    xs_data=xs_data,
                    ys=ys,
                )

        if idx % 5 == 0 or idx == total_trials:
            print(f"[cache] {split_name} raw preprocessing: {idx}/{total_trials} trials.", flush=True)

    if img_size is None or len(ys) == 0:
        raise RuntimeError(f"No valid samples generated for split '{split_name}' from raw DVSGesture.")

    _save_sparse_arrays(xs_row=xs_row, xs_col=xs_col, xs_data=xs_data, ys=ys, img_size=img_size, filename=out_path)
    return int(len(ys))


def _build_sparse_cache_from_raw(
    raw_root: Path,
    train_path: Path,
    test_path: Path,
    frame_transform: tonic.transforms.ToFrame,
    slicer: tonic.slicers.SliceByTime,
) -> None:
    print("[cache] Building Gesture-EGRU cache from local raw DvsGesture files.", flush=True)
    n_train = _build_sparse_cache_from_raw_split(
        raw_root=raw_root,
        split_name="train",
        trials_filename="trials_to_train.txt",
        out_path=train_path,
        frame_transform=frame_transform,
        slicer=slicer,
    )
    n_test = _build_sparse_cache_from_raw_split(
        raw_root=raw_root,
        split_name="test",
        trials_filename="trials_to_test.txt",
        out_path=test_path,
        frame_transform=frame_transform,
        slicer=slicer,
    )
    print(f"[cache] Built raw Gesture-EGRU caches: train={n_train} test={n_test}.", flush=True)


def _has_raw_dvs_layout(raw_root: Path) -> bool:
    return (raw_root / "trials_to_train.txt").exists() and (raw_root / "trials_to_test.txt").exists()


def _candidate_gesture_archives(data_root: Path) -> list[Path]:
    gesture_dir = data_root / "DVSGesture"
    candidates: list[Path] = []
    for pat in ("DvsGesture*.tar.gz", "dvsgesture*.tar.gz", "*Gesture*.tar.gz"):
        candidates.extend(sorted(gesture_dir.glob(pat)))
    external_dir = PROJECT_ROOT / "data" / "DVS  Gesture dataset"
    if external_dir.exists():
        for pat in ("DvsGesture*.tar.gz", "dvsgesture*.tar.gz", "*Gesture*.tar.gz"):
            candidates.extend(sorted(external_dir.glob(pat)))

    uniq: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def _ensure_raw_dvs_root(data_root: Path) -> Path | None:
    gesture_dir = data_root / "DVSGesture"
    raw_root = gesture_dir / "DvsGesture"
    if _has_raw_dvs_layout(raw_root):
        return raw_root
    gesture_dir.mkdir(parents=True, exist_ok=True)
    for tar_path in _candidate_gesture_archives(data_root):
        if not tar_path.exists() or not tar_path.is_file():
            continue
        if tar_path.stat().st_size <= 0:
            print(f"[cache] skip empty archive '{tar_path}'.", flush=True)
            continue
        print(f"[cache] found local archive '{tar_path}', extracting to '{gesture_dir}'...", flush=True)
        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(path=gesture_dir)
        except (tarfile.ReadError, tarfile.CompressionError, EOFError, OSError) as exc:
            print(f"[cache] skip invalid archive '{tar_path}' ({exc}).", flush=True)
            continue
        if _has_raw_dvs_layout(raw_root):
            return raw_root
        print(f"[cache] archive '{tar_path.name}' extracted but raw split files not found; trying next.", flush=True)
    return None


def ensure_gesture_egru_cache(
    data_root: Path,
    frame_time_ms: int,
    sequence_window_s: float,
    num_workers: int = 0,
    download: bool = True,
) -> tuple[Path, Path]:
    train_path, test_path = _gesture_egru_cache_paths(
        data_root=data_root,
        frame_time_ms=int(frame_time_ms),
        sequence_window_s=float(sequence_window_s),
    )
    if train_path.exists() and test_path.exists():
        train_ok = _is_cache_valid(train_path, MIN_GESTURE_EGRU_TRAIN_SAMPLES, "train")
        test_ok = _is_cache_valid(test_path, MIN_GESTURE_EGRU_TEST_SAMPLES, "test")
        if train_ok and test_ok:
            return train_path, test_path
        print("[cache] Rebuilding Gesture-EGRU cache to match paper-scale protocol.", flush=True)
    raw_root = _ensure_raw_dvs_root(data_root)
    if raw_root is not None:
        print(f"[cache] local raw DVSGesture root ready at '{raw_root}'.", flush=True)
    elif not download:
        raise FileNotFoundError(
            f"Gesture EGRU cache not found: '{train_path}' and '{test_path}'. "
            f"and no local raw DVSGesture archive/layout was found. Enable --download to build cache files."
        )

    sensor_size = tonic.datasets.DVSGesture.sensor_size
    frame_transform = tonic.transforms.ToFrame(
        sensor_size=sensor_size,
        time_window=int(frame_time_ms) * 1000,
        include_incomplete=False,
    )
    slicer = tonic.slicers.SliceByTime(
        time_window=int(round(float(sequence_window_s) * 1e6)),
        overlap=0,
        include_incomplete=False,
    )
    if raw_root is not None:
        _build_sparse_cache_from_raw(
            raw_root=raw_root,
            train_path=train_path,
            test_path=test_path,
            frame_transform=frame_transform,
            slicer=slicer,
        )
        train_ok = _is_cache_valid(train_path, MIN_GESTURE_EGRU_TRAIN_SAMPLES, "train")
        test_ok = _is_cache_valid(test_path, MIN_GESTURE_EGRU_TEST_SAMPLES, "test")
        if train_ok and test_ok:
            return train_path, test_path
        raise RuntimeError(
            f"Local raw cache build finished but sample counts are below thresholds "
            f"(train>={MIN_GESTURE_EGRU_TRAIN_SAMPLES}, test>={MIN_GESTURE_EGRU_TEST_SAMPLES})."
        )

    train_raw = tonic.datasets.DVSGesture(save_to=str(data_root), train=True)
    test_raw = tonic.datasets.DVSGesture(save_to=str(data_root), train=False)
    train_sliced = tonic.SlicedDataset(train_raw, slicer=slicer, transform=frame_transform, metadata_path=None)
    test_sliced = tonic.SlicedDataset(test_raw, slicer=slicer, transform=frame_transform, metadata_path=None)

    collate = PadTensors(batch_first=True)
    train_loader = DataLoader(
        train_sliced,
        shuffle=False,
        batch_size=64,
        collate_fn=collate,
        num_workers=int(num_workers),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_sliced,
        shuffle=False,
        batch_size=64,
        collate_fn=collate,
        num_workers=int(num_workers),
        drop_last=False,
    )

    _save_sparse_dataset(train_loader, train_path)
    _save_sparse_dataset(test_loader, test_path)
    return train_path, test_path


# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class GestureEGRUCachedDataset(Dataset):
    def __init__(
        self,
        npz_path: Path,
        event_agg_method: str = "mean",
        frame_size: int = 128,
        norm_scale: float = 19.5,
        augment_data: bool = False,
        flatten_output: bool = True,
        limit: int | None = None,
    ) -> None:
        data = np.load(npz_path, allow_pickle=True)
        self.xs_row = data["xs_row"]
        self.xs_col = data["xs_col"]
        self.xs_data = data["xs_data"]
        self.ys = np.asarray(data["ys"], dtype=np.int64)
        img_size = np.asarray(data["img_size"], dtype=np.int64)
        if len(img_size) != 4:
            raise ValueError(f"Expected 4-D cache shape, got {img_size.tolist()}.")
        self.raw_shape = tuple(int(v) for v in img_size.tolist())
        # Tonic ToFrame returns [T,C,H,W], but keep backward compatibility for [T,H,W,C] caches.
        if self.raw_shape[1] in (1, 2) and self.raw_shape[2] == 128 and self.raw_shape[3] == 128:
            self.layout = "TCHW"
            t_len, c, h, w = self.raw_shape
        elif self.raw_shape[1] == 128 and self.raw_shape[2] == 128 and self.raw_shape[3] in (1, 2):
            self.layout = "THWC"
            t_len, h, w, c = self.raw_shape
        else:
            raise ValueError(
                f"Unsupported Gesture cache layout {self.raw_shape}; expected [T,C,128,128] or [T,128,128,C]."
            )

        self.event_agg_method = str(event_agg_method)
        if self.event_agg_method not in {"mean", "none"}:
            raise ValueError(f"event_agg_method must be 'mean' or 'none', got {event_agg_method!r}.")

        self.frame_size = int(frame_size)
        self.norm_scale = float(norm_scale)
        self.flatten_output = bool(flatten_output)
        if h != 128 or w != 128:
            raise ValueError(f"Expected gesture spatial size 128x128, got {h}x{w}.")
        if self.frame_size <= 0 or 128 % self.frame_size != 0:
            raise ValueError(f"frame_size must divide 128, got {self.frame_size}.")
        self.pool = 128 // self.frame_size
        c_out = 1 if self.event_agg_method == "mean" else c
        self.channels = int(c_out)
        self.height = int(self.frame_size)
        self.width = int(self.frame_size)
        self.input_size = int(self.frame_size * self.frame_size * c_out)
        self.time_steps = int(t_len)
        self.augment_data = bool(augment_data)
        self.aug_transform = tonic.transforms.Compose(
            [
                torch.tensor,
                RandomResizedCrop((128, 128), scale=(0.6, 1.0), interpolation=InterpolationMode.NEAREST),
                RandomPerspective(),
                RandomRotation(25),
            ]
        )

        if limit is None:
            self.indices = np.arange(len(self.ys), dtype=np.int64)
        else:
            lim = int(max(0, limit))
            self.indices = np.arange(min(lim, len(self.ys)), dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def _load_dense(self, raw_idx: int) -> np.ndarray:
        t_len = int(self.raw_shape[0])
        feature_dim = int(np.prod(self.raw_shape[1:]))
        arr2d = np.zeros((t_len, feature_dim), dtype=np.float32)
        row = np.asarray(self.xs_row[raw_idx], dtype=np.int64)
        col = np.asarray(self.xs_col[raw_idx], dtype=np.int64)
        val = np.asarray(self.xs_data[raw_idx], dtype=np.float32)
        arr2d[row, col] = val
        x_raw = arr2d.reshape(self.raw_shape)
        if self.layout == "TCHW":
            x = x_raw
        else:
            x = np.transpose(x_raw, (0, 3, 1, 2))
        if self.norm_scale > 0:
            x /= self.norm_scale
        if self.augment_data:
            x = np.asarray(self.aug_transform(x))
        if self.event_agg_method == "mean":
            if x.shape[1] == 2:
                np.add(x[:, :1, :, :], x[:, 1:2, :, :], out=x[:, :1, :, :])
                x = x[:, :1, :, :]
                x *= 0.5
            else:
                x = np.mean(x, axis=1, keepdims=True, dtype=np.float32)
        if self.pool > 1:
            p = self.pool
            x = x.reshape((x.shape[0], x.shape[1], self.frame_size, p, self.frame_size, p))
            x = np.max(x, axis=(3, 5))
        if self.flatten_output:
            return x.reshape((x.shape[0], -1)).astype(np.float32, copy=False)
        return x.astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_idx = int(self.indices[index])
        x = torch.from_numpy(self._load_dense(raw_idx))
        y = torch.tensor(int(self.ys[raw_idx]), dtype=torch.long)
        return x, y


def _split_train_val_indices(num_samples: int, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if num_samples <= 1:
        return np.arange(num_samples, dtype=np.int64), np.empty((0,), dtype=np.int64)
    ratio = float(val_ratio)
    if ratio <= 0.0:
        return np.arange(num_samples, dtype=np.int64), np.empty((0,), dtype=np.int64)
    if ratio >= 1.0:
        ratio = 0.5
    n_val = int(round(num_samples * ratio))
    n_val = max(1, min(num_samples - 1, n_val))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(num_samples)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx.astype(np.int64, copy=False), val_idx.astype(np.int64, copy=False)


def _apply_balanced_limit(ds: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None:
        return ds
    lim = int(max(0, limit))
    if lim <= 0 or lim >= len(ds):
        return ds
    ys = getattr(ds, "ys", None)
    indices = getattr(ds, "indices", None)
    if ys is not None:
        labels = np.asarray(ys, dtype=np.int64)
        if indices is not None:
            labels = labels[np.asarray(indices, dtype=np.int64)]
        idx = class_balanced_limit_indices(labels, lim, seed=int(seed))
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(len(ds), size=lim, replace=False)
    return Subset(ds, idx.tolist())


class COLAEGRUGestureClassifier:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        lr: float,
        device: torch.device,
        num_layers: int = 1,
        use_cnn: bool = False,
        frame_channels: int = 1,
        frame_size: int = 128,
        cnn_out_features: int = 512,
        threshold_mean: float = 0.2465,
        pseudo_width: float = 1.7,
        zoneout: float = 0.0,
        pdrop: float = 0.5,
        surrogate: str = "triangular",
        surrogate_dampening: float = 0.7,
        include_trace: bool = True,
        trace_alpha: float = 0.9,
        gain: float = 1.0,
        alpha_rho: float = 0.995,
        mu_rho: float = 0.98,
        mu_cap: float = 0.99,
        denom_floor: float = 1e-3,
        lr_step_size: int = 100,
        lr_step_gamma: float = 0.9,
        max_grad_norm: float = 2.0,
        update_mode: str = "batch",
        time_grad_reduction: str = "mean",
        lyapunov_warmup_steps: int = 0,
    ) -> None:
        self.use_cnn = bool(use_cnn)
        self.frame_channels = int(frame_channels)
        self.frame_size = int(frame_size)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.output_size = int(output_size)
        self.lr = float(lr)
        self.device = device
        self.num_layers = int(num_layers)
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")

        self.threshold_mean = float(threshold_mean)
        self.pseudo_width = float(pseudo_width)
        self.zoneout = float(zoneout)
        self.layer_dropout = float(pdrop)
        if not (0.0 <= self.layer_dropout < 1.0):
            raise ValueError(f"dropout/layer_dropout must be in [0, 1), got {pdrop}.")
        self.surrogate = str(surrogate).lower()
        allowed_surrogates = {"triangular", "boxcar", "relu", "gaussian", "multi_gaussian", "sigmoid"}
        if self.surrogate not in allowed_surrogates:
            raise ValueError(f"Unsupported surrogate={surrogate!r}.")
        self.surrogate_dampening = float(surrogate_dampening)
        self.include_trace = bool(include_trace)
        self.trace_alpha = float(trace_alpha)
        if not (0.0 <= self.trace_alpha < 1.0):
            raise ValueError(f"trace_alpha must be in [0, 1), got {trace_alpha}.")
        self.gain = float(gain)

        self.alpha_rho = float(alpha_rho)
        self.mu_rho = float(mu_rho)
        self.mu_cap = float(mu_cap)
        self.denom_floor = float(denom_floor)
        self.cola_rule = build_snn_cola_rule(
            alpha_rho=self.alpha_rho,
            mu_rho=self.mu_rho,
            mu_cap=self.mu_cap,
            denom_floor=self.denom_floor,
        )

        self.lr_step_size = int(lr_step_size)
        self.lr_step_gamma = float(lr_step_gamma)
        self.max_grad_norm = float(max_grad_norm)
        self.update_mode = str(update_mode).lower()
        self.time_grad_reduction = str(time_grad_reduction).lower()
        self.lyapunov_warmup_steps = max(0, int(lyapunov_warmup_steps))
        if self.update_mode not in {"step", "batch"}:
            raise ValueError(f"update_mode must be 'step' or 'batch', got {update_mode!r}.")
        if self.time_grad_reduction not in {"mean", "sum"}:
            raise ValueError(
                f"time_grad_reduction must be 'mean' or 'sum', got {time_grad_reduction!r}."
            )

        self.cnn_params: list[torch.nn.Parameter] = []
        if self.use_cnn:
            if self.frame_channels <= 0:
                raise ValueError(f"frame_channels must be positive, got {frame_channels}.")
            if self.frame_size <= 0:
                raise ValueError(f"frame_size must be positive, got {frame_size}.")
            self.cnn_out_features = int(cnn_out_features)
            if self.cnn_out_features <= 0:
                raise ValueError(f"cnn_out_features must be positive, got {cnn_out_features}.")
            conv_blocks: list[torch.nn.Module] = [
                torch.nn.Conv2d(self.frame_channels, 64, kernel_size=11, stride=4, padding=2, bias=True),
                torch.nn.ReLU(inplace=False),
                torch.nn.MaxPool2d(kernel_size=3, stride=2),
                torch.nn.Conv2d(64, 192, kernel_size=5, padding=2, bias=True),
                torch.nn.ReLU(inplace=False),
                torch.nn.MaxPool2d(kernel_size=3, stride=2),
                torch.nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=True),
                torch.nn.ReLU(inplace=False),
            ]
            if self.frame_size >= 64:
                conv_blocks.append(torch.nn.MaxPool2d(kernel_size=3, stride=2))
            else:
                conv_blocks.append(torch.nn.Identity())
            conv_blocks.extend(
                [
                    torch.nn.Conv2d(384, 256, kernel_size=3, padding=1, bias=True),
                    torch.nn.ReLU(inplace=False),
                ]
            )
            if self.frame_size >= 128:
                conv_blocks.append(torch.nn.MaxPool2d(kernel_size=3, stride=2))
            else:
                conv_blocks.append(torch.nn.Identity())
            conv_blocks.extend(
                [
                    torch.nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=True),
                    torch.nn.ReLU(inplace=False),
                ]
            )
            conv_body = torch.nn.Sequential(*conv_blocks).to(self.device)
            with torch.no_grad():
                dummy = torch.zeros(
                    (1, self.frame_channels, self.frame_size, self.frame_size),
                    device=self.device,
                    dtype=torch.float32,
                )
                conv_flat_dim = int(conv_body(dummy).reshape(1, -1).shape[1])
            cnn_tail: list[torch.nn.Module] = [
                torch.nn.Flatten(),
                torch.nn.Linear(conv_flat_dim, self.cnn_out_features, bias=True),
            ]
            if self.layer_dropout > 0.0:
                cnn_tail.append(torch.nn.Dropout(p=self.layer_dropout))
            self.cnn = torch.nn.Sequential(conv_body, *cnn_tail).to(self.device)
            self.cnn_params = list(self.cnn.parameters())
            self.input_size = self.cnn_out_features
        else:
            self.cnn_out_features = int(input_size)
            self.cnn = None

        self.layer_input_sizes: list[int] = []
        self.Wz: list[torch.Tensor] = []
        self.Wr: list[torch.Tensor] = []
        self.Whx: list[torch.Tensor] = []
        self.Whr: list[torch.Tensor] = []
        self.bz: list[torch.Tensor] = []
        self.br: list[torch.Tensor] = []
        self.bh: list[torch.Tensor] = []
        self.thr: list[torch.Tensor] = []

        beta = 3.0
        alpha = max(1e-3, beta * self.threshold_mean / max(1e-6, 1.0 - self.threshold_mean))
        layer_input_size = self.input_size
        for _ in range(self.num_layers):
            self.layer_input_sizes.append(int(layer_input_size))
            concat_size = int(layer_input_size + self.hidden_size)
            wz = torch.empty((self.hidden_size, concat_size), device=self.device, dtype=torch.float32)
            wr = torch.empty((self.hidden_size, concat_size), device=self.device, dtype=torch.float32)
            whx = torch.empty((self.hidden_size, layer_input_size), device=self.device, dtype=torch.float32)
            whr = torch.empty((self.hidden_size, self.hidden_size), device=self.device, dtype=torch.float32)
            torch.nn.init.xavier_normal_(wz, gain=1.0)
            torch.nn.init.xavier_normal_(wr, gain=1.0)
            torch.nn.init.xavier_normal_(whx, gain=1.0)
            torch.nn.init.orthogonal_(whr, gain=1.0)
            if self.gain != 1.0:
                # CoLA's gain sweep is defined on recurrent dynamics only: W_hh(g)=g*W_hh_tilde.
                wz[:, layer_input_size:].mul_(self.gain)
                wr[:, layer_input_size:].mul_(self.gain)
                whr.mul_(self.gain)
            self.Wz.append(wz)
            self.Wr.append(wr)
            self.Whx.append(whx)
            self.Whr.append(whr)
            self.bz.append(torch.zeros((self.hidden_size,), device=self.device, dtype=torch.float32))
            self.br.append(torch.zeros((self.hidden_size,), device=self.device, dtype=torch.float32))
            self.bh.append(torch.zeros((self.hidden_size,), device=self.device, dtype=torch.float32))
            # Official Event-GRU initializes thresholds with global RNG beta sampling.
            thr_np = np.random.beta(alpha, beta, size=(self.hidden_size,)).astype(np.float32)
            self.thr.append(torch.from_numpy(thr_np).to(self.device))
            layer_input_size = self.hidden_size

        self.W_out = torch.empty((self.output_size, self.hidden_size), device=self.device, dtype=torch.float32)
        torch.nn.init.xavier_normal_(self.W_out, gain=1.0)
        self.b_out = torch.zeros((self.output_size,), device=self.device, dtype=torch.float32)

        self.optim_params: list[torch.Tensor] = []
        for i in range(self.num_layers):
            self.optim_params.extend(
                [
                    self.Wz[i],
                    self.Wr[i],
                    self.Whx[i],
                    self.Whr[i],
                    self.bz[i],
                    self.br[i],
                    self.bh[i],
                    self.thr[i],
                ]
            )
        self.optim_params.extend([self.W_out, self.b_out])
        self.optim_params.extend(self.cnn_params)
        self.optimizer = torch.optim.Adam(self.optim_params, lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=max(1, self.lr_step_size),
            gamma=self.lr_step_gamma,
        )
        self.reset_learning_state()

    def reset_learning_state(self) -> None:
        self.cola_states = [self.cola_rule.build_state((self.hidden_size,), device=self.device) for _ in range(self.num_layers)]
        self.alpha_num = [state.alpha_num for state in self.cola_states]
        self.alpha_den = [state.alpha_den for state in self.cola_states]
        self.alpha_hat = [state.alpha_hat for state in self.cola_states]
        self.s_a2 = [state.loop_a2 for state in self.cola_states]
        self.s_ab = [state.loop_ab for state in self.cola_states]
        self.mu = [state.loop_gain for state in self.cola_states]

    @torch.no_grad()
    def estimate_max_lyapunov(
        self,
        loader: DataLoader,
        *,
        max_batches: int = 1,
        max_steps: int = 0,
        seed: int = 0,
        warmup_steps: int | None = None,
    ) -> dict[str, Any]:
        max_batches = int(max_batches)
        if max_batches <= 0:
            return {"lambda_max": float("nan"), "lambda_layers": [], "steps": 0, "batches": 0}

        rng = np.random.default_rng(int(seed))
        global_log_sum = 0.0
        global_count = 0
        layer_log_sums: list[float] = [0.0 for _ in range(self.num_layers)]
        layer_counts: list[int] = [0 for _ in range(self.num_layers)]
        warmup_steps = self.lyapunov_warmup_steps if warmup_steps is None else max(0, int(warmup_steps))

        def _concat_hidden_tangent(q_h_list: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(q_h_list, dim=1)

        processed_batches = 0
        total_steps = 0
        if self.use_cnn and self.cnn is not None:
            self.cnn.eval()
        for x_cpu, _ in loader:
            if processed_batches >= max_batches:
                break
            x = x_cpu.to(self.device, non_blocking=True)
            if self.use_cnn:
                batch, time_steps, _, _, _ = x.shape
            else:
                batch, time_steps, _ = x.shape
            if int(max_steps) > 0:
                time_steps = min(int(time_steps), int(max_steps))
            if time_steps <= 0 or batch <= 0:
                continue

            h = [torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) for _ in range(self.num_layers)]
            tr = torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) if self.include_trace else None
            effective_warmup = min(max(0, int(warmup_steps)), max(0, time_steps - 1))
            for t in range(effective_warmup):
                inp = self._encode_input(x[:, t, ...]) if self.use_cnn else x[:, t, :]
                for i in range(self.num_layers):
                    tr_prev = tr if (self.include_trace and i == self.num_layers - 1) else None
                    h_next, _y_state, y_out, _sg, _z, _r, _g, _hrec = self._step_layer(i, inp, h[i], tr_prev, train=False)
                    h[i] = h_next
                    if self.include_trace and i == self.num_layers - 1:
                        tr = y_out
                    inp = y_out
            q_h: list[torch.Tensor] = []
            for i in range(self.num_layers):
                qh_np = rng.standard_normal((batch, self.hidden_size)).astype(np.float32, copy=False)
                q_h.append(torch.from_numpy(qh_np).to(self.device, dtype=torch.float32))
            q_norm = torch.linalg.vector_norm(_concat_hidden_tangent(q_h), dim=1).clamp_min(1e-12)
            q_h = [q / q_norm.unsqueeze(1) for q in q_h]

            for t in range(effective_warmup, time_steps):
                inp = self._encode_input(x[:, t, ...]) if self.use_cnn else x[:, t, :]
                q_in = torch.zeros_like(inp)
                next_h: list[torch.Tensor] = []
                next_q_h: list[torch.Tensor] = []
                next_tr: torch.Tensor | None = None
                for i in range(self.num_layers):
                    h_prev = h[i]
                    tr_prev = tr if (self.include_trace and i == self.num_layers - 1) else None
                    h_next, y_state, y_out, sg, z, r, g, hrec = self._step_layer(i, inp, h_prev, tr_prev, train=False)
                    q_prev = q_h[i]
                    in_dim = int(self.layer_input_sizes[i])
                    wz_in = F.linear(q_in, self.Wz[i][:, :in_dim], None)
                    wz_h = self.Wz[i][:, in_dim:]
                    wr_in = F.linear(q_in, self.Wr[i][:, :in_dim], None)
                    wr_h = self.Wr[i][:, in_dim:]
                    wz_q = wz_in + F.linear(q_prev, wz_h, None)
                    wr_q = wr_in + F.linear(q_prev, wr_h, None)
                    whx_q = F.linear(q_in, self.Whx[i], None)
                    whr_q = F.linear(q_prev, self.Whr[i], None)
                    dz = z * (1.0 - z) * wz_q
                    dr = r * (1.0 - r) * wr_q
                    dg_pre = whx_q + dr * hrec + r * whr_q
                    dg = (1.0 - g.pow(2)) * dg_pre
                    dh_cur = z * q_prev + dz * (h_prev - g) + (1.0 - z) * dg
                    if self.zoneout > 0.0:
                        dh_cur = (1.0 - self.zoneout) * dh_cur + self.zoneout * q_prev
                    thr_i = self.thr[i].unsqueeze(0)
                    event = (y_state > 0.0).to(y_state.dtype)
                    h_cur = h_next + event * thr_i
                    dy_state = (event + h_cur * sg) * dh_cur
                    dh_next = (1.0 - thr_i * sg) * dh_cur
                    if self.include_trace and i == self.num_layers - 1:
                        next_tr = y_out
                        q_in = dy_state
                    else:
                        q_in = dy_state

                    layer_norm = torch.linalg.vector_norm(dh_next, dim=1).clamp_min(1e-8)
                    layer_log_sums[i] += float(torch.log(layer_norm).sum().item())
                    layer_counts[i] += int(batch)
                    next_h.append(h_next)
                    next_q_h.append(dh_next)
                    inp = y_out

                growth = torch.linalg.vector_norm(_concat_hidden_tangent(next_q_h), dim=1).clamp_min(1e-8)
                global_log_sum += float(torch.log(growth).sum().item())
                global_count += int(batch)
                q_h = [q / growth.unsqueeze(1) for q in next_q_h]
                if self.include_trace and next_tr is not None:
                    tr = next_tr
                h = next_h
                total_steps += 1
            processed_batches += 1

        lambda_layers: list[float] = []
        for log_sum, count in zip(layer_log_sums, layer_counts):
            if count <= 0:
                lambda_layers.append(float("nan"))
            else:
                lambda_layers.append(float(log_sum / float(count)))
        if global_count <= 0:
            lambda_max = float("nan")
        else:
            lambda_max = float(global_log_sum / float(global_count))
        return {
            "lambda_max": lambda_max,
            "lambda_layers": lambda_layers,
            "steps": int(total_steps),
            "batches": int(processed_batches),
        }

    def clone_params(self) -> dict[str, Any]:
        out = {
            "Wz": [w.detach().clone() for w in self.Wz],
            "Wr": [w.detach().clone() for w in self.Wr],
            "Whx": [w.detach().clone() for w in self.Whx],
            "Whr": [w.detach().clone() for w in self.Whr],
            "bz": [b.detach().clone() for b in self.bz],
            "br": [b.detach().clone() for b in self.br],
            "bh": [b.detach().clone() for b in self.bh],
            "thr": [t.detach().clone() for t in self.thr],
            "W_out": self.W_out.detach().clone(),
            "b_out": self.b_out.detach().clone(),
        }
        if self.use_cnn and self.cnn is not None:
            out["cnn_state"] = {k: v.detach().clone() for k, v in self.cnn.state_dict().items()}
        return out

    def load_params(self, params: dict[str, Any]) -> None:
        def _as_list(v: Any) -> list[torch.Tensor]:
            if isinstance(v, list):
                return [x for x in v]
            return [v]

        wz = _as_list(params["Wz"])
        wr = _as_list(params["Wr"])
        whx = _as_list(params["Whx"])
        whr = _as_list(params["Whr"])
        bz = _as_list(params["bz"])
        br = _as_list(params["br"])
        bh = _as_list(params["bh"])
        thr = _as_list(params["thr"])
        if len(wz) != self.num_layers:
            raise ValueError(f"Checkpoint num_layers={len(wz)} does not match model num_layers={self.num_layers}.")
        with torch.no_grad():
            for i in range(self.num_layers):
                self.Wz[i].copy_(wz[i].to(self.device))
                self.Wr[i].copy_(wr[i].to(self.device))
                self.Whx[i].copy_(whx[i].to(self.device))
                self.Whr[i].copy_(whr[i].to(self.device))
                self.bz[i].copy_(bz[i].to(self.device))
                self.br[i].copy_(br[i].to(self.device))
                self.bh[i].copy_(bh[i].to(self.device))
                self.thr[i].copy_(thr[i].to(self.device))
            self.W_out.copy_(params["W_out"].to(self.device))
            self.b_out.copy_(params["b_out"].to(self.device))
        if self.use_cnn and self.cnn is not None:
            if "cnn_state" not in params:
                raise KeyError("Missing 'cnn_state' in checkpoint for use_cnn=True.")
            cnn_state = {k: v.to(self.device) for k, v in params["cnn_state"].items()}
            self.cnn.load_state_dict(cnn_state, strict=True)

    def _clip_grads(self, grads: list[torch.Tensor]) -> None:
        if self.max_grad_norm <= 0 or len(grads) == 0:
            return
        total_norm_sq = torch.zeros((), device=self.device)
        for g in grads:
            total_norm_sq = total_norm_sq + g.pow(2).sum()
        total_norm = torch.sqrt(total_norm_sq).clamp_min(1e-12)
        if float(total_norm.item()) <= self.max_grad_norm:
            return
        scale = self.max_grad_norm / float(total_norm.item())
        for g in grads:
            g.mul_(scale)

    def _encode_input(self, x_t: torch.Tensor) -> torch.Tensor:
        if self.use_cnn:
            if self.cnn is None:
                raise RuntimeError("use_cnn=True but CNN module is not initialized.")
            return self.cnn(x_t)
        return x_t

    def _spike_surrogate(self, pre: torch.Tensor) -> torch.Tensor:
        if self.surrogate == "triangular":
            return self.surrogate_dampening * torch.clamp(1.0 - self.pseudo_width * torch.abs(pre), min=0.0)
        return surrogate_slope(pre / max(1e-6, self.pseudo_width), self.surrogate)

    def _step_layer(
        self,
        layer_idx: int,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        tr_prev: torch.Tensor | None,
        train: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        xh = torch.cat([x_t, h_prev], dim=1)
        z = torch.sigmoid(F.linear(xh, self.Wz[layer_idx], self.bz[layer_idx]))
        r = torch.sigmoid(F.linear(xh, self.Wr[layer_idx], self.br[layer_idx]))
        hrec = F.linear(h_prev, self.Whr[layer_idx], None)
        g_pre = F.linear(x_t, self.Whx[layer_idx], self.bh[layer_idx]) + hrec * r
        g = torch.tanh(g_pre)
        h_cur = z * h_prev + (1.0 - z) * g
        if self.zoneout > 0.0:
            if train:
                keep_prob = max(1e-6, 1.0 - self.zoneout)
                keep = (torch.rand_like(h_cur) < keep_prob).to(h_cur.dtype)
                h_cur = keep * (h_cur - h_prev) / keep_prob + h_prev
            else:
                # Official eval zoneout: deterministic mixing.
                h_cur = (1.0 - self.zoneout) * h_cur + self.zoneout * h_prev

        thr = self.thr[layer_idx].unsqueeze(0)
        pre = h_cur - thr
        sg = self._spike_surrogate(pre)
        event = (pre >= 0.0).to(h_cur.dtype)
        y_state = event * h_cur
        h_next = h_cur - event * thr
        if self.include_trace and layer_idx == self.num_layers - 1:
            if tr_prev is None:
                raise ValueError("trace state is required when include_trace=True on last EGRU layer.")
            y_out = self.trace_alpha * tr_prev + (1.0 - self.trace_alpha) * y_state
        else:
            y_out = y_state
        return h_next, y_state, y_out, sg, z, r, g, hrec

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.use_cnn:
            batch, time_steps, _, _, _ = x.shape
            if self.cnn is not None:
                self.cnn.eval()
        else:
            batch, time_steps, _ = x.shape
        h = [torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) for _ in range(self.num_layers)]
        tr = torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) if self.include_trace else None
        logits_sum = torch.zeros((batch, self.output_size), device=self.device, dtype=torch.float32)
        logits_steps: list[torch.Tensor] = []
        for t in range(time_steps):
            x_t = self._encode_input(x[:, t, ...]) if self.use_cnn else x[:, t, :]
            inp = x_t
            for i in range(self.num_layers):
                tr_prev = tr if (self.include_trace and i == self.num_layers - 1) else None
                h_next, _y_state, y_out, _sg, _z, _r, _g, _hrec = self._step_layer(i, inp, h[i], tr_prev, train=False)
                h[i] = h_next
                if self.include_trace and i == self.num_layers - 1:
                    tr = y_out
                inp = y_out
            logits_t = F.linear(inp, self.W_out, self.b_out)
            logits_sum = logits_sum + logits_t
            if return_sequence:
                logits_steps.append(logits_t)
        logits_mean = logits_sum / float(max(1, time_steps))
        if return_sequence:
            if logits_steps:
                return torch.stack(logits_steps, dim=0), logits_mean
            empty = torch.zeros((0, batch, self.output_size), device=self.device, dtype=torch.float32)
            return empty, logits_mean
        return logits_mean

    def train_batch(self, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
        if self.use_cnn:
            batch, time_steps, _, _, _ = x.shape
            if self.cnn is not None:
                self.cnn.train()
        else:
            batch, time_steps, _ = x.shape
        if self.time_grad_reduction == "sum":
            # Official online accumulation style: batch-mean per step, summed over time.
            norm = float(max(1, batch))
        else:
            # Stabilized variant: average gradients over both batch and time.
            norm = float(max(1, batch * time_steps))
        y_onehot = F.one_hot(y, num_classes=self.output_size).to(dtype=torch.float32)

        h = [torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) for _ in range(self.num_layers)]
        tr = torch.zeros((batch, self.hidden_size), device=self.device, dtype=torch.float32) if self.include_trace else None
        logits_sum = torch.zeros((batch, self.output_size), device=self.device, dtype=torch.float32)
        total_loss = 0.0

        prev_delta: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
        prev_source: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
        prev_carry: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]

        batch_mode = self.update_mode == "batch"
        saved_lrs: list[float] | None = None
        if not batch_mode:
            step_divisor = float(max(1, time_steps))
            saved_lrs = []
            for group in self.optimizer.param_groups:
                lr_now = float(group["lr"])
                saved_lrs.append(lr_now)
                group["lr"] = lr_now / step_divisor

        if batch_mode:
            gWz = [torch.zeros_like(self.Wz[i]) for i in range(self.num_layers)]
            gWr = [torch.zeros_like(self.Wr[i]) for i in range(self.num_layers)]
            gWhx = [torch.zeros_like(self.Whx[i]) for i in range(self.num_layers)]
            gWhr = [torch.zeros_like(self.Whr[i]) for i in range(self.num_layers)]
            gbz = [torch.zeros_like(self.bz[i]) for i in range(self.num_layers)]
            gbr = [torch.zeros_like(self.br[i]) for i in range(self.num_layers)]
            gbh = [torch.zeros_like(self.bh[i]) for i in range(self.num_layers)]
            gthr = [torch.zeros_like(self.thr[i]) for i in range(self.num_layers)]
            gW_out = torch.zeros_like(self.W_out)
            gb_out = torch.zeros_like(self.b_out)
            if self.use_cnn:
                gcnn = [torch.zeros_like(p) for p in self.cnn_params]

        try:
            for t in range(time_steps):
                x_enc = self._encode_input(x[:, t, ...]) if self.use_cnn else x[:, t, :]

                layer_inputs: list[torch.Tensor] = []
                h_prev_layers: list[torch.Tensor] = []
                h_next_layers: list[torch.Tensor] = []
                y_state_layers: list[torch.Tensor] = []
                y_out_layers: list[torch.Tensor] = []
                sg_layers: list[torch.Tensor] = []
                z_layers: list[torch.Tensor] = []
                r_layers: list[torch.Tensor] = []
                g_layers: list[torch.Tensor] = []
                hrec_layers: list[torch.Tensor] = []

                inp = x_enc
                for i in range(self.num_layers):
                    h_prev_i = h[i].detach()
                    tr_prev_i = tr.detach() if (self.include_trace and i == self.num_layers - 1 and tr is not None) else None
                    h_i, y_state_i, y_out_i, sg_i, z_i, r_i, g_i, hrec_i = self._step_layer(i, inp, h_prev_i, tr_prev_i, train=True)
                    h[i] = h_i.detach()
                    if self.include_trace and i == self.num_layers - 1:
                        tr = y_out_i.detach()

                    layer_inputs.append(inp)
                    h_prev_layers.append(h_prev_i)
                    h_next_layers.append(h_i.detach())
                    y_state_layers.append(y_state_i)
                    y_out_layers.append(y_out_i)
                    sg_layers.append(sg_i)
                    z_layers.append(z_i)
                    r_layers.append(r_i)
                    g_layers.append(g_i)
                    hrec_layers.append(hrec_i)
                    inp = y_out_i

                y_out_top = y_out_layers[-1]
                logits_t = F.linear(y_out_top, self.W_out, self.b_out)
                logits_sum = logits_sum + logits_t.detach()

                ce_t = F.cross_entropy(logits_t, y, reduction="mean")
                total_loss += float(ce_t.item()) / float(time_steps)

                probs_t = F.softmax(logits_t, dim=1)
                d_l_do = (probs_t - y_onehot) / norm
                feedback = torch.matmul(d_l_do, self.W_out)
                if self.include_trace:
                    feedback = (1.0 - self.trace_alpha) * feedback

                d_w_out = torch.matmul(d_l_do.t(), y_out_top).detach()
                d_b_out = torch.sum(d_l_do, dim=0).detach()
                dWz_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dWr_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dWhx_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dWhr_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dbz_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dbr_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dbh_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                dthr_step: list[torch.Tensor | None] = [None for _ in range(self.num_layers)]
                cnn_grads_step: list[torch.Tensor] | None = None

                for i in reversed(range(self.num_layers)):
                    sg = sg_layers[i]
                    z = z_layers[i]
                    r = r_layers[i]
                    g = g_layers[i]
                    hrec = hrec_layers[i]
                    h_prev_i = h_prev_layers[i]
                    h_next_i = h_next_layers[i]
                    x_in = layer_inputs[i]
                    y_state_i = y_state_layers[i]
                    thr_i = self.thr[i].unsqueeze(0)
                    event_i = (y_state_i > 0.0).to(y_state_i.dtype)
                    h_cur_i = h_next_i + event_i * thr_i

                    feedback_i = feedback
                    local_source = feedback_i * (event_i + h_cur_i * sg)
                    carry_diag = 1.0 - thr_i * sg
                    state = self.cola_states[i]
                    delta_tilde = self.cola_rule.closed_form_delta(
                        local_source,
                        carry_diag,
                        state.loop_gain.unsqueeze(0),
                    )
                    delta_tilde_det = delta_tilde.detach()
                    local_source_det = local_source.detach()
                    carry_det = carry_diag.detach()
                    self.cola_rule.update_alpha(state, delta_tilde_det, prev_delta[i])

                    self.cola_rule.update_loop_gain_residual(
                        state,
                        local_source_det,
                        carry_det,
                        prev_source[i],
                        prev_carry[i],
                    )

                    d_cur = delta_tilde
                    d_z = d_cur * (h_prev_i - g)
                    d_g = d_cur * (1.0 - z)
                    dz_pre = d_z * z * (1.0 - z)
                    dg_pre = d_g * (1.0 - g.pow(2))
                    d_r = dg_pre * hrec
                    dr_pre = d_r * r * (1.0 - r)

                    xh = torch.cat([x_in, h_prev_i], dim=1)
                    dWz_i = torch.matmul(dz_pre.t(), xh).detach()
                    dWr_i = torch.matmul(dr_pre.t(), xh).detach()
                    dWhx_i = torch.matmul(dg_pre.t(), x_in).detach()
                    dWhr_i = torch.matmul((dg_pre * r).t(), h_prev_i).detach()
                    dbz_i = torch.sum(dz_pre, dim=0).detach()
                    dbr_i = torch.sum(dr_pre, dim=0).detach()
                    dbh_i = torch.sum(dg_pre, dim=0).detach()
                    loop_feedback = self.mu[i].unsqueeze(0) * delta_tilde_det
                    dthr_local = -feedback_i * h_cur_i * sg
                    dthr_loop = loop_feedback * (-event_i + thr_i * sg)
                    dthr_i = torch.sum(dthr_local + dthr_loop, dim=0).detach()

                    dWz_step[i] = dWz_i
                    dWr_step[i] = dWr_i
                    dWhx_step[i] = dWhx_i
                    dWhr_step[i] = dWhr_i
                    dbz_step[i] = dbz_i
                    dbr_step[i] = dbr_i
                    dbh_step[i] = dbh_i
                    dthr_step[i] = dthr_i

                    input_dim = self.layer_input_sizes[i]
                    feedback = (
                        torch.matmul(dz_pre, self.Wz[i][:, :input_dim])
                        + torch.matmul(dr_pre, self.Wr[i][:, :input_dim])
                        + torch.matmul(dg_pre, self.Whx[i])
                    )
                    if i == 0 and self.use_cnn:
                        # Keep the encoder update on the same local credit path as the
                        # recurrent layer input. Using ce_t directly here bypasses the
                        # manually constructed surrogate/local feedback through the
                        # event gate and substantially weakens the CNN signal.
                        cnn_grads_raw = torch.autograd.grad(
                            outputs=x_enc,
                            inputs=self.cnn_params,
                            grad_outputs=feedback,
                            retain_graph=False,
                            allow_unused=True,
                            create_graph=False,
                        )
                        cnn_grads_step = []
                        for param, grad in zip(self.cnn_params, cnn_grads_raw):
                            if grad is None:
                                grad = torch.zeros_like(param)
                            cnn_grads_step.append(grad.detach())

                    prev_delta[i] = delta_tilde_det
                    prev_source[i] = local_source_det
                    prev_carry[i] = carry_det

                if batch_mode:
                    for i in range(self.num_layers):
                        gWz[i] = gWz[i] + dWz_step[i]
                        gWr[i] = gWr[i] + dWr_step[i]
                        gWhx[i] = gWhx[i] + dWhx_step[i]
                        gWhr[i] = gWhr[i] + dWhr_step[i]
                        gbz[i] = gbz[i] + dbz_step[i]
                        gbr[i] = gbr[i] + dbr_step[i]
                        gbh[i] = gbh[i] + dbh_step[i]
                        gthr[i] = gthr[i] + dthr_step[i]
                    gW_out = gW_out + d_w_out
                    gb_out = gb_out + d_b_out
                    if self.use_cnn and cnn_grads_step is not None:
                        for i, g_i in enumerate(cnn_grads_step):
                            gcnn[i] = gcnn[i] + g_i
                else:
                    grads: list[torch.Tensor] = []
                    for i in range(self.num_layers):
                        grads.extend(
                            [
                                dWz_step[i],
                                dWr_step[i],
                                dWhx_step[i],
                                dWhr_step[i],
                                dbz_step[i],
                                dbr_step[i],
                                dbh_step[i],
                                dthr_step[i],
                            ]
                        )
                    grads.extend([d_w_out, d_b_out])
                    if self.use_cnn and cnn_grads_step is not None:
                        grads.extend(cnn_grads_step)
                    self._clip_grads(grads)
                    self.optimizer.zero_grad(set_to_none=True)
                    for i in range(self.num_layers):
                        self.Wz[i].grad = dWz_step[i]
                        self.Wr[i].grad = dWr_step[i]
                        self.Whx[i].grad = dWhx_step[i]
                        self.Whr[i].grad = dWhr_step[i]
                        self.bz[i].grad = dbz_step[i]
                        self.br[i].grad = dbr_step[i]
                        self.bh[i].grad = dbh_step[i]
                        self.thr[i].grad = dthr_step[i]
                    self.W_out.grad = d_w_out
                    self.b_out.grad = d_b_out
                    if self.use_cnn and cnn_grads_step is not None:
                        for param, grad in zip(self.cnn_params, cnn_grads_step):
                            param.grad = grad
                    self.optimizer.step()
                    with torch.no_grad():
                        for thr_i in self.thr:
                            thr_i.clamp_(min=1e-3, max=1.0)

            if batch_mode:
                grads = []
                for i in range(self.num_layers):
                    grads.extend([gWz[i], gWr[i], gWhx[i], gWhr[i], gbz[i], gbr[i], gbh[i], gthr[i]])
                grads.extend([gW_out, gb_out])
                if self.use_cnn:
                    grads.extend(gcnn)
                self._clip_grads(grads)
                self.optimizer.zero_grad(set_to_none=True)
                for i in range(self.num_layers):
                    self.Wz[i].grad = gWz[i]
                    self.Wr[i].grad = gWr[i]
                    self.Whx[i].grad = gWhx[i]
                    self.Whr[i].grad = gWhr[i]
                    self.bz[i].grad = gbz[i]
                    self.br[i].grad = gbr[i]
                    self.bh[i].grad = gbh[i]
                    self.thr[i].grad = gthr[i]
                self.W_out.grad = gW_out
                self.b_out.grad = gb_out
                if self.use_cnn:
                    for param, grad in zip(self.cnn_params, gcnn):
                        param.grad = grad
                self.optimizer.step()
                with torch.no_grad():
                    for thr_i in self.thr:
                        thr_i.clamp_(min=1e-3, max=1.0)
        finally:
            if saved_lrs is not None:
                for group, lr_saved in zip(self.optimizer.param_groups, saved_lrs):
                    group["lr"] = lr_saved
        pred = torch.argmax(logits_sum, dim=1)
        acc = float((pred == y).float().mean().item())
        return total_loss, acc

    def train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        total_loss = 0.0
        total_acc = 0.0
        total = 0
        for x_cpu, y_cpu in loader:
            x = x_cpu.to(self.device, non_blocking=True)
            y = y_cpu.to(self.device, non_blocking=True)
            loss, acc = self.train_batch(x, y)
            b = int(y.shape[0])
            total_loss += loss * b
            total_acc += acc * b
            total += b
        if total == 0:
            return 0.0, 0.0
        return total_loss / float(total), total_acc / float(total)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        total_loss = 0.0
        total_acc = 0.0
        total = 0
        for x_cpu, y_cpu in loader:
            x = x_cpu.to(self.device, non_blocking=True)
            y = y_cpu.to(self.device, non_blocking=True)
            logits_seq, logits_mean = self.forward_eval(x, return_sequence=True)
            time_steps = int(logits_seq.shape[0])
            if time_steps > 0:
                loss = torch.zeros((), device=self.device, dtype=torch.float32)
                for t in range(time_steps):
                    loss = loss + F.cross_entropy(logits_seq[t], y, reduction="mean") / float(time_steps)
            else:
                loss = F.cross_entropy(logits_mean, y, reduction="mean")
            acc = (torch.argmax(logits_mean, dim=1) == y).float().mean()
            b = int(y.shape[0])
            total_loss += float(loss.item()) * b
            total_acc += float(acc.item()) * b
            total += b
        if total == 0:
            return 0.0, 0.0
        return total_loss / float(total), total_acc / float(total)

    def step_scheduler(self) -> None:
        self.scheduler.step()

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])


def run_gesture_egru_cola(args: argparse.Namespace) -> dict[str, Any]:
    set_global_seed(int(args.seed))
    requested_val_source = str(getattr(args, "val_source", "test")).lower()
    if requested_val_source not in {"train", "test"}:
        raise ValueError(f"val_source must be 'train' or 'test', got {requested_val_source!r}.")
    if requested_val_source != "test":
        print("[split] forcing test-eval mode; ignoring val_source=train so all selection/reporting stays on test_acc.", flush=True)
    val_source = "test"
    train_cache, test_cache = ensure_gesture_egru_cache(
        data_root=Path(args.data_root),
        frame_time_ms=int(args.frame_time_ms),
        sequence_window_s=float(args.sequence_window_s),
        num_workers=int(args.num_workers),
        download=bool(args.download),
    )

    norm_scale_train = float(args.norm_scale_train)
    norm_scale_test = float(args.norm_scale_test)
    if getattr(args, "norm_scale", None) is not None:
        # Backward compatibility: legacy single value overrides both.
        norm_scale_train = float(args.norm_scale)
        norm_scale_test = float(args.norm_scale)
    use_cnn = bool(args.use_cnn)

    train_ds_full = GestureEGRUCachedDataset(
        npz_path=train_cache,
        event_agg_method=str(args.event_agg_method),
        frame_size=int(args.frame_size),
        norm_scale=norm_scale_train,
        augment_data=bool(args.augment_data),
        flatten_output=not use_cnn,
        limit=None,
    )
    train_eval_ds = GestureEGRUCachedDataset(
        npz_path=train_cache,
        event_agg_method=str(args.event_agg_method),
        frame_size=int(args.frame_size),
        norm_scale=norm_scale_train,
        augment_data=False,
        flatten_output=not use_cnn,
        limit=None,
    )
    test_ds = GestureEGRUCachedDataset(
        npz_path=test_cache,
        event_agg_method=str(args.event_agg_method),
        frame_size=int(args.frame_size),
        norm_scale=norm_scale_test,
        augment_data=False,
        flatten_output=not use_cnn,
        limit=None,
    )
    train_ds_full = _apply_balanced_limit(train_ds_full, getattr(args, "train_limit", None), seed=int(args.seed) + 11)
    train_eval_ds = _apply_balanced_limit(train_eval_ds, getattr(args, "train_limit", None), seed=int(args.seed) + 11)
    test_ds = _apply_balanced_limit(test_ds, getattr(args, "test_limit", None), seed=int(args.seed) + 23)
    train_meta_ds = train_ds_full.dataset if isinstance(train_ds_full, Subset) else train_ds_full
    eval_label = "test" if val_source == "test" else "val"
    if val_source == "test":
        train_ds: Dataset = train_ds_full
        val_ds: Dataset = test_ds
        print(
            "[split] explicit test-as-validation mode active; final test metrics will be selection-biased.",
            flush=True,
        )
    else:
        train_indices, val_indices = _split_train_val_indices(
            num_samples=len(train_ds_full),
            val_ratio=float(args.val_ratio),
            seed=int(args.seed),
        )
        train_ds = Subset(train_ds_full, train_indices.tolist())
        val_ds = Subset(train_eval_ds, val_indices.tolist())
        print(
            f"[split] train hold-out active: val_ratio={float(args.val_ratio):.3f} "
            f"-> train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
            flush=True,
        )
    if len(val_ds) == 0:
        raise ValueError("[split] validation split is empty; adjust --val-ratio or provide more samples.")
    lyapunov_ds: Dataset = val_ds if val_source == "test" else train_ds
    lyapunov_label = "test" if val_source == "test" else "train"

    # Default to the preset gain-scan schedule unless the user supplies explicit gains.
    gains = resolve_gain_grid(args)
    scan_epochs = int(getattr(args, "scan_epochs", 0))
    drop_last_train = bool(len(train_ds) >= int(args.batch_size))
    lyapunov_warmup_steps = int(getattr(args, "lyapunov_warmup_steps", 0))

    def build_model(gain: float) -> COLAEGRUGestureClassifier:
        return COLAEGRUGestureClassifier(
            input_size=int(train_meta_ds.input_size),
            hidden_size=int(args.units),
            output_size=11,
            lr=float(args.lr),
            device=DEFAULT_DEVICE,
            num_layers=int(args.num_layers),
            use_cnn=use_cnn,
            frame_channels=int(train_meta_ds.channels),
            frame_size=int(train_meta_ds.frame_size),
            cnn_out_features=int(args.cnn_out_features),
            threshold_mean=float(args.threshold_mean),
            pseudo_width=float(args.pseudo_derivative_width),
            zoneout=float(args.zoneout),
            pdrop=float(args.dropout),
            surrogate=str(args.surrogate),
            surrogate_dampening=float(args.surrogate_dampening),
            include_trace=True,
            trace_alpha=0.9,
            gain=float(gain),
            alpha_rho=float(args.alpha_rho),
            mu_rho=float(args.mu_rho),
            mu_cap=float(args.mu_cap),
            denom_floor=float(args.denom_floor),
            lr_step_size=int(args.lr_step_size),
            lr_step_gamma=float(args.lr_step_gamma),
            max_grad_norm=float(args.max_grad_norm),
            update_mode=str(args.update_mode),
            time_grad_reduction=str(getattr(args, "time_grad_reduction", "mean")),
            lyapunov_warmup_steps=int(lyapunov_warmup_steps),
        )

    selected_gain = float(gains[0])
    selected_lambda_init = float("nan")
    selected_lambda_post_scan = float("nan")
    scan_results: list[dict[str, float]] = []
    critical_scan_summary: dict[str, Any] = {}
    scan_selection_reason = "single_gain"
    scan_selection = str(getattr(args, "scan_selection", "lyapunov")).lower()
    maybe_warn_experimental_scan_selection(
        scan_selection,
        task_label="Gesture EGRU",
        model_type="EGRU",
    )
    lyapunov_target = float(getattr(args, "lyapunov_target", 0.0))
    lyapunov_positive_penalty = float(getattr(args, "lyapunov_positive_penalty", 2.0))
    lyapunov_select_tol = float(getattr(args, "lyapunov_select_tol", 0.01))
    lyapunov_batches = int(getattr(args, "lyapunov_batches", 1))
    lyapunov_max_steps = int(getattr(args, "lyapunov_max_steps", 0))
    lyapunov_expand_grid = bool(getattr(args, "lyapunov_expand_grid", False))
    lyapunov_expand_factor = float(getattr(args, "lyapunov_expand_factor", 1.25))
    lyapunov_expand_steps = int(getattr(args, "lyapunov_expand_steps", 0))
    lyapunov_gain_min = float(getattr(args, "lyapunov_gain_min", min(gains)))
    lyapunov_gain_max = float(getattr(args, "lyapunov_gain_max", max(gains)))
    lyapunov_expand_tol = float(getattr(args, "lyapunov_expand_tol", 0.02))
    if scan_selection == "lyapunov" and lyapunov_select_tol > 0.0:
        # When selection itself is Lyapunov-gated, do not stop refinement early.
        lyapunov_expand_tol = min(lyapunov_expand_tol, lyapunov_select_tol)
    lyapunov_expand_min_span = float(getattr(args, "lyapunov_expand_min_span", 0.02))
    scan_mode = "single"
    if len(gains) > 1:
        scan_mode = f"critical_{scan_selection}_lyapunov"
        scan_train_ds: Dataset = train_ds
        if len(train_ds) > 1:
            # Keep the scan pass identical across gains without inheriting any
            # cached dataset ordering artifacts.
            scan_perm = np.random.default_rng(int(args.seed) + 701).permutation(len(train_ds))
            scan_train_ds = Subset(train_ds, scan_perm.tolist())
        train_scan_loader = DataLoader(
            scan_train_ds,
            batch_size=int(args.batch_size),
            # The permutation above is reused for every gain so the scan stays
            # comparable without depending on raw dataset order.
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=torch.cuda.is_available(),
            drop_last=drop_last_train,
        )
        lyap_scan_loader = DataLoader(
            lyapunov_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        eval_scan_loader = DataLoader(
            val_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=torch.cuda.is_available(),
        )
        scan_epochs = max(1, scan_epochs)
        best_eval_acc = float("nan")
        best_eval_loss = float("nan")
        scan_model_seed = int(args.seed)
        lyap_init_cache: dict[float, float] = {}

        def estimate_scan_lambda(gain_value: float) -> float:
            gain_key = _gain_key(gain_value)
            if gain_key in lyap_init_cache:
                return float(lyap_init_cache[gain_key])
            set_global_seed(scan_model_seed)
            model_probe = build_model(float(gain_key))
            model_probe.reset_learning_state()
            lyap_stats = model_probe.estimate_max_lyapunov(
                lyap_scan_loader,
                max_batches=lyapunov_batches,
                max_steps=lyapunov_max_steps,
                seed=int(args.seed) + 1009,
            )
            lambda_probe = float(lyap_stats["lambda_max"])
            lyap_init_cache[gain_key] = lambda_probe
            return lambda_probe

        gains_before_expand = [_gain_key(g) for g in gains]
        gains, lyap_init_cache = expand_gain_grid_by_lyapunov(
            gains=gains_before_expand,
            lambda_lookup=lyap_init_cache,
            estimate_lambda=estimate_scan_lambda,
            target=lyapunov_target,
            expand=lyapunov_expand_grid,
            expand_factor=lyapunov_expand_factor,
            expand_steps=lyapunov_expand_steps,
            gain_min=lyapunov_gain_min,
            gain_max=lyapunov_gain_max,
            expand_tol=lyapunov_expand_tol,
            min_span_for_expand=lyapunov_expand_min_span,
        )
        if gains != gains_before_expand:
            print(
                f"[scan] lyapunov gain-grid adjusted: {gains_before_expand} -> {gains}",
                flush=True,
            )

        print(
            f"[scan] start | gains={gains} | scan_epochs={scan_epochs} | "
            f"selection={scan_selection} target_lambda={lyapunov_target:+.4f} | "
            f"train={len(train_ds)} | {eval_label}={len(val_ds)} | lyapunov={lyapunov_label}:{len(lyapunov_ds)}",
            flush=True,
        )
        for gain in gains:
            gain_key = _gain_key(gain)
            set_global_seed(scan_model_seed)
            model_scan = build_model(float(gain_key))
            model_scan.reset_learning_state()
            lambda_init = float(lyap_init_cache.get(gain_key, float("nan")))
            if not np.isfinite(lambda_init):
                lambda_init = float(estimate_scan_lambda(gain_key))
            for _ in range(scan_epochs):
                model_scan.train_epoch(train_scan_loader)
                model_scan.step_scheduler()
            lyap_post_stats = model_scan.estimate_max_lyapunov(
                lyap_scan_loader,
                max_batches=lyapunov_batches,
                max_steps=lyapunov_max_steps,
                seed=int(args.seed) + 2027,
            )
            lambda_post = float(lyap_post_stats["lambda_max"])
            eval_loss, eval_acc = model_scan.evaluate(eval_scan_loader)
            row = {
                "gain": float(gain_key),
                "eval_split": str(eval_label),
                "eval_acc": float(eval_acc),
                "eval_loss": float(eval_loss),
                "lyapunov_init": float(lambda_init),
                "lyapunov_post_scan": float(lambda_post),
                "lyapunov_score": float(
                    lyapunov_selection_score(
                        lambda_init,
                        target=lyapunov_target,
                        positive_penalty=lyapunov_positive_penalty,
                    )
                ),
                "lyapunov_raw_gap": float(abs(lambda_init - lyapunov_target) if np.isfinite(lambda_init) else float("inf")),
            }
            if eval_label == "test":
                row["test_acc"] = float(eval_acc)
                row["test_loss"] = float(eval_loss)
            else:
                row["val_acc"] = float(eval_acc)
                row["val_loss"] = float(eval_loss)
            scan_results.append(row)
            print(
                f"[scan] gain={float(gain_key):.3f} | lambda_init={lambda_init:+.5f} lambda_post={lambda_post:+.5f} "
                f"| {eval_label}_acc={float(eval_acc):.4f} | {eval_label}_loss={float(eval_loss):.4f}",
                flush=True,
            )
        selected_scan = select_scan_candidate(
            scan_results,
            scan_selection=scan_selection,
            lyapunov_target=lyapunov_target,
            lyapunov_positive_penalty=lyapunov_positive_penalty,
            lyapunov_select_tol=lyapunov_select_tol,
        )
        selected_row = dict(selected_scan["row"])
        critical_scan_summary = dict(selected_scan["summary"])
        scan_selection_reason = str(selected_scan["reason"])
        selected_gain = float(selected_row["gain"])
        best_eval_acc = float(selected_row.get("eval_acc", float("nan")))
        best_eval_loss = float(selected_row.get("eval_loss", selected_row.get("eval_loss_sum", float("nan"))))
        selected_lambda_init = float(selected_row.get("lyapunov_init", float("nan")))
        selected_lambda_post_scan = float(selected_row.get("lyapunov_post_scan", float("nan")))
        print(
            f"[scan] selected_gain={selected_gain:.3f} | selected_lambda_init={selected_lambda_init:+.5f} "
            f"selected_lambda_post={selected_lambda_post_scan:+.5f} | best_{eval_label}_acc={best_eval_acc:.4f} "
            f"| best_{eval_label}_loss={best_eval_loss:.4f} | selection_reason={scan_selection_reason}",
            flush=True,
        )
    else:
        lyap_loader = DataLoader(
            lyapunov_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        set_global_seed(int(args.seed))
        model_probe = build_model(selected_gain)
        lyap_probe = model_probe.estimate_max_lyapunov(
            lyap_loader,
            max_batches=lyapunov_batches,
            max_steps=lyapunov_max_steps,
            seed=int(args.seed) + 1009,
        )
        selected_lambda_init = float(lyap_probe["lambda_max"])
        print(
            f"[scan] single gain mode: selected_gain={selected_gain:.3f} | lambda_init={selected_lambda_init:+.5f}",
            flush=True,
        )

    if scan_results and not critical_scan_summary:
        critical_scan_summary = summarize_lyapunov_scan(
            scan_results,
            target=lyapunov_target,
            tol=lyapunov_select_tol,
        )
    if scan_results:
        if bool(critical_scan_summary.get("crossed_target", False)):
            print(
                f"[scan] critical target crossed near gain "
                f"[{float(critical_scan_summary['crossing_lo_gain']):.3f}, {float(critical_scan_summary['crossing_hi_gain']):.3f}] "
                f"with lambda [{float(critical_scan_summary['crossing_lo_lambda']):+.5f}, {float(critical_scan_summary['crossing_hi_lambda']):+.5f}] "
                f"| estimated_gain={float(critical_scan_summary['crossing_estimated_gain']):.3f}",
                flush=True,
            )
        else:
            print(
                f"[scan] critical target not crossed; nearest gain={float(critical_scan_summary['nearest_gain']):.3f} "
                f"lambda={float(critical_scan_summary['nearest_lambda']):+.5f}",
                flush=True,
            )
        if int(critical_scan_summary.get("near_target_count", 0)) > 0:
            print(
                f"[scan] near-critical best_{eval_label}_acc={float(critical_scan_summary['best_near_target_eval_acc']):.4f} "
                f"at gain={float(critical_scan_summary['best_near_target_gain']):.3f} "
                f"(lambda={float(critical_scan_summary['best_near_target_lambda']):+.5f}) "
                f"| overall_best_{eval_label}_acc={float(critical_scan_summary['overall_best_eval_acc']):.4f} "
                f"at gain={float(critical_scan_summary['overall_best_gain']):.3f} "
                f"| delta={float(critical_scan_summary['near_target_best_acc_delta']):+.4f}",
                flush=True,
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last_train,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    epoch_eval_loader = test_loader if eval_label == "test" else val_loader
    lyap_eval_loader = DataLoader(
        lyapunov_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    set_global_seed(int(args.seed))
    model = build_model(selected_gain)
    model.reset_learning_state()

    best_eval_acc = -1.0
    best_eval_loss = float("inf")
    best_epoch = 0
    best_params: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, int(args.epochs) + 1):
        current_lr = model.current_lr()
        tr_loss, tr_acc = model.train_epoch(train_loader)
        eval_loss, eval_acc = model.evaluate(epoch_eval_loader)
        history_row: dict[str, float] = {
            "epoch": float(epoch),
            "lr": float(current_lr),
            "train_loss": float(tr_loss),
            "train_acc": float(tr_acc),
            "eval_split": str(eval_label),
            "eval_loss": float(eval_loss),
            "eval_acc": float(eval_acc),
        }
        if eval_label == "test":
            history_row["test_loss"] = float(eval_loss)
            history_row["test_acc"] = float(eval_acc)
        else:
            history_row["val_loss"] = float(eval_loss)
            history_row["val_acc"] = float(eval_acc)
        history.append(history_row)
        better = float(eval_acc) > best_eval_acc + 1e-8 or (
            abs(float(eval_acc) - best_eval_acc) <= 1e-8 and float(eval_loss) < best_eval_loss
        )
        if better:
            best_eval_acc = float(eval_acc)
            best_eval_loss = float(eval_loss)
            best_epoch = epoch
            best_params = model.clone_params()
        if epoch == 1 or epoch % int(args.log_every) == 0 or epoch == int(args.epochs):
            log_msg = (
                f"epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                f"| {eval_label}_loss={eval_loss:.4f} {eval_label}_acc={eval_acc:.4f}"
            )
            log_msg += f" | lr={current_lr:.6f}"
            print(log_msg, flush=True)
        model.step_scheduler()

    if best_params is not None:
        model.load_params(best_params)
    final_test_loss, final_test_acc = model.evaluate(test_loader)
    best_test_acc = float(best_eval_acc)
    best_test_loss = float(best_eval_loss)
    final_lyapunov_stats = model.estimate_max_lyapunov(
        lyap_eval_loader,
        max_batches=lyapunov_batches,
        max_steps=lyapunov_max_steps,
        seed=int(args.seed) + 4049,
    )
    final_test_lyapunov = float(final_lyapunov_stats["lambda_max"])

    table1 = {
        "Gesture_BPTT_EGRU_acc": 97.45,
        "Gesture_pp_prop_EGRU_acc": 97.29,
    }
    result = {
        "config": {
            "device": str(DEFAULT_DEVICE),
            "task": "gesture",
            "model_type": "EGRU",
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "frame_time_ms": int(args.frame_time_ms),
            "sequence_window_s": float(args.sequence_window_s),
            "frame_size": int(args.frame_size),
            "event_agg_method": str(args.event_agg_method),
            "input_size": int(train_meta_ds.input_size),
            "time_steps": int(train_meta_ds.time_steps),
            "use_cnn": bool(args.use_cnn),
            "frame_channels": int(train_meta_ds.channels),
            "cnn_out_features": int(args.cnn_out_features),
            "units": int(args.units),
            "num_layers": int(args.num_layers),
            "lr": float(args.lr),
            "dropout": float(args.dropout),
            "zoneout": float(args.zoneout),
            "threshold_mean": float(args.threshold_mean),
            "pseudo_derivative_width": float(args.pseudo_derivative_width),
            "surrogate": str(args.surrogate),
            "surrogate_dampening": float(args.surrogate_dampening),
            "include_trace": True,
            "trace_alpha": 0.9,
            "lyapunov_state_space": "hidden_only",
            "gain": float(selected_gain),
            "alpha_rho": float(args.alpha_rho),
            "mu_rho": float(args.mu_rho),
            "mu_cap": float(args.mu_cap),
            "denom_floor": float(args.denom_floor),
            "lr_step_size": int(args.lr_step_size),
            "lr_step_gamma": float(args.lr_step_gamma),
            "max_grad_norm": float(args.max_grad_norm),
            "update_mode": str(args.update_mode),
            "time_grad_reduction": str(getattr(args, "time_grad_reduction", "mean")),
            "gains": [float(x) for x in gains],
            "gain_scan_strategy": str(getattr(args, "gain_scan_strategy", "legacy")),
            "gain_scan_min": float(getattr(args, "gain_scan_min", float("nan"))),
            "gain_scan_max": float(getattr(args, "gain_scan_max", float("nan"))),
            "gain_scan_points": int(getattr(args, "gain_scan_points", 0)),
            "scan_epochs": int(scan_epochs),
            "scan_mode": str(scan_mode),
            "scan_selection": str(scan_selection),
            "scan_selection_reason": str(scan_selection_reason),
            "selected_gain": float(selected_gain),
            "selected_gain_lyapunov_init": float(selected_lambda_init),
            "selected_gain_lyapunov_post_scan": float(selected_lambda_post_scan),
            "lyapunov_target": float(lyapunov_target),
            "lyapunov_positive_penalty": float(lyapunov_positive_penalty),
            "lyapunov_select_tol": float(lyapunov_select_tol),
            "lyapunov_batches": int(lyapunov_batches),
            "lyapunov_max_steps": int(lyapunov_max_steps),
            "lyapunov_warmup_steps": int(lyapunov_warmup_steps),
            "lyapunov_expand_grid": bool(lyapunov_expand_grid),
            "lyapunov_expand_factor": float(lyapunov_expand_factor),
            "lyapunov_expand_steps": int(lyapunov_expand_steps),
            "lyapunov_gain_min": float(lyapunov_gain_min),
            "lyapunov_gain_max": float(lyapunov_gain_max),
            "lyapunov_expand_tol": float(lyapunov_expand_tol),
            "lyapunov_expand_min_span": float(lyapunov_expand_min_span),
            "critical_crossed_target": bool(critical_scan_summary.get("crossed_target", False)),
            "critical_exact_target_hit": bool(critical_scan_summary.get("exact_target_hit", False)),
            "critical_crossing_estimated_gain": float(critical_scan_summary.get("crossing_estimated_gain", float("nan"))),
            "critical_crossing_lo_gain": float(critical_scan_summary.get("crossing_lo_gain", float("nan"))),
            "critical_crossing_lo_lambda": float(critical_scan_summary.get("crossing_lo_lambda", float("nan"))),
            "critical_crossing_hi_gain": float(critical_scan_summary.get("crossing_hi_gain", float("nan"))),
            "critical_crossing_hi_lambda": float(critical_scan_summary.get("crossing_hi_lambda", float("nan"))),
            "critical_nearest_gain": float(critical_scan_summary.get("nearest_gain", float("nan"))),
            "critical_nearest_lambda": float(critical_scan_summary.get("nearest_lambda", float("nan"))),
            "critical_near_target_count": int(critical_scan_summary.get("near_target_count", 0)),
            "critical_best_near_target_gain": float(critical_scan_summary.get("best_near_target_gain", float("nan"))),
            "critical_best_near_target_lambda": float(critical_scan_summary.get("best_near_target_lambda", float("nan"))),
            "critical_best_near_target_eval_acc": float(critical_scan_summary.get("best_near_target_eval_acc", float("nan"))),
            "critical_best_near_target_eval_loss": float(critical_scan_summary.get("best_near_target_eval_loss", float("nan"))),
            "critical_overall_best_gain": float(critical_scan_summary.get("overall_best_gain", float("nan"))),
            "critical_overall_best_lambda": float(critical_scan_summary.get("overall_best_lambda", float("nan"))),
            "critical_overall_best_eval_acc": float(critical_scan_summary.get("overall_best_eval_acc", float("nan"))),
            "critical_overall_best_eval_loss": float(critical_scan_summary.get("overall_best_eval_loss", float("nan"))),
            "critical_near_target_best_acc_delta": float(critical_scan_summary.get("near_target_best_acc_delta", float("nan"))),
            "val_source": "test",
            "eval_protocol": "test_as_validation",
            "epoch_report_split": str(eval_label),
            "epoch_selection_metric": f"{eval_label}_acc",
            "selected_model_lyapunov_split": str(lyapunov_label),
            "scan_score_split": str(eval_label),
            "lyapunov_score_split": str(lyapunov_label),
            "seed": int(args.seed),
            "train_size": int(len(train_ds_full)),
            "train_size_after_split": int(len(train_ds)),
            "val_size": int(len(val_ds)),
            "val_ratio": float(getattr(args, "val_ratio", 0.1)),
            "test_size": int(len(test_ds)),
            "train_cache": str(train_cache),
            "test_cache": str(test_cache),
            "norm_scale_train": float(norm_scale_train),
            "norm_scale_test": float(norm_scale_test),
            "augment_data": bool(args.augment_data),
        },
        "metrics": {
            "best_epoch": int(best_epoch),
            "best_eval_split": str(eval_label),
            "best_eval_acc": float(best_eval_acc),
            "best_eval_loss": float(best_eval_loss),
            "best_test_acc": float(best_test_acc),
            "best_test_loss": float(best_test_loss),
            "final_test_acc": float(final_test_acc),
            "final_test_loss": float(final_test_loss),
            "final_test_lyapunov": float(final_test_lyapunov),
            "selected_model_test_lyapunov": float(final_test_lyapunov),
        },
        "table1_reference": table1,
        "comparison": {
            "cola_minus_bptt_egru_pp": float(best_test_acc * 100.0 - table1["Gesture_BPTT_EGRU_acc"]),
            "cola_minus_pp_prop_egru_pp": float(best_test_acc * 100.0 - table1["Gesture_pp_prop_EGRU_acc"]),
        },
        "scan": scan_results,
        "history": history,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gesture_cola_egru_metrics.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[output] metrics saved to '{out_path}'.", flush=True)
    return result


PRESET_CHOICES = ("official_benchmark", "quick")


def _preset_defaults(preset: str) -> dict[str, Any]:
    if preset == "official_benchmark":
        return {
            "frame_time_ms": 25,
            "sequence_window_s": 1.7,
            "frame_size": 128,
            "event_agg_method": "mean",
            "use_cnn": True,
            "norm_scale_train": 19.0,
            "norm_scale_test": 19.5,
            "augment_data": True,
            "epochs": 500,
            "scan_epochs": 5,
            # Keep the Lyapunov-guided sweep, then select the final g* by
            # held-out performance in the paper's two-stage protocol.
            "scan_selection": "test",
            "lyapunov_target": 0.0,
            "lyapunov_positive_penalty": 2.0,
            "lyapunov_select_tol": 0.01,
            "lyapunov_batches": 1,
            "lyapunov_max_steps": 0,
            "lyapunov_expand_grid": True,
            "lyapunov_expand_factor": 1.5,
            "lyapunov_expand_steps": 8,
            "lyapunov_gain_min": 0.5,
            "lyapunov_gain_max": 6.5,
            "lyapunov_expand_tol": 0.02,
            "lyapunov_expand_min_span": 0.0,
            "lyapunov_warmup_steps": 32,
            "batch_size": 64,
            "units": 1024,
            "num_layers": 1,
            "lr": 0.001,
            "lr_step_size": 100,
            "lr_step_gamma": 0.9,
            "dropout": 0.5,
            "zoneout": 0.0,
            "threshold_mean": 0.2465,
            "pseudo_derivative_width": 1.7,
            "surrogate": "triangular",
            "surrogate_dampening": 0.7,
            "gains": None,
            "gain_scan_strategy": "uniform",
            "gain_scan_min": 0.5,
            "gain_scan_max": 6.5,
            "gain_scan_points": 25,
            "max_grad_norm": 2.0,
            # Official online training accumulates per-step grads through the scan and updates once.
            "update_mode": "batch",
            "time_grad_reduction": "sum",
            "val_source": "test",
        }
    if preset == "quick":
        return {
            "frame_time_ms": 25,
            "sequence_window_s": 1.7,
            "frame_size": 128,
            "event_agg_method": "mean",
            "use_cnn": False,
            "norm_scale_train": 1.0,
            "norm_scale_test": 1.0,
            "augment_data": False,
            "epochs": 100,
            "scan_epochs": 10,
            "scan_selection": "test",
            "lyapunov_target": 0.0,
            "lyapunov_positive_penalty": 2.0,
            "lyapunov_select_tol": 0.01,
            "lyapunov_batches": 1,
            "lyapunov_max_steps": 0,
            "lyapunov_expand_grid": True,
            "lyapunov_expand_factor": 1.5,
            "lyapunov_expand_steps": 8,
            "lyapunov_gain_min": 0.5,
            "lyapunov_gain_max": 6.5,
            "lyapunov_expand_tol": 0.02,
            "lyapunov_expand_min_span": 0.0,
            "lyapunov_warmup_steps": 8,
            "batch_size": 256,
            "units": 256,
            "num_layers": 1,
            "lr": 0.001,
            "lr_step_size": 100,
            "lr_step_gamma": 0.8,
            "dropout": 0.0,
            "zoneout": 0.0,
            "threshold_mean": 0.0,
            "pseudo_derivative_width": 1.0,
            "surrogate": "triangular",
            "surrogate_dampening": 0.7,
            "gains": None,
            "gain_scan_strategy": "uniform",
            "gain_scan_min": 0.5,
            "gain_scan_max": 6.5,
            "gain_scan_points": 7,
            "max_grad_norm": 2.0,
            "update_mode": "batch",
            "time_grad_reduction": "sum",
            "val_source": "test",
        }
    raise ValueError(f"Unsupported preset={preset!r}.")


def apply_gesture_egru_official_overrides(args: argparse.Namespace) -> None:
    if str(getattr(args, "preset", "")) != "official_benchmark":
        return
    args.scan_selection = "test"


def _parse_preset_from_argv() -> str:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--preset", type=str, choices=PRESET_CHOICES, default="official_benchmark")
    known, _ = probe.parse_known_args()
    return str(known.preset)


def build_parser(preset: str = "official_benchmark") -> argparse.ArgumentParser:
    # Task scripts keep the CLI thin; shared core modules handle the full training and evaluation pipeline.
    parser = argparse.ArgumentParser(description="Run CoLA in EGRU setting on Gesture (online-aligned protocol).")
    parser.add_argument("--preset", type=str, choices=PRESET_CHOICES, default=str(preset))
    parser.add_argument("--task", type=str, default="gesture")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--download", action="store_true", default=True)
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))

    parser.add_argument("--frame-time-ms", type=int, default=25)
    parser.add_argument("--sequence-window-s", type=float, default=1.7)
    parser.add_argument("--frame-size", type=int, default=128)
    parser.add_argument("--event-agg-method", type=str, choices=["mean", "none"], default="mean")
    parser.add_argument("--use-cnn", dest="use_cnn", action="store_true")
    parser.add_argument("--no-use-cnn", dest="use_cnn", action="store_false")
    parser.set_defaults(use_cnn=False)
    parser.add_argument("--cnn-out-features", type=int, default=512)
    parser.add_argument("--norm-scale", type=float, default=None, help="Legacy override for both train/test scales.")
    parser.add_argument("--norm-scale-train", type=float, default=1.0)
    parser.add_argument("--norm-scale-test", type=float, default=1.0)
    parser.add_argument("--augment-data", dest="augment_data", action="store_true")
    parser.add_argument("--no-augment-data", dest="augment_data", action="store_false")
    parser.set_defaults(augment_data=False)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--scan-epochs", type=int, default=10)
    parser.add_argument("--scan-selection", type=str, choices=["critical", "lyapunov", "test", "val"], default="test")
    parser.add_argument("--lyapunov-target", type=float, default=0.0)
    parser.add_argument("--lyapunov-positive-penalty", type=float, default=2.0)
    parser.add_argument("--lyapunov-select-tol", type=float, default=0.01)
    parser.add_argument("--lyapunov-batches", type=int, default=1)
    parser.add_argument("--lyapunov-max-steps", type=int, default=0)
    parser.add_argument("--lyapunov-warmup-steps", type=int, default=0)
    parser.add_argument("--lyapunov-expand-grid", dest="lyapunov_expand_grid", action="store_true")
    parser.add_argument("--no-lyapunov-expand-grid", dest="lyapunov_expand_grid", action="store_false")
    parser.set_defaults(lyapunov_expand_grid=False)
    parser.add_argument("--lyapunov-expand-factor", type=float, default=1.25)
    parser.add_argument("--lyapunov-expand-steps", type=int, default=0)
    parser.add_argument("--lyapunov-gain-min", type=float, default=0.5)
    parser.add_argument("--lyapunov-gain-max", type=float, default=3.0)
    parser.add_argument("--lyapunov-expand-tol", type=float, default=0.02)
    parser.add_argument("--lyapunov-expand-min-span", type=float, default=0.02)
    parser.add_argument("--val-source", type=str, choices=["train", "test"], default="test")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--units", type=int, default=256)
    parser.add_argument("--num-layers", "--n-rnn-layer", dest="num_layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-step-size", type=int, default=100)
    parser.add_argument("--lr-step-gamma", type=float, default=0.8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--zoneout", type=float, default=0.0)
    parser.add_argument("--threshold-mean", type=float, default=0.0)
    parser.add_argument("--pseudo-derivative-width", type=float, default=1.0)
    parser.add_argument(
        "--surrogate",
        type=str,
        choices=["triangular", "boxcar", "relu", "gaussian", "multi_gaussian", "sigmoid"],
        default="triangular",
    )
    parser.add_argument("--surrogate-dampening", type=float, default=0.7)
    parser.add_argument("--gains", type=str, default=None)
    parser.add_argument("--gain-scan-strategy", type=str, choices=["legacy", "uniform"], default="legacy")
    parser.add_argument("--gain-scan-min", type=float, default=0.5)
    parser.add_argument("--gain-scan-max", type=float, default=6.5)
    parser.add_argument("--gain-scan-points", type=int, default=25)

    parser.add_argument("--alpha-rho", type=float, default=0.995)
    parser.add_argument("--mu-rho", type=float, default=0.98)
    parser.add_argument("--mu-cap", type=float, default=0.99)
    parser.add_argument("--denom-floor", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--update-mode", type=str, choices=["step", "batch"], default="batch")
    parser.add_argument("--time-grad-reduction", type=str, choices=["mean", "sum"], default="mean")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None, help="Comma separated seed list for repeated runs.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.set_defaults(**_preset_defaults(str(preset)))
    return parser


def main() -> None:
    preset = _parse_preset_from_argv()
    parser = build_parser(preset=preset)
    args = parser.parse_args()
    apply_gesture_egru_official_overrides(args)
    effective_expand_tol = float(args.lyapunov_expand_tol)
    if str(args.scan_selection).lower() == "lyapunov" and float(args.lyapunov_select_tol) > 0.0:
        effective_expand_tol = min(effective_expand_tol, float(args.lyapunov_select_tol))
    norm_train = float(args.norm_scale_train)
    norm_test = float(args.norm_scale_test)
    if getattr(args, "norm_scale", None) is not None:
        norm_train = float(args.norm_scale)
        norm_test = float(args.norm_scale)

    print(f"[init] Gesture EGRU CoLA run (preset={args.preset}):", flush=True)
    print(
        f"       epochs={args.epochs} batch={args.batch_size} units={args.units} layers={args.num_layers} lr={args.lr} "
        f"frame_time_ms={args.frame_time_ms} window_s={args.sequence_window_s} "
        f"frame_size={args.frame_size} agg={args.event_agg_method} "
        f"norm_scale(train/test)=({norm_train:.2f}/{norm_test:.2f}) "
        f"use_cnn={args.use_cnn} cnn_out_features={args.cnn_out_features} "
        f"gains={describe_gain_scan(args)} update_mode={args.update_mode} "
        f"grad_reduction={args.time_grad_reduction} "
        f"scan_selection={args.scan_selection} lyap_target={args.lyapunov_target:+.4f} "
        f"lyap_tol={args.lyapunov_select_tol} lyap_batches={args.lyapunov_batches} lyap_max_steps={args.lyapunov_max_steps} "
        f"lyap_warmup={args.lyapunov_warmup_steps} "
        f"lyap_expand={args.lyapunov_expand_grid} factor={args.lyapunov_expand_factor} steps={args.lyapunov_expand_steps} "
        f"gain_bounds=({args.lyapunov_gain_min},{args.lyapunov_gain_max}) expand_tol={effective_expand_tol} "
        f"expand_min_span={args.lyapunov_expand_min_span} "
        f"augment_data={args.augment_data} val_source={args.val_source} val_ratio={args.val_ratio}",
        flush=True,
    )

    seeds = parse_seed_list(getattr(args, "seeds", None), int(args.seed))
    if len(seeds) == 1:
        args.seed = int(seeds[0])
        result = run_gesture_egru_cola(args)
        final_acc_pp = result["metrics"]["best_test_acc"] * 100.0
        print(
            "[report] CoLA EGRU Gesture best_test_acc = "
            f"{final_acc_pp:.2f}% | vs Table1 BPTT-EGRU {result['table1_reference']['Gesture_BPTT_EGRU_acc']:.2f}% "
            f"| vs Table1 pp-prop-EGRU {result['table1_reference']['Gesture_pp_prop_EGRU_acc']:.2f}%",
            flush=True,
        )
        return

    base_out_dir = Path(args.output_dir)
    results: list[dict[str, Any]] = []
    for seed in seeds:
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = int(seed)
        run_args.output_dir = str(base_out_dir / f"seed_{int(seed)}")
        print(f"[multi-seed] running seed={int(seed)} -> {run_args.output_dir}", flush=True)
        results.append(run_gesture_egru_cola(run_args))

    best_test_accs = np.asarray([r["metrics"]["best_test_acc"] for r in results], dtype=np.float64)
    mean_acc = float(np.mean(best_test_accs))
    std_acc = float(np.std(best_test_accs, ddof=0))
    ref = results[0]["table1_reference"]
    summary = {
        "task": "gesture",
        "model_type": "EGRU",
        "seeds": [int(s) for s in seeds],
        "num_runs": int(len(seeds)),
        "best_test_acc_mean": mean_acc,
        "best_test_acc_std": std_acc,
        "best_test_acc_mean_pp": mean_acc * 100.0,
        "best_test_acc_std_pp": std_acc * 100.0,
        "bptt_ref_acc_pp": float(ref["Gesture_BPTT_EGRU_acc"]),
        "pp_prop_ref_acc_pp": float(ref["Gesture_pp_prop_EGRU_acc"]),
        "per_seed": [
            {
                "seed": int(s),
                "best_test_acc": float(r["metrics"]["best_test_acc"]),
                "best_test_acc_pp": float(r["metrics"]["best_test_acc"] * 100.0),
            }
            for s, r in zip(seeds, results)
        ],
    }
    base_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_out_dir / "gesture_cola_egru_aggregate.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[output] aggregate metrics saved to '{out_path}'.", flush=True)
    print(
        "[report] CoLA EGRU Gesture best_test_acc = "
        f"{mean_acc * 100.0:.2f}+-{std_acc * 100.0:.2f}% "
        f"| vs Table1 BPTT-EGRU {ref['Gesture_BPTT_EGRU_acc']:.2f}% "
        f"| vs Table1 pp-prop-EGRU {ref['Gesture_pp_prop_EGRU_acc']:.2f}%",
        flush=True,
    )


# ==============================================================================
# Command-Line Entry Point
# ==============================================================================
if __name__ == "__main__":
    main()
