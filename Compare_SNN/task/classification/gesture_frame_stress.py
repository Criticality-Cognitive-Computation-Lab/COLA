"""Dataset helpers for the DVS-Gesture frame-length stress runner.

The paper-family runner keeps the model/training code in
`gesture_frame_stress_paper_family.py`. This module supplies the shared data
preprocessing helpers that runner expects: normalized option parsing, event to
fixed-frame conversion, and a small on-disk tensor cache.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
PAPER_GESTURE_SEQUENCE_WINDOW_US = 1_700_000
STRESS_CACHE_VERSION = 1


def _parse_str_list(value: Any, *, cast: Callable[[str], Any] = str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        tokens = [str(item).strip() for item in value]
    else:
        tokens = [item.strip() for item in str(value).split(",")]
    return [cast(item) for item in tokens if item]


def _normalize_event_agg_method(value: Any) -> str:
    token = str(value).strip().lower()
    aliases = {"": "none", "none": "none", "count": "none", "counts": "none", "mean": "mean", "avg": "mean"}
    if token not in aliases:
        raise ValueError("event_agg_method must be one of: none, mean")
    return aliases[token]


def _normalize_spatial_pool(value: Any) -> str:
    token = str(value).strip().lower()
    aliases = {"avg": "avg", "average": "avg", "mean": "avg", "max": "max"}
    if token not in aliases:
        raise ValueError("spatial_pool must be one of: avg, max")
    return aliases[token]


def _normalize_frame_binning_mode(value: Any) -> str:
    token = str(value).strip().lower()
    aliases = {
        "fixed_count": "fixed_count",
        "count": "fixed_count",
        "event_count": "fixed_count",
        "fixed_duration": "fixed_duration",
        "duration": "fixed_duration",
        "time": "fixed_duration",
    }
    if token not in aliases:
        raise ValueError("frame_binning_mode must be one of: fixed_count, fixed_duration")
    return aliases[token]


class GestureFrameStressDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, frames: torch.Tensor, labels: torch.Tensor) -> None:
        if frames.ndim != 3:
            raise ValueError(f"frames must have shape [N, T, D], got {tuple(frames.shape)}")
        if labels.ndim != 1 or labels.shape[0] != frames.shape[0]:
            raise ValueError("labels must have shape [N] and match frames")
        self.frames = frames.float().contiguous()
        self.labels = labels.long().contiguous()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.frames[index], self.labels[index]


def _event_field(events: Any, name: str, default: float = 0.0) -> np.ndarray:
    if hasattr(events, "dtype") and events.dtype.names and name in events.dtype.names:
        return np.asarray(events[name])
    if isinstance(events, dict) and name in events:
        return np.asarray(events[name])
    if name == "p":
        return np.zeros(len(events), dtype=np.int64) + int(default)
    raise ValueError(f"Event stream does not contain required field {name!r}.")


def _bin_edges(num_events: int, times: np.ndarray, *, data_length: int, mode: str, sequence_window_us: int) -> list[np.ndarray]:
    if num_events == 0:
        return [np.asarray([], dtype=np.int64) for _ in range(data_length)]
    if mode == "fixed_count":
        return [chunk.astype(np.int64, copy=False) for chunk in np.array_split(np.arange(num_events), data_length)]

    t0 = float(times[0])
    t1 = min(float(times[-1]), t0 + float(sequence_window_us))
    if not np.isfinite(t1) or t1 <= t0:
        t1 = float(times[-1]) if float(times[-1]) > t0 else t0 + 1.0
    boundaries = np.linspace(t0, t1, data_length + 1)
    bins: list[np.ndarray] = []
    for idx in range(data_length):
        left = boundaries[idx]
        right = boundaries[idx + 1]
        if idx == data_length - 1:
            mask = (times >= left) & (times <= right)
        else:
            mask = (times >= left) & (times < right)
        bins.append(np.nonzero(mask)[0].astype(np.int64, copy=False))
    return bins


def _events_to_tensor(
    events: Any,
    *,
    data_length: int,
    frame_size: int,
    event_agg_method: str,
    spatial_pool: str,
    frame_binning_mode: str,
    sequence_window_us: int,
    norm_scale: float,
) -> torch.Tensor:
    data_length = int(data_length)
    frame_size = int(frame_size)
    if data_length <= 0 or frame_size <= 0:
        raise ValueError("data_length and frame_size must be positive")

    x_raw = _event_field(events, "x").astype(np.float32, copy=False)
    y_raw = _event_field(events, "y").astype(np.float32, copy=False)
    t_raw = _event_field(events, "t").astype(np.float64, copy=False)
    p_raw = _event_field(events, "p", default=0).astype(np.int64, copy=False)

    num_events = int(min(len(x_raw), len(y_raw), len(t_raw), len(p_raw)))
    frames = np.zeros((data_length, 2, frame_size, frame_size), dtype=np.float32)
    if num_events == 0:
        return torch.from_numpy(frames.reshape(data_length, -1))

    x_raw = x_raw[:num_events]
    y_raw = y_raw[:num_events]
    t_raw = t_raw[:num_events]
    p_raw = p_raw[:num_events]

    order = np.argsort(t_raw, kind="stable")
    x_raw = x_raw[order]
    y_raw = y_raw[order]
    t_raw = t_raw[order]
    p_raw = p_raw[order]

    max_x = max(float(np.max(x_raw)), 1.0)
    max_y = max(float(np.max(y_raw)), 1.0)
    x = np.clip(np.floor(x_raw * frame_size / (max_x + 1.0)), 0, frame_size - 1).astype(np.int64)
    y = np.clip(np.floor(y_raw * frame_size / (max_y + 1.0)), 0, frame_size - 1).astype(np.int64)
    p = np.clip(p_raw, 0, 1).astype(np.int64)

    bins = _bin_edges(num_events, t_raw, data_length=data_length, mode=frame_binning_mode, sequence_window_us=sequence_window_us)
    for frame_idx, indices in enumerate(bins):
        if indices.size == 0:
            continue
        frame = frames[frame_idx]
        if spatial_pool == "max":
            frame[p[indices], y[indices], x[indices]] = 1.0
        else:
            np.add.at(frame, (p[indices], y[indices], x[indices]), 1.0)
        if event_agg_method == "mean":
            frame /= float(max(1, indices.size))

    if float(norm_scale) != 1.0:
        frames *= float(norm_scale)
    return torch.from_numpy(frames.reshape(data_length, -1))


def _cache_path(
    data_root: Path,
    *,
    train: bool,
    data_length: int,
    frame_size: int,
    event_agg_method: str,
    spatial_pool: str,
    frame_binning_mode: str,
    sequence_window_us: int,
    norm_scale: float,
) -> Path:
    config = {
        "version": STRESS_CACHE_VERSION,
        "split": "train" if train else "test",
        "data_length": int(data_length),
        "frame_size": int(frame_size),
        "event_agg_method": str(event_agg_method),
        "spatial_pool": str(spatial_pool),
        "frame_binning_mode": str(frame_binning_mode),
        "sequence_window_us": int(sequence_window_us),
        "norm_scale": float(norm_scale),
    }
    digest = hashlib.sha1(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return data_root / "gesture_frame_stress_cache" / f"{config['split']}_{digest}.pt"


def _load_or_build_split(
    *,
    data_root: Path,
    train: bool,
    data_length: int,
    frame_size: int,
    event_agg_method: str,
    spatial_pool: str,
    frame_binning_mode: str,
    sequence_window_us: int,
    norm_scale: float,
) -> tuple[GestureFrameStressDataset, Path]:
    data_root = Path(data_root)
    cache_path = _cache_path(
        data_root,
        train=train,
        data_length=data_length,
        frame_size=frame_size,
        event_agg_method=event_agg_method,
        spatial_pool=spatial_pool,
        frame_binning_mode=frame_binning_mode,
        sequence_window_us=sequence_window_us,
        norm_scale=norm_scale,
    )
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        if int(payload.get("version", -1)) == STRESS_CACHE_VERSION:
            return GestureFrameStressDataset(payload["frames"], payload["labels"]), cache_path

    try:
        import tonic.datasets as tonic_datasets  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError("DVS-Gesture stress data requires the optional 'tonic' package.") from exc

    raw_dataset = tonic_datasets.DVSGesture(save_to=str(data_root), train=bool(train))
    frames: list[torch.Tensor] = []
    labels: list[int] = []
    for events, label in raw_dataset:
        frames.append(
            _events_to_tensor(
                events,
                data_length=data_length,
                frame_size=frame_size,
                event_agg_method=event_agg_method,
                spatial_pool=spatial_pool,
                frame_binning_mode=frame_binning_mode,
                sequence_window_us=sequence_window_us,
                norm_scale=norm_scale,
            )
        )
        labels.append(int(label))

    if not frames:
        raise RuntimeError(f"No DVS-Gesture samples were loaded from {data_root}.")

    frame_tensor = torch.stack(frames, dim=0)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": STRESS_CACHE_VERSION, "frames": frame_tensor, "labels": label_tensor}, cache_path)
    return GestureFrameStressDataset(frame_tensor, label_tensor), cache_path


def _build_datasets(
    *,
    data_root: Path,
    data_length: int,
    frame_size: int,
    event_agg_method: str,
    spatial_pool: str,
    frame_binning_mode: str,
    sequence_window_us: int,
    norm_scale_train: float = 1.0,
    norm_scale_test: float = 1.0,
) -> tuple[GestureFrameStressDataset, GestureFrameStressDataset, Path, Path]:
    event_agg_method = _normalize_event_agg_method(event_agg_method)
    spatial_pool = _normalize_spatial_pool(spatial_pool)
    frame_binning_mode = _normalize_frame_binning_mode(frame_binning_mode)
    train_ds, train_cache = _load_or_build_split(
        data_root=Path(data_root),
        train=True,
        data_length=int(data_length),
        frame_size=int(frame_size),
        event_agg_method=event_agg_method,
        spatial_pool=spatial_pool,
        frame_binning_mode=frame_binning_mode,
        sequence_window_us=int(sequence_window_us),
        norm_scale=float(norm_scale_train),
    )
    test_ds, test_cache = _load_or_build_split(
        data_root=Path(data_root),
        train=False,
        data_length=int(data_length),
        frame_size=int(frame_size),
        event_agg_method=event_agg_method,
        spatial_pool=spatial_pool,
        frame_binning_mode=frame_binning_mode,
        sequence_window_us=int(sequence_window_us),
        norm_scale=float(norm_scale_test),
    )
    return train_ds, test_ds, train_cache, test_cache
