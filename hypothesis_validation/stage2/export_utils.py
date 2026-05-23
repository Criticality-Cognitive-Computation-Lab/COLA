"""Unified Next_4 experiment export helpers.

This module defines a canonical on-disk layout for the B-F experiment blocks:

- one root directory per (experiment, variant, task, seed)
- one method subdirectory per trained model
- line-delimited epoch summaries for append-only tracking
- torch checkpoints with enough state to resume or replay diagnostics

The goal is to keep the training codepath and all later diagnostics on the same
artifact schema instead of creating ad-hoc JSON outputs per experiment.
"""

# [Module Guide]
# - Imports And Dependencies: line 32
# - Runtime Setup And Shared Configuration: line 48
# - Functions And Task Logic: line 55
# - Classes And Data Containers: line 279
# - Function `next4_export_requested`: line 92
# - Function `parse_checkpoint_fractions`: line 97
# - Function `checkpoint_epoch_schedule`: line 120
# - Function `snapshot_model_checkpoint`: line 148
# - Function `restore_model_checkpoint`: line 205
# - Class `Next4MethodPaths`: line 281
# - Class `Next4ExportContext`: line 291
# - Function `build_next4_export_context`: line 393
# - Function `build_epoch_summary_record`: line 484
# [End Module Guide]


# ==============================================================================
# Imports And Dependencies
# ==============================================================================
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ==============================================================================
# Runtime Setup And Shared Configuration
# ==============================================================================
NEXT4_SCHEMA_VERSION = 1
DEFAULT_CHECKPOINT_FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


# ==============================================================================
# Functions And Task Logic
# ==============================================================================
def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _slugify(text: str) -> str:
    chars: list[str] = []
    for ch in str(text).strip().lower():
        if ch.isalnum():
            chars.append(ch)
        else:
            chars.append("_")
    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "item"


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return str(value)


def next4_export_requested(args: Any) -> bool:
    root = getattr(args, "next4_root", None)
    return root is not None and str(root).strip() != ""


def parse_checkpoint_fractions(spec: str | None) -> list[float]:
    if spec is None or not str(spec).strip():
        return list(DEFAULT_CHECKPOINT_FRACTIONS)
    values: list[float] = []
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value > 1.0:
            value = value / 100.0
        value = min(max(value, 0.0), 1.0)
        values.append(value)
    if not values:
        values = list(DEFAULT_CHECKPOINT_FRACTIONS)
    unique = sorted(set(round(v, 6) for v in values))
    if 0.0 not in unique:
        unique.insert(0, 0.0)
    if 1.0 not in unique:
        unique.append(1.0)
    return [float(v) for v in unique]


def checkpoint_epoch_schedule(total_epochs: int, fractions: list[float]) -> dict[int, list[float]]:
    total_epochs = max(int(total_epochs), 1)
    schedule: dict[int, list[float]] = {}
    for fraction in fractions:
        if fraction <= 0.0:
            epoch = 0
        elif fraction >= 1.0:
            epoch = total_epochs
        else:
            epoch = int(round(fraction * total_epochs))
            epoch = min(max(epoch, 1), total_epochs)
        schedule.setdefault(epoch, []).append(float(fraction))
    return schedule


def _tensor_snapshot(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value).detach().cpu().clone()
    try:
        return torch.as_tensor(value).detach().cpu().clone()
    except Exception:
        return None


def snapshot_model_checkpoint(model: Any) -> dict[str, Any]:
    params: dict[str, torch.Tensor] = {}
    for name in ("W_hh", "W_xh", "b_h", "W_hy", "b_y"):
        if not hasattr(model, name):
            continue
        tensor = _tensor_snapshot(getattr(model, name))
        if tensor is not None:
            params[name] = tensor

    extra_state: dict[str, torch.Tensor] = {}
    for name in (
        "alpha_num",
        "alpha_den",
        "alpha_hat",
        "S_A2",
        "S_AB",
        "lambda_vals",
        "hidden_alpha_num",
        "hidden_alpha_den",
        "hidden_alpha_hat",
        "hidden_S_A2",
        "hidden_S_AB",
        "hidden_lambda_vals",
        "cell_alpha_num",
        "cell_alpha_den",
        "cell_alpha_hat",
        "cell_S_A2",
        "cell_S_AB",
        "cell_lambda_vals",
        "fptt_Q_prev",
        "fptt_Q_sum",
        "fptt_Q_count",
    ):
        if not hasattr(model, name):
            continue
        tensor = _tensor_snapshot(getattr(model, name))
        if tensor is not None:
            extra_state[name] = tensor

    optimizer_state = None
    if hasattr(model, "optimizer"):
        optimizer = getattr(model, "optimizer")
        if hasattr(optimizer, "state_dict"):
            try:
                optimizer_state = optimizer.state_dict()
            except Exception:
                optimizer_state = None

    return {
        "schema_version": NEXT4_SCHEMA_VERSION,
        "model_class": model.__class__.__name__,
        "params": params,
        "extra_state": extra_state,
        "optimizer_state": optimizer_state,
    }


def restore_model_checkpoint(model: Any, payload: dict[str, Any]) -> None:
    params = payload.get("params") or {}
    for name, tensor in params.items():
        if not hasattr(model, name):
            continue
        current = getattr(model, name)
        restored = tensor.to(device=current.device, dtype=current.dtype) if torch.is_tensor(current) else tensor.cpu().numpy()
        if torch.is_tensor(current):
            with torch.no_grad():
                current.copy_(restored)
        else:
            setattr(model, name, restored.copy())

    if hasattr(model, "reset_learning_state"):
        model.reset_learning_state()
    elif hasattr(model, "reset_state_buffers"):
        model.reset_state_buffers()

    extra_state = payload.get("extra_state") or {}
    for name, tensor in extra_state.items():
        if not hasattr(model, name):
            continue
        current = getattr(model, name)
        if torch.is_tensor(current):
            with torch.no_grad():
                current.copy_(tensor.to(device=current.device, dtype=current.dtype))
        else:
            setattr(model, name, tensor.cpu().numpy().copy())

    hidden_size = int(getattr(model, "hidden_size", 0) or 0)
    gate_state_names = (
        ("alpha_num", "hidden_alpha_num", "cell_alpha_num"),
        ("alpha_den", "hidden_alpha_den", "cell_alpha_den"),
        ("alpha_hat", "hidden_alpha_hat", "cell_alpha_hat"),
        ("S_A2", "hidden_S_A2", "cell_S_A2"),
        ("S_AB", "hidden_S_AB", "cell_S_AB"),
        ("lambda_vals", "hidden_lambda_vals", "cell_lambda_vals"),
    )
    for gate_name, hidden_name, cell_name in gate_state_names:
        if gate_name not in extra_state:
            continue
        if hidden_name in extra_state and cell_name in extra_state:
            continue
        if not all(hasattr(model, name) for name in (gate_name, hidden_name, cell_name)):
            continue
        gate_tensor = getattr(model, gate_name)
        if not torch.is_tensor(gate_tensor):
            continue
        if hidden_size <= 0 or int(gate_tensor.shape[0]) < 4 * hidden_size:
            continue
        gate_tensor = gate_tensor.detach()
        cell_view = gate_tensor[:hidden_size]
        hidden_view = gate_tensor[2 * hidden_size : 3 * hidden_size]
        with torch.no_grad():
            getattr(model, hidden_name).copy_(
                hidden_view.to(device=getattr(model, hidden_name).device, dtype=getattr(model, hidden_name).dtype)
            )
            getattr(model, cell_name).copy_(
                cell_view.to(device=getattr(model, cell_name).device, dtype=getattr(model, cell_name).dtype)
            )

    optimizer_state = payload.get("optimizer_state")
    if optimizer_state is not None and hasattr(model, "optimizer"):
        optimizer = getattr(model, "optimizer")
        if hasattr(optimizer, "load_state_dict"):
            try:
                optimizer.load_state_dict(optimizer_state)
            except Exception:
                pass


@dataclass

# ==============================================================================
# Classes And Data Containers
# ==============================================================================
class Next4MethodPaths:
    name: str
    slug: str
    root_dir: Path
    checkpoints_dir: Path
    epoch_summaries_path: Path
    final_summary_path: Path


@dataclass
class Next4ExportContext:
    root_dir: Path
    manifest_path: Path
    task_id: str
    task_name: str
    seed: int
    phase: str
    variant: str
    checkpoint_schedule: dict[int, list[float]]
    checkpoint_epochs_saved: dict[str, set[int]] = field(default_factory=dict)
    method_paths: dict[str, Next4MethodPaths] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)

    def write_manifest(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(_jsonable(self.manifest), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def update_manifest_artifact(self, key: str, value: Any) -> None:
        artifacts = self.manifest.setdefault("artifacts", {})
        artifacts[str(key)] = _jsonable(value)
        self.write_manifest()

    def maybe_save_checkpoint(
        self,
        method_name: str,
        model: Any,
        *,
        epoch: int,
        total_epochs: int,
        note: str,
        metric_snapshot: dict[str, Any] | None = None,
    ) -> list[Path]:
        paths = self.method_paths[method_name]
        epochs_saved = self.checkpoint_epochs_saved.setdefault(method_name, set())
        if int(epoch) not in self.checkpoint_schedule or int(epoch) in epochs_saved:
            return []
        out_paths: list[Path] = []
        for fraction in self.checkpoint_schedule[int(epoch)]:
            label = "epoch0" if float(fraction) == 0.0 else f"pct{int(round(float(fraction) * 100.0)):03d}"
            ckpt_path = paths.checkpoints_dir / f"{label}_epoch_{int(epoch):04d}.pt"
            payload = {
                "schema_version": NEXT4_SCHEMA_VERSION,
                "created_at": _timestamp(),
                "task_id": self.task_id,
                "task_name": self.task_name,
                "seed": int(self.seed),
                "phase": self.phase,
                "variant": self.variant,
                "method": method_name,
                "checkpoint_epoch": int(epoch),
                "checkpoint_fraction": float(epoch) / max(int(total_epochs), 1),
                "requested_fraction": float(fraction),
                "note": str(note),
                "metric_snapshot": _jsonable(metric_snapshot or {}),
                "model_state": snapshot_model_checkpoint(model),
            }
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, ckpt_path)
            out_paths.append(ckpt_path)

            method_manifest = self.manifest.setdefault("methods", {}).setdefault(method_name, {})
            checkpoint_list = method_manifest.setdefault("checkpoints", [])
            checkpoint_list.append(
                {
                    "path": str(ckpt_path),
                    "epoch": int(epoch),
                    "epoch_fraction": float(epoch) / max(int(total_epochs), 1),
                    "requested_fraction": float(fraction),
                    "note": str(note),
                }
            )
        epochs_saved.add(int(epoch))
        self.write_manifest()
        return out_paths

    def append_epoch_summary(self, method_name: str, record: dict[str, Any]) -> None:
        paths = self.method_paths[method_name]
        paths.epoch_summaries_path.parent.mkdir(parents=True, exist_ok=True)
        with paths.epoch_summaries_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(record), ensure_ascii=False))
            handle.write("\n")

        method_manifest = self.manifest.setdefault("methods", {}).setdefault(method_name, {})
        method_manifest["epoch_summaries_path"] = str(paths.epoch_summaries_path)
        method_manifest["latest_epoch"] = int(record.get("epoch", 0))
        self.write_manifest()

    def write_final_summary(self, method_name: str, summary: dict[str, Any]) -> None:
        paths = self.method_paths[method_name]
        paths.final_summary_path.write_text(
            json.dumps(_jsonable(summary), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        method_manifest = self.manifest.setdefault("methods", {}).setdefault(method_name, {})
        method_manifest["final_summary_path"] = str(paths.final_summary_path)
        method_manifest["final_metric"] = _jsonable(summary.get("metric"))
        self.write_manifest()


def build_next4_export_context(
    *,
    root: str | Path,
    experiment: str,
    variant: str,
    phase: str,
    task_id: str,
    task_name: str,
    seed: int,
    metric_label: str,
    run_config: dict[str, Any],
    methods: list[str],
    checkpoint_fraction_spec: str | None,
    notes: str | None = None,
) -> Next4ExportContext:
    root_path = Path(root).expanduser()
    experiment_slug = _slugify(experiment)
    variant_slug = _slugify(variant)
    task_slug = _slugify(task_id)
    bundle_root = root_path / experiment_slug / variant_slug / task_slug / f"seed_{int(seed)}"
    bundle_root.mkdir(parents=True, exist_ok=True)

    method_paths: dict[str, Next4MethodPaths] = {}
    for method in methods:
        method_slug = _slugify(method)
        method_root = bundle_root / "methods" / method_slug
        method_paths[method] = Next4MethodPaths(
            name=method,
            slug=method_slug,
            root_dir=method_root,
            checkpoints_dir=method_root / "checkpoints",
            epoch_summaries_path=method_root / "epoch_summaries.jsonl",
            final_summary_path=method_root / "final_summary.json",
        )
        method_root.mkdir(parents=True, exist_ok=True)
        method_paths[method].checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if method_paths[method].epoch_summaries_path.exists():
            method_paths[method].epoch_summaries_path.unlink()
        if method_paths[method].final_summary_path.exists():
            method_paths[method].final_summary_path.unlink()
        for stale_ckpt in method_paths[method].checkpoints_dir.glob("*.pt"):
            stale_ckpt.unlink()

    fractions = parse_checkpoint_fractions(checkpoint_fraction_spec)
    schedule = checkpoint_epoch_schedule(int(run_config.get("epochs", 0) or 1), fractions)

    manifest = {
        "schema_version": NEXT4_SCHEMA_VERSION,
        "created_at": _timestamp(),
        "experiment": str(experiment),
        "variant": str(variant),
        "phase": str(phase),
        "task_id": str(task_id),
        "task_name": str(task_name),
        "seed": int(seed),
        "metric_label": str(metric_label),
        "run_config": _jsonable(run_config),
        "checkpoint_fractions": fractions,
        "checkpoint_schedule": {str(epoch): vals for epoch, vals in schedule.items()},
        "notes": str(notes) if notes else None,
        "methods": {
            method: {
                "slug": method_paths[method].slug,
                "root_dir": str(method_paths[method].root_dir),
                "checkpoints_dir": str(method_paths[method].checkpoints_dir),
                "epoch_summaries_path": str(method_paths[method].epoch_summaries_path),
                "final_summary_path": str(method_paths[method].final_summary_path),
                "checkpoints": [],
            }
            for method in methods
        },
        "artifacts": {},
    }

    context = Next4ExportContext(
        root_dir=bundle_root,
        manifest_path=bundle_root / "training_manifest.json",
        task_id=str(task_id),
        task_name=str(task_name),
        seed=int(seed),
        phase=str(phase),
        variant=str(variant),
        checkpoint_schedule=schedule,
        checkpoint_epochs_saved={method: set() for method in methods},
        method_paths=method_paths,
        manifest=manifest,
    )
    context.write_manifest()
    return context


def build_epoch_summary_record(
    *,
    epoch: int,
    total_epochs: int,
    train_runtime_sec_cum: float,
    eval_runtime_sec_cum: float,
    val_metric: float | None,
    val_loss: float | None,
    best_epoch: int | None,
    best_val_metric: float | None,
    lambda_epoch: float | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "schema_version": NEXT4_SCHEMA_VERSION,
        "record_type": "epoch_summary",
        "created_at": _timestamp(),
        "epoch": int(epoch),
        "epochs_total": int(total_epochs),
        "epoch_fraction": float(epoch) / max(int(total_epochs), 1),
        "train_runtime_sec_cum": float(train_runtime_sec_cum),
        "eval_runtime_sec_cum": float(eval_runtime_sec_cum),
        "core_metrics": {
            "val_metric": None if val_metric is None or not math.isfinite(float(val_metric)) else float(val_metric),
            "val_loss": None if val_loss is None or not math.isfinite(float(val_loss)) else float(val_loss),
            "best_epoch_so_far": None if best_epoch is None else int(best_epoch),
            "best_val_metric_so_far": None
            if best_val_metric is None or not math.isfinite(float(best_val_metric))
            else float(best_val_metric),
        },
        "criticality": {
            "lambda_max": None if lambda_epoch is None or not math.isfinite(float(lambda_epoch)) else float(lambda_epoch),
        },
        "diagnostics": {},
        "artifacts": {},
    }
    if extra:
        for key, value in extra.items():
            record[str(key)] = _jsonable(value)
    return record
