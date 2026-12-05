"""Environment metadata and result summaries shared by comparison runners."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


_METRIC_FIELDS = (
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
)
_SUMMARY_FIELDS = ("task", "metric_label", "method", *_METRIC_FIELDS, "history_len")


def _find_git_root(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def collect_environment_info(project_root: str | Path) -> dict[str, Any]:
    """Record Python, PyTorch and Git metadata for a comparison run."""
    git_commit = None
    git_dirty = None
    git_root = _find_git_root(Path(project_root).resolve())
    if git_root is not None:
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(git_root),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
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


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(value)


def save_results_summary(
    task_label: str,
    metric_label: str,
    results: dict[str, dict[str, Any]],
    plot_dir: Path | None,
    plot_tag: str,
    *,
    project_root: str | Path,
    run_config: dict[str, Any] | None = None,
    env_info: dict[str, Any] | None = None,
) -> None:
    """Write the run summary in CSV and JSON beside the plots."""
    if not plot_dir:
        return

    run_config = run_config or {}
    env_info = env_info or collect_environment_info(project_root)

    rows: list[dict[str, Any]] = []
    for name, data in results.items():
        row = {"task": task_label, "metric_label": metric_label, "method": name}
        row.update((f"cfg_{key}", _csv_value(value)) for key, value in run_config.items())
        row.update((f"env_{key}", _csv_value(value)) for key, value in env_info.items())
        row.update((field, data.get(field)) for field in _METRIC_FIELDS)
        row["history_len"] = len(data.get("history", []))

        hparams = data.get("hparams")
        if isinstance(hparams, dict):
            row.update((f"hp_{key}", _csv_value(value)) for key, value in hparams.items())
        rows.append(row)

    csv_path = plot_dir / f"{plot_tag}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            all_keys = set().union(*(row.keys() for row in rows))
            fieldnames = [*_SUMMARY_FIELDS, *sorted(all_keys.difference(_SUMMARY_FIELDS))]
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    payload = {
        "schema_version": 2,
        "task": task_label,
        "metric_label": metric_label,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_config": run_config,
        "environment": env_info,
        "results": results,
    }
    json_path = plot_dir / f"{plot_tag}_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
