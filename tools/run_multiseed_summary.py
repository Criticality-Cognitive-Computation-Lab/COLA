from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DATA_ROOT_ENV_KEYS = ("COLA_DATA_ROOT", "AUTODL_DATA_ROOT", "DATA_ROOT")
SEED_RESULT_KEYS = [
    "metric",
    "val_metric",
    "val_loss",
    "lyap_pre",
    "lyap_post",
    "best_epoch",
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
]
NUMERIC_KEYS = list(SEED_RESULT_KEYS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one task over multiple random seeds and aggregate mean/std from *_summary.json."
    )
    parser.add_argument("--name", required=True, help="Task run name, used under runs/multiseed/<name>/")
    parser.add_argument("--script", required=True, help="Task entry script, e.g. Compare_RNN/task/...py")
    parser.add_argument("--out-root", default="runs/multiseed", help="Root output directory")
    parser.add_argument("--run-stamp", default=None, help="Optional fixed stamp; default is current time")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable to launch task scripts")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="Seeds to run")
    parser.add_argument(
        "task_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the task script. Put them after '--'.",
    )
    args = parser.parse_args()
    if args.task_args and args.task_args[0] == "--":
        args.task_args = args.task_args[1:]
    return args


def ensure_no_conflicting_args(task_args: list[str]) -> None:
    options = {arg.partition("=")[0] for arg in task_args}
    managed = {"--seed", "--plot-path", "--plot-dir", "--plot_dir", "--plot-tag", "--plot_tag"}
    overlap = options & managed
    if overlap:
        joined = ", ".join(sorted(overlap))
        raise ValueError(
            f"Do not pass {joined} in task args. They are managed by tools/run_multiseed_summary.py."
        )
    if "--no-plot" in options:
        raise ValueError("Do not pass --no-plot. The task must write *_summary.json for aggregation.")


def resolve_data_root() -> Path:
    for env_name in DATA_ROOT_ENV_KEYS:
        raw = str(os.environ.get(env_name, "")).strip()
        if raw:
            return Path(raw).expanduser()
    autodl_root = Path("/autodl-tmp/data")
    if autodl_root.exists():
        return autodl_root
    return Path.cwd() / "data"


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    data_root = resolve_data_root()
    hf_home = data_root / "hf_home"
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("COLA_DATA_ROOT", str(data_root))
    env.setdefault("HF_HOME", str(hf_home))
    env.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    return env


def find_summary_json(seed_dir: Path) -> Path:
    matches = sorted(seed_dir.glob("*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No *_summary.json found in {seed_dir}")
    return matches[0]


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def append_seed_rows(seed_csv: Path, summary_path: Path, seed: int) -> None:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    task = payload.get("task") or payload.get("task_name") or payload.get("run_config", {}).get("task_name", "")
    metric_label = payload.get("metric_label", "")
    rows: list[dict[str, Any]] = []
    for method, data in payload.get("results", {}).items():
        row = {
            "seed": int(seed),
            "task": str(task),
            "metric_label": str(metric_label),
            "method": str(method),
            "summary_json": str(summary_path),
        }
        for key in SEED_RESULT_KEYS:
            row[key] = data.get(key)
        rows.append(row)

    fieldnames = [
        "seed",
        "task",
        "metric_label",
        "method",
        *SEED_RESULT_KEYS,
        "summary_json",
    ]
    seed_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not seed_csv.exists()
    with seed_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(max(var, 0.0))


def aggregate_seed_csv(seed_csv: Path, mean_std_csv: Path) -> None:
    with seed_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    metric_fields = ["task", "metric_label", "method", "n"]
    for key in NUMERIC_KEYS:
        metric_fields.extend([f"{key}_mean", f"{key}_std"])
        if key != "best_epoch":
            metric_fields.append(f"{key}_mean_pm_std")

    with mean_std_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metric_fields)
        writer.writeheader()
        for method in sorted(grouped):
            method_rows = grouped[method]
            out: dict[str, Any] = {
                "task": method_rows[0]["task"],
                "metric_label": method_rows[0]["metric_label"],
                "method": method,
                "n": len(method_rows),
            }
            for key in NUMERIC_KEYS:
                values = [v for row in method_rows if (v := to_float(row.get(key))) is not None]
                if not values:
                    if key == "best_epoch":
                        out["best_epoch_mean"] = ""
                        out["best_epoch_std"] = ""
                    else:
                        out[f"{key}_mean"] = ""
                        out[f"{key}_std"] = ""
                        out[f"{key}_mean_pm_std"] = ""
                    continue
                mean, std = mean_std(values)
                if key == "best_epoch":
                    out["best_epoch_mean"] = f"{mean:.4f}"
                    out["best_epoch_std"] = f"{std:.4f}"
                else:
                    out[f"{key}_mean"] = f"{mean:.4f}"
                    out[f"{key}_std"] = f"{std:.4f}"
                    out[f"{key}_mean_pm_std"] = f"{mean:.4f} +/- {std:.4f}"
            writer.writerow(out)


def write_run_meta(path: Path, args: argparse.Namespace, run_root: Path) -> None:
    payload = {
        "name": args.name,
        "script": args.script,
        "python_bin": args.python_bin,
        "seeds": args.seeds,
        "task_args": args.task_args,
        "run_root": str(run_root),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cwd": str(Path.cwd()),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_no_conflicting_args(args.task_args)

    stamp = args.run_stamp or time.strftime("%Y%m%d_%H%M%S")
    run_root = Path(args.out_root) / args.name / stamp
    run_root.mkdir(parents=True, exist_ok=True)

    seed_csv = run_root / "seed_metrics.csv"
    mean_std_csv = run_root / "mean_std.csv"
    run_meta = run_root / "run_meta.json"
    write_run_meta(run_meta, args, run_root)

    env = build_env()
    script_path = Path(args.script)

    for seed in args.seeds:
        seed_dir = run_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        plot_path = seed_dir / "result"
        cmd = [
            args.python_bin,
            str(script_path),
            *args.task_args,
            "--seed",
            str(seed),
            "--plot-path",
            str(plot_path),
        ]
        print()
        print(f"[RUN] seed={seed} dir={seed_dir}")
        print("[CMD]", " ".join(cmd))
        subprocess.run(cmd, check=True, env=env)

        try:
            summary_json = find_summary_json(seed_dir)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Seed {seed} finished without writing *_summary.json under {seed_dir}. "
                "The task likely exited early before training/plotting."
            ) from exc
        append_seed_rows(seed_csv, summary_json, seed)
        print(f"[SAVE] appended seed={seed} -> {seed_csv}")

    aggregate_seed_csv(seed_csv, mean_std_csv)
    print()
    print("[DONE]", args.name)
    print("seed metrics:", seed_csv)
    print("mean+/-std:", mean_std_csv)


if __name__ == "__main__":
    main()
