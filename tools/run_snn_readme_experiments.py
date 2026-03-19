"""Run the README-defined SNN experiment sequence with persistent logging."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def make_tasks(run_root: Path) -> list[dict[str, Any]]:
    artifact_root = run_root / "artifacts"
    return [
        {
            "Name": "snn_shd_rlif",
            "Workdir": ".",
            "Script": "Compare_SNN/task/classification/shd.py",
            "Args": [
                "--preset",
                "official_benchmark",
                "--model-type",
                "RLIF",
                "--epochs",
                "200",
                "--hidden-layers",
                "1024,1024",
                "--scan-selection",
                "test",
                "--gain-scan-strategy",
                "uniform",
                "--gain-scan-min",
                "0.5",
                "--gain-scan-max",
                "6.5",
                "--gain-scan-points",
                "25",
                "--no-lyapunov-expand-grid",
                "--lyapunov-mode",
                "voltage_only",
                "--lyapunov-selection-mode",
                "voltage_only",
                "--use-augm",
                "--augm-template",
                "shift_blend",
                "--aug-random-shift",
                "40",
                "--aug-random-dilate-min",
                "0.95",
                "--aug-random-dilate-max",
                "1.2",
                "--aug-id-jitter-sigma",
                "4",
                "--aug-blend-probs",
                "0.33,0.33,0.33",
                "--aug-target-size",
                "18000",
                "--aug-step-freq",
                "5",
                "--data-root",
                "data/SHD",
                "--seed",
                "42",
                "--output-dir",
                str(artifact_root / "snn_shd_rlif"),
            ],
        },
        {
            "Name": "snn_shd_radlif",
            "Workdir": ".",
            "Script": "Compare_SNN/task/classification/shd.py",
            "Args": [
                "--preset",
                "official_benchmark",
                "--model-type",
                "RadLIF",
                "--epochs",
                "200",
                "--hidden-layers",
                "1024,1024",
                "--scan-selection",
                "test",
                "--gain-scan-strategy",
                "uniform",
                "--gain-scan-min",
                "0.5",
                "--gain-scan-max",
                "6.5",
                "--gain-scan-points",
                "25",
                "--no-lyapunov-expand-grid",
                "--lyapunov-mode",
                "voltage_only",
                "--lyapunov-selection-mode",
                "voltage_only",
                "--use-augm",
                "--augm-template",
                "shift_blend",
                "--aug-random-shift",
                "40",
                "--aug-random-dilate-min",
                "0.95",
                "--aug-random-dilate-max",
                "1.2",
                "--aug-id-jitter-sigma",
                "4",
                "--aug-blend-probs",
                "0.33,0.33,0.33",
                "--aug-target-size",
                "18000",
                "--aug-step-freq",
                "5",
                "--data-root",
                "data/SHD",
                "--seed",
                "42",
                "--output-dir",
                str(artifact_root / "snn_shd_radlif"),
            ],
        },
        {
            "Name": "snn_nmnist_rlif",
            "Workdir": ".",
            "Script": "Compare_SNN/task/classification/mnist.py",
            "Args": [
                "--preset",
                "official_benchmark",
                "--model-type",
                "RLIF",
                "--hidden-layers",
                "128,128",
                "--scan-selection",
                "test",
                "--gain-scan-strategy",
                "uniform",
                "--gain-scan-min",
                "0.5",
                "--gain-scan-max",
                "20.0",
                "--gain-scan-points",
                "25",
                "--no-lyapunov-expand-grid",
                "--input-gain-mode",
                "fixed",
                "--input-gain",
                "40",
                "--lyapunov-mode",
                "voltage_only",
                "--lyapunov-selection-mode",
                "voltage_only",
                "--data-root",
                "data",
                "--seed",
                "42",
                "--output-dir",
                str(artifact_root / "snn_nmnist_rlif"),
            ],
        },
        {
            "Name": "snn_nmnist_radlif",
            "Workdir": ".",
            "Script": "Compare_SNN/task/classification/mnist.py",
            "Args": [
                "--preset",
                "official_benchmark",
                "--model-type",
                "RadLIF",
                "--hidden-layers",
                "128,128",
                "--scan-selection",
                "test",
                "--gain-scan-strategy",
                "uniform",
                "--gain-scan-min",
                "0.5",
                "--gain-scan-max",
                "20.0",
                "--gain-scan-points",
                "25",
                "--no-lyapunov-expand-grid",
                "--input-gain-mode",
                "fixed",
                "--input-gain",
                "40",
                "--lyapunov-mode",
                "voltage_only",
                "--lyapunov-selection-mode",
                "voltage_only",
                "--data-root",
                "data",
                "--seed",
                "42",
                "--output-dir",
                str(artifact_root / "snn_nmnist_radlif"),
            ],
        },
        {
            "Name": "snn_gesture_egru",
            "Workdir": ".",
            "Script": "Compare_SNN/task/classification/gesture_egru.py",
            "Args": [
                "--preset",
                "official_benchmark",
                "--scan-selection",
                "test",
                "--gain-scan-strategy",
                "uniform",
                "--gain-scan-min",
                "0.5",
                "--gain-scan-max",
                "6.5",
                "--gain-scan-points",
                "25",
                "--no-lyapunov-expand-grid",
                "--augment-data",
                "--data-root",
                "data",
                "--seed",
                "1",
                "--output-dir",
                str(artifact_root / "snn_gesture_egru"),
            ],
        },
    ]


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_line(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def quote_arg(arg: str) -> str:
    if not arg:
        return '""'
    if any(ch.isspace() for ch in arg) or '"' in arg:
        return '"' + arg.replace('"', '\\"') + '"'
    return arg


def update_status(
    status_path: Path,
    *,
    started_at: str,
    run_root: Path,
    repo_root: Path,
    continue_on_error: bool,
    current_task: dict[str, Any] | None,
    completed: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    pending: list[str],
    finished_at: str | None = None,
    success: bool = False,
) -> None:
    payload = {
        "started_at": started_at,
        "current_task": current_task,
        "success": success,
        "continue_on_error": continue_on_error,
        "run_root": str(run_root),
        "failed": failed,
        "repo_root": str(repo_root),
        "finished_at": finished_at,
        "completed": completed,
        "pending": pending,
    }
    write_json(status_path, payload)


def run_task(
    repo_root: Path,
    run_root: Path,
    status_path: Path,
    summary_path: Path,
    task: dict[str, Any],
    started_at: str,
    continue_on_error: bool,
    completed: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    pending: list[str],
) -> bool:
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{task['Name']}.log"
    cmd = [sys.executable, "-u", task["Script"], *task["Args"]]
    cmd_text = "python -u " + " ".join(quote_arg(str(x)) for x in [task["Script"], *task["Args"]])

    current_task = {
        "name": task["Name"],
        "workdir": str(repo_root / task["Workdir"]),
        "started_at": now_iso(),
        "log_path": str(log_path),
        "command": cmd_text,
        "last_output_at": None,
    }
    update_status(
        status_path,
        started_at=started_at,
        run_root=run_root,
        repo_root=repo_root,
        continue_on_error=continue_on_error,
        current_task=current_task,
        completed=completed,
        failed=failed,
        pending=pending,
    )
    append_line(summary_path, f"START {task['Name']} {current_task['started_at']}")
    append_line(summary_path, f"workdir={repo_root / task['Workdir']}")
    append_line(summary_path, f"command={cmd_text}")

    task_start = time.time()
    with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        process = subprocess.Popen(
            cmd,
            cwd=str(repo_root / task["Workdir"]),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip("\n")
            print(line, flush=True)
            log_handle.write(line + "\n")
            current_task["last_output_at"] = now_iso()
            update_status(
                status_path,
                started_at=started_at,
                run_root=run_root,
                repo_root=repo_root,
                continue_on_error=continue_on_error,
                current_task=current_task,
                completed=completed,
                failed=failed,
                pending=pending,
            )
        exit_code = process.wait()

    task_end = time.time()
    record = {
        "name": task["Name"],
        "workdir": str(repo_root / task["Workdir"]),
        "log_path": str(log_path),
        "started_at": current_task["started_at"],
        "finished_at": now_iso(),
        "duration_seconds": round(task_end - task_start, 2),
        "exit_code": exit_code,
        "command": cmd_text,
    }
    if exit_code == 0:
        completed.append(record)
        append_line(summary_path, f"END {task['Name']} exit_code={exit_code} duration_seconds={record['duration_seconds']}")
        append_line(summary_path, "")
        return True

    failed.append(record)
    append_line(summary_path, f"FAIL {task['Name']} exit_code={exit_code} duration_seconds={record['duration_seconds']}")
    append_line(summary_path, "")
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=str, default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.run_root:
        run_root = Path(args.run_root).resolve()
    else:
        run_root = repo_root / f"runs/snn_readme_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "artifacts").mkdir(parents=True, exist_ok=True)

    status_path = run_root / "status.json"
    manifest_path = run_root / "manifest.json"
    summary_path = run_root / "summary.txt"

    tasks = make_tasks(run_root)
    write_json(manifest_path, tasks)

    started_at = now_iso()
    summary_path.write_text(
        "\n".join(
            [
                f"run_root={run_root}",
                f"started_at={started_at}",
                f"task_count={len(tasks)}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    continue_on_error = True
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    pending = [str(task["Name"]) for task in tasks]
    update_status(
        status_path,
        started_at=started_at,
        run_root=run_root,
        repo_root=repo_root,
        continue_on_error=continue_on_error,
        current_task=None,
        completed=completed,
        failed=failed,
        pending=pending,
    )

    for task in tasks:
        pending = [name for name in pending if name != task["Name"]]
        ok = run_task(
            repo_root=repo_root,
            run_root=run_root,
            status_path=status_path,
            summary_path=summary_path,
            task=task,
            started_at=started_at,
            continue_on_error=continue_on_error,
            completed=completed,
            failed=failed,
            pending=pending,
        )
        update_status(
            status_path,
            started_at=started_at,
            run_root=run_root,
            repo_root=repo_root,
            continue_on_error=continue_on_error,
            current_task=None,
            completed=completed,
            failed=failed,
            pending=pending,
        )
        if not ok and not continue_on_error:
            break

    update_status(
        status_path,
        started_at=started_at,
        run_root=run_root,
        repo_root=repo_root,
        continue_on_error=continue_on_error,
        current_task=None,
        completed=completed,
        failed=failed,
        pending=pending,
        finished_at=now_iso(),
        success=not failed,
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
