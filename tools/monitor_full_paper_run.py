"""Monitor long-running experiment suites and summarize alignment status."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


TARGETS: dict[str, dict[str, Any]] = {
    "rnn_adding_task": {
        "paper": 0.0792,
        "direction": "lower",
        "label": "Adding MSE",
        "unit": "float",
        "tolerance": 0.008,
    },
    "rnn_lorenz_image": {
        "paper": 0.0050,
        "direction": "lower",
        "label": "Lorenz rollout MSE",
        "unit": "float",
        "tolerance": 0.001,
    },
    "rnn_row_mnist": {
        "paper": 0.9566,
        "direction": "higher",
        "label": "Row MNIST Acc",
        "unit": "float",
        "tolerance": 0.01,
    },
    "rnn_row_cifar10": {
        "paper": 0.4404,
        "direction": "higher",
        "label": "Row CIFAR-10 Acc",
        "unit": "float",
        "tolerance": 0.02,
    },
    "rnn_uci_har": {
        "paper": 0.8967,
        "direction": "higher",
        "label": "UCI HAR Acc",
        "unit": "float",
        "tolerance": 0.01,
    },
    "rnn_ptb_char": {
        "paper": 1.8416,
        "direction": "lower",
        "label": "PTB Char Loss",
        "unit": "float",
        "tolerance": 0.08,
    },
    "rnn_wikitext2_char": {
        "paper": 2.8741,
        "direction": "lower",
        "label": "WikiText-2 Char Loss",
        "unit": "float",
        "tolerance": 0.12,
    },
    "cnn_fashion_mnist": {
        "paper": 0.8367,
        "direction": "higher",
        "label": "Fashion-MNIST Acc",
        "unit": "float",
        "tolerance": 0.02,
    },
    "cnn_permute_mnist": {
        "paper": 0.9188,
        "direction": "higher",
        "label": "Permuted MNIST Acc",
        "unit": "float",
        "tolerance": 0.02,
    },
    "cnn_dvs_gesture": {
        "paper": 0.6174,
        "direction": "higher",
        "label": "DVS-Gesture Acc",
        "unit": "float",
        "tolerance": 0.03,
    },
    "cnn_dvs_cifar10": {
        "paper": 0.4440,
        "direction": "higher",
        "label": "DVS-CIFAR10 Acc",
        "unit": "float",
        "tolerance": 0.03,
    },
    "snn_shd_rlif": {
        "paper": 94.32,
        "direction": "higher",
        "label": "SHD RLIF Acc (%)",
        "unit": "percent",
        "tolerance": 0.8,
    },
    "snn_shd_radlif": {
        "paper": 95.45,
        "direction": "higher",
        "label": "SHD RadLIF Acc (%)",
        "unit": "percent",
        "tolerance": 0.8,
    },
    "snn_nmnist_rlif": {
        "paper": 98.54,
        "direction": "higher",
        "label": "N-MNIST RLIF Acc (%)",
        "unit": "percent",
        "tolerance": 0.5,
    },
    "snn_nmnist_radlif": {
        "paper": 93.17,
        "direction": "higher",
        "label": "N-MNIST RadLIF Acc (%)",
        "unit": "percent",
        "tolerance": 0.8,
    },
    "snn_gesture_egru": {
        "paper": 97.29,
        "direction": "higher",
        "label": "Gesture EGRU+CNN Acc (%)",
        "unit": "percent",
        "tolerance": 0.5,
    },
}


@dataclass
class TaskSnapshot:
    name: str
    state: str
    label: str
    paper_value: float
    actual_value: float | None
    diff: float | None
    judgement: str
    artifact_path: str | None
    method: str | None
    detail: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor a full paper-scope experiment run and compare metrics to paper targets.")
    parser.add_argument("--run-root", type=str, required=True)
    parser.add_argument("--interval-seconds", type=int, default=60)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--report-json", type=str, default=None)
    parser.add_argument("--report-md", type=str, default=None)
    parser.add_argument("--history-jsonl", type=str, default=None)
    parser.add_argument("--max-iterations", type=int, default=0)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            with path.open("r", encoding=encoding) as handle:
                return json.load(handle)
        except json.JSONDecodeError:
            continue
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return json.load(handle)


def read_text_best_effort(path: Path) -> str:
    raw = path.read_bytes()
    raw = raw.replace(b"\x00", b"")
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def tail_interesting_lines(path: Path, limit: int = 12) -> list[str]:
    if not path.exists():
        return []
    text = read_text_best_effort(path)
    lines = [line.strip() for line in text.splitlines()]
    filtered = [line for line in lines if line]
    return filtered[-limit:]


def extract_partial_metric_from_log(task_name: str, log_path: Path) -> tuple[float | None, str | None]:
    if not log_path.exists():
        return None, None
    text = read_text_best_effort(log_path)
    patterns: list[tuple[str, str]] = [
        (r"\[Local Rule(?: \(FPTT\))?\]\s+test_acc=([0-9.]+)", "log_local_rule_test_acc"),
        (r"\[Local Rule(?: \(FPTT\))?\]\s+test_loss=([0-9.]+)", "log_local_rule_test_loss"),
        (r"\[Local Rule(?: \(FPTT\))?\]\s+test_mse=([0-9.]+)", "log_local_rule_test_mse"),
    ]
    if task_name.startswith("snn_"):
        patterns.append((r"best_test_acc\s*=\s*([0-9.]+)%", "log_best_test_acc_percent"))
    for pattern, method in patterns:
        matches = re.findall(pattern, text)
        if matches:
            value = float(matches[-1])
            if method.endswith("_percent"):
                return value, method
            return value, method
    return None, None


def extract_flag_value(args: list[str], flag: str) -> str | None:
    for idx, token in enumerate(args):
        if token == flag and idx + 1 < len(args):
            return str(args[idx + 1])
    return None


def locate_artifact(task: dict[str, Any]) -> Path | None:
    args = [str(x) for x in task.get("Args", [])]
    output_dir = extract_flag_value(args, "--output-dir")
    if output_dir:
        root = Path(output_dir)
        candidates: list[Path] = []
        for pattern in ("*_aggregate.json", "*_official_search_summary.json", "*_metrics.json"):
            candidates.extend(sorted(root.rglob(pattern), key=lambda p: (len(p.parts), -p.stat().st_mtime)))
        if candidates:
            return candidates[0]

    plot_dir = extract_flag_value(args, "--plot-path")
    if plot_dir:
        root = Path(plot_dir)
        candidates: list[Path] = []
        if root.exists() and root.is_dir():
            candidates.extend(root.rglob("*_summary.json"))
        parent = root.parent
        if parent.exists():
            candidates.extend(parent.glob(f"{root.name}*_summary.json"))
        candidates = sorted(set(candidates), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]
    return None


def pick_local_rule_result(results: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    if "Local Rule" in results:
        return "Local Rule", results["Local Rule"]
    for key in results:
        if str(key).startswith("Local Rule"):
            return str(key), results[key]
    return None, None


def parse_rnn_cnn_summary(path: Path) -> tuple[float | None, str | None, dict[str, Any]]:
    data = read_json(path)
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None, None, {}
    method, record = pick_local_rule_result(results)
    if not method or not isinstance(record, dict):
        return None, None, {"metric_label": data.get("metric_label")}
    metric = record.get("metric")
    if metric is None:
        return None, method, {"metric_label": data.get("metric_label")}
    detail = {
        "metric_label": data.get("metric_label"),
        "best_epoch": record.get("best_epoch"),
        "lyap_pre": record.get("lyap_pre"),
        "lyap_post": record.get("lyap_post"),
        "val_metric": record.get("val_metric"),
        "val_loss": record.get("val_loss"),
    }
    return float(metric), method, detail


def normalize_percent(value: float | None) -> float | None:
    if value is None:
        return None
    if abs(value) <= 1.0:
        return float(value) * 100.0
    return float(value)


def parse_snn_summary(path: Path) -> tuple[float | None, str | None, dict[str, Any]]:
    data = read_json(path)

    if "best_test_acc_mean_pp" in data:
        detail = {
            "best_test_acc_std_pp": data.get("best_test_acc_std_pp"),
            "seed_count": len(data.get("per_seed", [])) if isinstance(data.get("per_seed"), list) else None,
        }
        return float(data["best_test_acc_mean_pp"]), "aggregate", detail

    if "best_trial" in data and isinstance(data["best_trial"], dict):
        row = data["best_trial"]
        metric = normalize_percent(row.get("best_test_acc"))
        detail = {
            "trial_slug": row.get("trial_slug"),
            "selected_gain": row.get("selected_gain"),
            "metrics_path": row.get("metrics_path"),
            "trial_count": data.get("trial_count"),
        }
        return metric, "best_trial", detail

    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        metric = normalize_percent(metrics.get("best_test_acc"))
        detail = {
            "best_epoch": metrics.get("best_epoch"),
            "final_test_acc": normalize_percent(metrics.get("final_test_acc")),
            "selected_gain": data.get("config", {}).get("selected_gain"),
        }
        return metric, "metrics", detail

    return None, None, {}


def compare_against_paper(name: str, actual: float | None) -> tuple[float | None, str]:
    target = TARGETS[name]
    paper = float(target["paper"])
    if actual is None or not math.isfinite(actual):
        return None, "no_metric_yet"
    diff = float(actual) - paper
    tolerance = float(target["tolerance"])
    if target["direction"] == "higher":
        if actual >= paper:
            return diff, "meets_or_beats_paper"
        if actual >= paper - tolerance:
            return diff, "close_to_paper"
        if actual >= paper - 2.0 * tolerance:
            return diff, "below_paper"
        return diff, "far_below_paper"
    if actual <= paper:
        return diff, "meets_or_beats_paper"
    if actual <= paper + tolerance:
        return diff, "close_to_paper"
    if actual <= paper + 2.0 * tolerance:
        return diff, "above_paper"
    return diff, "far_above_paper"


def format_value(value: float | None, unit: str) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    if unit == "percent":
        return f"{value:.2f}%"
    if abs(value) >= 1.0:
        return f"{value:.4f}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def build_snapshots(run_root: Path) -> tuple[dict[str, Any], list[TaskSnapshot], list[str]]:
    status = read_json(run_root / "status.json")
    manifest = read_json(run_root / "manifest.json")
    tasks = manifest if isinstance(manifest, list) else []

    completed_map = {str(item.get("name")): item for item in status.get("completed", []) if isinstance(item, dict)}
    failed_map = {str(item.get("name")): item for item in status.get("failed", []) if isinstance(item, dict)}
    pending = {str(item) for item in status.get("pending", [])}
    current_task = None
    current_log_path = None
    if isinstance(status.get("current_task"), dict):
        current_task = str(status["current_task"].get("name"))
        log_path = status["current_task"].get("log_path")
        if isinstance(log_path, str):
            current_log_path = Path(log_path)

    snapshots: list[TaskSnapshot] = []
    for task in tasks:
        name = str(task.get("Name"))
        if name not in TARGETS:
            continue
        target = TARGETS[name]
        if name in failed_map:
            state = "failed"
        elif name in completed_map:
            state = "completed"
        elif current_task == name:
            state = "running"
        elif name in pending:
            state = "pending"
        else:
            state = "unknown"

        artifact = locate_artifact(task)
        actual_value: float | None = None
        method: str | None = None
        detail: dict[str, Any] = {}
        if artifact and artifact.exists():
            if artifact.name.endswith("_summary.json"):
                actual_value, method, detail = parse_rnn_cnn_summary(artifact)
            else:
                actual_value, method, detail = parse_snn_summary(artifact)
        if actual_value is None and current_task == name and current_log_path is not None:
            actual_value, method = extract_partial_metric_from_log(name, current_log_path)
            if actual_value is not None:
                if TARGETS[name]["unit"] == "percent":
                    actual_value = normalize_percent(actual_value)
                detail["source_kind"] = "current_log_partial"

        diff, judgement = compare_against_paper(name, actual_value)
        if state == "failed":
            judgement = "task_failed"
            detail["failure"] = failed_map[name]
        elif state in {"pending", "running"} and actual_value is None:
            judgement = "awaiting_result" if state == "pending" else "running_no_final_metric"
        elif state == "running" and detail.get("source_kind") == "current_log_partial":
            judgement = "running_with_partial_metric"

        snapshots.append(
            TaskSnapshot(
                name=name,
                state=state,
                label=str(target["label"]),
                paper_value=float(target["paper"]),
                actual_value=actual_value,
                diff=diff,
                judgement=judgement,
                artifact_path=str(artifact) if artifact else None,
                method=method,
                detail=detail,
            )
        )

    current_lines: list[str] = []
    current = status.get("current_task")
    if isinstance(current, dict):
        log_path = current.get("log_path")
        if isinstance(log_path, str):
            current_lines = tail_interesting_lines(Path(log_path))
    return status, snapshots, current_lines


def build_report_payload(run_root: Path) -> dict[str, Any]:
    status, snapshots, current_lines = build_snapshots(run_root)
    completed = sum(1 for item in snapshots if item.state == "completed")
    failed = sum(1 for item in snapshots if item.state == "failed")
    with_metric = sum(1 for item in snapshots if item.actual_value is not None)
    current_task = status.get("current_task")
    current_log_age_minutes: float | None = None
    if isinstance(current_task, dict):
        log_path = current_task.get("log_path")
        if isinstance(log_path, str):
            path = Path(log_path)
            if path.exists():
                current_log_age_minutes = max(
                    0.0,
                    (time.time() - path.stat().st_mtime) / 60.0,
                )
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "run_root": str(run_root),
        "run_started_at": status.get("started_at"),
        "run_finished_at": status.get("finished_at"),
        "current_task": current_task,
        "current_log_age_minutes": current_log_age_minutes,
        "task_count": len(snapshots),
        "completed_count": completed,
        "failed_count": failed,
        "with_metric_count": with_metric,
        "tasks": [
            {
                "name": item.name,
                "state": item.state,
                "label": item.label,
                "paper_value": item.paper_value,
                "actual_value": item.actual_value,
                "diff": item.diff,
                "judgement": item.judgement,
                "artifact_path": item.artifact_path,
                "method": item.method,
                "detail": item.detail,
            }
            for item in snapshots
        ],
        "current_log_tail": current_lines,
    }
    payload["next_action"] = recommend_next_action(payload)
    return payload


def recommend_next_action(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = payload.get("tasks", [])
    failed = [item for item in tasks if item.get("state") == "failed"]
    if failed:
        first = failed[0]
        return {
            "action": "investigate_failed_task",
            "task": first.get("name"),
            "reason": "A task failed; inspect its log and artifact path before letting the suite continue unchecked.",
        }

    severe = [
        item
        for item in tasks
        if item.get("judgement") in {"far_below_paper", "far_above_paper", "below_paper", "above_paper"}
    ]
    if severe:
        first = severe[0]
        return {
            "action": "review_metric_deviation",
            "task": first.get("name"),
            "reason": (
                f"{first.get('name')} is materially off the paper target "
                f"({first.get('actual_value')} vs {first.get('paper_value')})."
            ),
        }

    current = payload.get("current_task")
    current_log_age = payload.get("current_log_age_minutes")
    if isinstance(current, dict):
        name = current.get("name")
        if isinstance(current_log_age, (int, float)) and current_log_age >= 45.0:
            return {
                "action": "check_for_stall",
                "task": name,
                "reason": f"The current task log has not advanced for about {current_log_age:.1f} minutes.",
            }
        row = next((item for item in tasks if item.get("name") == name), None)
        if row and row.get("judgement") == "running_with_partial_metric":
            return {
                "action": "continue_current_run",
                "task": name,
                "reason": (
                    f"Current partial metric for {name} is close to the paper target "
                    f"({row.get('actual_value')} vs {row.get('paper_value')})."
                ),
            }
        return {
            "action": "continue_monitoring",
            "task": name,
            "reason": "No failure or abnormal metric drift is visible yet; let the current task finish.",
        }

    if int(payload.get("completed_count", 0)) < int(payload.get("task_count", 0)):
        return {
            "action": "wait_for_next_task",
            "reason": "The suite is still running and there is no active anomaly to intervene on.",
        }

    return {
        "action": "run_complete_review",
        "reason": "All monitored tasks finished; compare the final report against the paper table and decide reruns only where needed.",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Full Paper Run Monitor")
    lines.append("")
    lines.append(f"- Generated: `{payload['generated_at']}`")
    lines.append(f"- Run root: `{payload['run_root']}`")
    lines.append(f"- Started: `{payload.get('run_started_at')}`")
    lines.append(f"- Completed tasks: `{payload['completed_count']}/{payload['task_count']}`")
    lines.append(f"- Failed tasks: `{payload['failed_count']}`")
    lines.append(f"- Tasks with final metric: `{payload['with_metric_count']}`")
    next_action = payload.get("next_action", {})
    if isinstance(next_action, dict):
        action = next_action.get("action")
        reason = next_action.get("reason")
        if action:
            lines.append(f"- Next action: `{action}`")
        if reason:
            lines.append(f"- Reason: `{reason}`")
    lines.append("")
    lines.append("| Task | State | Actual | Paper | Diff | Judgement | Source |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for item in payload["tasks"]:
        target = TARGETS[item["name"]]
        actual_text = format_value(item.get("actual_value"), str(target["unit"]))
        paper_text = format_value(float(item["paper_value"]), str(target["unit"]))
        diff_val = item.get("diff")
        diff_text = format_value(diff_val, str(target["unit"])) if diff_val is not None else "-"
        source = Path(item["artifact_path"]).name if item.get("artifact_path") else "-"
        lines.append(
            f"| `{item['name']}` | `{item['state']}` | `{actual_text}` | `{paper_text}` | `{diff_text}` | `{item['judgement']}` | `{source}` |"
        )
    current = payload.get("current_task")
    if isinstance(current, dict):
        lines.append("")
        lines.append("## Current Task")
        lines.append("")
        lines.append(f"- Name: `{current.get('name')}`")
        lines.append(f"- Started: `{current.get('started_at')}`")
        lines.append(f"- Log: `{current.get('log_path')}`")
        lines.append(f"- Command: `{current.get('command')}`")
        if isinstance(payload.get("current_log_age_minutes"), (int, float)):
            lines.append(f"- Log age: `{payload['current_log_age_minutes']:.1f} min`")
    current_tail = payload.get("current_log_tail") or []
    if current_tail:
        lines.append("")
        lines.append("## Current Log Tail")
        lines.append("")
        lines.append("```text")
        lines.extend(str(line) for line in current_tail)
        lines.append("```")
    lines.append("")
    lines.append("Judgement is heuristic: `meets_or_beats_paper` means final metric is at or better than the paper target; `close_to_paper` is within a small tolerance; `below_paper` / `far_below_paper` indicate the run is lagging the reported result.")
    lines.append("")
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any], report_json: Path, report_md: Path, history_jsonl: Path | None) -> None:
    report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md.write_text(render_markdown(payload), encoding="utf-8")
    if history_jsonl is not None:
        with history_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root).resolve()
    report_json = Path(args.report_json) if args.report_json else run_root / "monitor_report.json"
    report_md = Path(args.report_md) if args.report_md else run_root / "monitor_report.md"
    history_jsonl = Path(args.history_jsonl) if args.history_jsonl else run_root / "monitor_history.jsonl"

    iteration = 0
    while True:
        payload = build_report_payload(run_root)
        write_outputs(payload, report_json, report_md, history_jsonl)
        print(
            f"[monitor] {payload['generated_at']} | completed={payload['completed_count']}/{payload['task_count']} "
            f"| failed={payload['failed_count']} | current={payload.get('current_task', {}).get('name') if isinstance(payload.get('current_task'), dict) else None}",
            flush=True,
        )

        iteration += 1
        finished = payload.get("run_finished_at") is not None
        if not args.loop:
            break
        if args.max_iterations > 0 and iteration >= int(args.max_iterations):
            break
        if finished:
            break
        time.sleep(max(1, int(args.interval_seconds)))


if __name__ == "__main__":
    main()
